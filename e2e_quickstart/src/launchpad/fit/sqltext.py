"""SQL text utilities: comment and literal handling, fingerprinting, and cheap read-only checks.

Everything here is heuristic text processing, not a SQL parser. Callers that need certainty (replay safety) must
treat a False from `is_replay_safe` as "skip", never as "safe".
"""

from __future__ import annotations

import hashlib
import re

# Quoted literals: single quotes (backslash and doubled-quote escapes), double quotes (string in Spark), and
# backtick identifiers (kept verbatim by the normalizer).
_SINGLE = r"'(?:[^'\\]|\\.|'')*'"
_DOUBLE = r"\"(?:[^\"\\]|\\.|\"\")*\""
_BACKTICK = r"`(?:[^`]|``)*`"
_STRING_RE = re.compile(f"{_SINGLE}|{_DOUBLE}", re.S)
_LITERAL_TOKEN_RE = re.compile(
    f"{_SINGLE}|{_DOUBLE}|{_BACKTICK}"
    r"|(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?[LlSsYyDdFfBb]?(?![A-Za-z0-9_])",
    re.S,
)

# Marker placed in every statement this component issues, so history analysis can exclude its own traffic.
OWN_MARKER = "launchpad:"


def strip_comments(sql: str) -> str:
    """Remove `-- line` and `/* block */` comments while leaving quoted text untouched."""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c in ("'", '"', "`"):
            j = i + 1
            while j < n:
                ch = sql[j]
                if ch == "\\" and c == "'" and j + 1 < n:
                    j += 2
                    continue
                if ch == c:
                    if j + 1 < n and sql[j + 1] == c:  # doubled quote escape
                        j += 2
                        continue
                    break
                j += 1
            out.append(sql[i : j + 1])
            i = j + 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            out.append(" ")
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def code_only(sql: str) -> str:
    """Comments removed and string-literal contents blanked to ''. Identifiers and keywords remain."""
    return _STRING_RE.sub("''", strip_comments(sql))


def string_literals(sql: str) -> list[str]:
    """Contents of quoted string literals (comments removed)."""
    return [m.group(0)[1:-1] for m in _STRING_RE.finditer(strip_comments(sql))]


def normalize(sql: str) -> str:
    """Canonical form used for fingerprints: no comments, literals -> ?, lowercase, single spaces."""
    s = strip_comments(sql)
    parts: list[str] = []
    pos = 0
    for m in _LITERAL_TOKEN_RE.finditer(s):
        parts.append(s[pos : m.start()].lower())
        token = m.group(0)
        if token[0] in ("'", '"'):
            parts.append("?")
        elif token[0] == "`":
            parts.append(token.lower())
        else:
            parts.append("?")
        pos = m.end()
    parts.append(s[pos:].lower())
    out = re.sub(r"\s+", " ", "".join(parts)).strip()
    out = out.rstrip(";").strip()
    out = re.sub(r"\s*([(),=<>!+\-*/%|])\s*", r"\1", out)
    out = re.sub(r"\bin\(\?(?:,\?)*\)", "in(?*)", out)  # IN-lists of any length share a fingerprint
    return out


def fingerprint(sql: str) -> str:
    """Stable 16-hex-digit id for a statement's shape (literals and formatting ignored)."""
    return hashlib.sha1(normalize(sql).encode("utf-8")).hexdigest()[:16]


def leading_keyword(sql: str) -> str:
    code = code_only(sql).lstrip(" \t\r\n(")
    m = re.match(r"[A-Za-z_]+", code)
    return m.group(0).lower() if m else ""


def is_single_statement(sql: str) -> bool:
    code = code_only(sql).strip().rstrip(";").strip()
    return ";" not in code


def is_select_like(sql: str) -> bool:
    return leading_keyword(sql) in ("select", "with")


def has_parameter_markers(sql: str) -> bool:
    """Named (:name) or positional (?) parameter markers; replay cannot bind them."""
    code = code_only(sql)
    return bool(re.search(r"(?<![:\w]):[A-Za-z_]\w*", code)) or "?" in code


def is_replay_safe(sql: str, *, max_chars: int = 20000) -> tuple[bool, str]:
    """Strict gate before a historical statement is re-executed. Returns (ok, reason)."""
    from .rt_rules import write_or_scripting_keywords  # local import: rt_rules imports this module

    if not sql or not sql.strip():
        return False, "empty statement"
    if len(sql) > max_chars:
        return False, f"statement longer than {max_chars} chars"
    if OWN_MARKER in sql:
        return False, "launchpad-owned statement"
    if not is_select_like(sql):
        return False, f"leading keyword '{leading_keyword(sql)}' is not SELECT/WITH"
    if not is_single_statement(sql):
        return False, "multiple statements"
    if has_parameter_markers(sql):
        return False, "contains parameter markers"
    hits = write_or_scripting_keywords(sql)
    if hits:
        return False, f"blocked keyword: {hits[0]}"
    return True, "ok"


def with_nocache_marker(sql: str, marker_id: str) -> str:
    """Prefix a unique comment so Serverless SQL result cache cannot serve the statement."""
    return f"/* {OWN_MARKER}fit {marker_id} */ {sql}"
