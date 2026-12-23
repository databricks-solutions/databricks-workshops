"""Render and split SQL files (governance, metric views, bootstrap DDL).

`render(path, **params)` applies str.format placeholders ({catalog}, {schema}, ...); SQL in these files must escape
other braces as {{ }}. `split_statements(sql)` splits on top-level semicolons, ignoring semicolons inside
'...' / "..." / `...` quoted identifiers, $$...$$ bodies (YAML metric views, function bodies) and -- / block comments.
"""

from __future__ import annotations

from pathlib import Path


def split_statements(sql: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    i, n = 0, len(sql)
    state: str | None = None  # None | 'line' | 'block' | 'dollar' | "'" | '"' | '`'
    while i < n:
        ch = sql[i]
        nxt = sql[i:i + 2]
        if state is None:
            if nxt == "--":
                state = "line"
                buf.append(nxt)
                i += 2
                continue
            if nxt == "/*":
                state = "block"
                buf.append(nxt)
                i += 2
                continue
            if nxt == "$$":
                state = "dollar"
                buf.append(nxt)
                i += 2
                continue
            if ch in "'\"`":
                state = ch
                buf.append(ch)
                i += 1
                continue
            if ch == ";":
                stmts.append("".join(buf))
                buf = []
                i += 1
                continue
            buf.append(ch)
            i += 1
            continue
        if state == "line":
            buf.append(ch)
            i += 1
            if ch == "\n":
                state = None
            continue
        if state == "block":
            if nxt == "*/":
                buf.append(nxt)
                i += 2
                state = None
                continue
            buf.append(ch)
            i += 1
            continue
        if state == "dollar":
            if nxt == "$$":
                buf.append(nxt)
                i += 2
                state = None
                continue
            buf.append(ch)
            i += 1
            continue
        # quoted string / identifier
        if ch == "\\" and state in ("'", '"'):
            buf.append(sql[i:i + 2])
            i += 2
            continue
        if ch == state:
            state = None  # a doubled quote closes and immediately reopens, which is harmless here
        buf.append(ch)
        i += 1
    stmts.append("".join(buf))
    return [s.strip() for s in stmts if _has_code(s)]


def _has_code(stmt: str) -> bool:
    for line in stmt.splitlines():
        s = line.strip()
        if s and not s.startswith("--"):
            return True
    return False


def render(path: str | Path, **params) -> list[str]:
    """Read a SQL file, apply str.format placeholders and return the statements."""
    text = Path(path).read_text(encoding="utf-8")
    rendered = text.format(**params) if params else text
    return split_statements(rendered)
