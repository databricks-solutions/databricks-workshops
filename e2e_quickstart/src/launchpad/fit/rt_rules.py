"""Lakehouse//RT compatibility rules, the only place these regexes live.

Source: "Lakehouse//RT compatibility rules — Databricks field guidance" (PCC `lakehouse-rt-opportunity-analysis`
references/compatibility-rules.md, cross-checked against the public Lakehouse Real-Time Limitations page).
Beta product: re-check the sources before trusting a rule in a new release.

Layer A  hard blockers, detectable from text or UC metadata. A blocked pattern is never replayed on RT.
Layer B  behavioural risks (ANSI forced, 2-minute runtime, no result cache). Flagged, not excluded.
Layer C  fit: whether moving is worth it (sub-10 s on serverless, frequency, small selective reads, managed tables).

False positives are preferred to false negatives for Layer A text checks, because a false positive only means
"not replayed on RT" while a false negative means a failed (and misleading) replay.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sqltext import code_only, is_select_like, is_single_statement, leading_keyword, string_literals

CITATION = "Lakehouse//RT compatibility rules — Databricks field guidance"

# ---- Layer A: statement level -------------------------------------------------------------------------------
# Statements that start with a write/DDL/scripting keyword. Only the leading keyword matters: a SELECT can never
# contain these at statement level, and keywords such as `comment`, `set`, `cache` are legal column names.
_WRITE_DDL_AT_STATEMENT_START = frozenset(
    {
        "insert", "update", "delete", "merge", "create", "alter", "drop", "truncate", "grant", "revoke",
        "optimize", "vacuum", "analyze", "refresh", "repair", "msck", "copy", "restore", "declare", "execute",
        "exec", "call", "set", "reset", "use", "begin", "comment", "cache", "uncache", "attach", "detach",
        "load", "unload", "replace", "show", "describe", "explain",
    }
)
# DESCRIBE/SHOW/EXPLAIN are read-only and work on RT per the field probe, so they are *not* blockers in
# `write_or_scripting_keywords` even though they are not SELECT. They are excluded from the replay gate by
# requiring SELECT/WITH (is_replay_safe) and are simply non-replayable history.
_READ_ONLY_NON_SELECT = frozenset({"show", "describe", "explain"})

_CTE_THEN_WRITE = re.compile(
    r"\)\s*(insert|update|delete|merge|create|alter|drop|truncate|grant|revoke|optimize|vacuum|analyze|refresh|copy)\b",
    re.I,
)
_DECLARE_VARIABLE = re.compile(r"\bdeclare\s+variable\b", re.I)
_EXECUTE_IMMEDIATE = re.compile(r"\bexecute\s+immediate\b", re.I)
_SCRIPT_BLOCK = re.compile(
    r"(^|;)\s*begin\s*(atomic\s+)?(select|insert|update|delete|merge|declare|set|if|while|loop|return|create|drop|alter|values|call)\b",
    re.I,
)
_USE_IDENTIFIER = re.compile(r"\buse\s+(catalog|schema|database)\s+identifier\s*\(", re.I)


def write_or_scripting_keywords(sql: str) -> list[str]:
    """Write/DDL/scripting markers that a SELECT-led statement must not contain (used by the replay gate)."""
    code = code_only(sql)
    hits: list[str] = []
    lead = leading_keyword(sql)
    if lead and lead not in ("select", "with"):
        hits.append(f"leading:{lead}")
    if not is_single_statement(sql):
        hits.append("multi-statement")
    if _CTE_THEN_WRITE.search(code):
        hits.append("write-after-cte")
    if _DECLARE_VARIABLE.search(code):
        hits.append("declare-variable")
    if _EXECUTE_IMMEDIATE.search(code):
        hits.append("execute-immediate")
    if _SCRIPT_BLOCK.search(code):
        hits.append("scripting-block")
    if _USE_IDENTIFIER.search(code):
        hits.append("use-identifier")
    return hits


# ---- Layer A: functions, identifiers and literals ---------------------------------------------------------
_SYSTEM_TABLE = re.compile(r"(?<![\w.])`?system`?\s*\.\s*`?(?!information_schema|builtin|session)(\w+)`?\s*\.", re.I)
_AI_FUNCTION = re.compile(r"\bai_[a-z_]+\s*\(", re.I)
_VERSION_FN = re.compile(r"\bversion\s*\(\s*\)", re.I)
_XML_FN = re.compile(r"\b(xpath\w*|from_xml|to_xml|schema_of_xml|xml_to_json)\s*\(", re.I)
_SPATIAL_FN = re.compile(
    r"\bst_(buffer|concavehull|simplify|envelope_agg|union_agg)\s*\(|"
    r"\bh3_(tessellateaswkb|try_tessellateaswkb|getpentagoncellids)\s*\(|"
    r"\b(geometry|geography)\s*\(",
    re.I,
)
_EVENT_LOG_FN = re.compile(r"\bevent_log\s*\(", re.I)  # pipeline event log TVF: UNSUPPORTED_FEATURE on RT (replay)
_RAW_PATH_TABLE = re.compile(r"\bfrom\s+(delta|parquet|csv|json|orc|avro|text)\s*\.\s*[`'\"]", re.I)
_JAVA_REGEX_IN_LITERAL = re.compile(r"\\{1,2}[bB]|\\{1,2}[pP]\{")
_METRIC_MEASURE = re.compile(r"\bmeasure\s*\(", re.I)
_JOIN = re.compile(r"\bjoin\b", re.I)


@dataclass(frozen=True)
class Blocker:
    code: str
    detail: str

    def __str__(self) -> str:  # used when writing the `blockers` column
        return f"{self.code}: {self.detail}" if self.detail else self.code


def static_blockers(
    sql: str,
    *,
    udf_names: frozenset[str] | set[str] = frozenset(),
    client_application: str | None = None,
    client_driver: str | None = None,
    genie_space: bool = False,
    sql_job_task: bool = False,
) -> list[Blocker]:
    """Layer A checks that need only the statement text plus client columns from query history."""
    found: list[Blocker] = []
    code = code_only(sql)
    lead = leading_keyword(sql)

    if lead and lead not in ("select", "with"):
        if lead in _READ_ONLY_NON_SELECT:
            found.append(Blocker("NON_SELECT_STATEMENT", f"{lead.upper()} (metadata statement)"))
        else:
            found.append(Blocker("NON_SELECT_STATEMENT", f"{lead.upper()} is not read-only SELECT"))
    if not is_single_statement(sql):
        found.append(Blocker("MULTI_STATEMENT", "more than one statement"))
    if _CTE_THEN_WRITE.search(code):
        found.append(Blocker("WRITE_AFTER_CTE", "write statement after WITH"))
    if _DECLARE_VARIABLE.search(code):
        found.append(Blocker("SCRIPTING", "DECLARE VARIABLE"))
    if _EXECUTE_IMMEDIATE.search(code):
        found.append(Blocker("SCRIPTING", "EXECUTE IMMEDIATE"))
    if _SCRIPT_BLOCK.search(code):
        found.append(Blocker("SCRIPTING", "BEGIN ... END block"))
    if _USE_IDENTIFIER.search(code):
        found.append(Blocker("SCRIPTING", "USE ... IDENTIFIER()"))

    # Read rule: metadata statements (DESCRIBE/SHOW) work on RT per field probes, so only SELECT-led text is checked.
    if lead in ("select", "with"):
        for m in _SYSTEM_TABLE.finditer(code):
            found.append(Blocker("SYSTEM_TABLE", f"system.{m.group(1)}"))
            break
    for m in _AI_FUNCTION.finditer(code):
        found.append(Blocker("AI_FUNCTION", m.group(0).rstrip("( ").strip()))
        break
    if _VERSION_FN.search(code):
        found.append(Blocker("UNSUPPORTED_FUNCTION", "version()"))
    m = _XML_FN.search(code)
    if m:
        found.append(Blocker("UNSUPPORTED_FUNCTION", m.group(1)))
    m = _SPATIAL_FN.search(code)
    if m:
        found.append(Blocker("UNSUPPORTED_FUNCTION", m.group(0).rstrip("( ").strip()))
    if _EVENT_LOG_FN.search(code):
        found.append(Blocker("UNSUPPORTED_FUNCTION", "event_log()"))
    for name in udf_names:
        if name and re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", code, re.I):
            found.append(Blocker("PYTHON_UDF", name))
            break
    if _RAW_PATH_TABLE.search(code):
        found.append(Blocker("NON_MANAGED_TABLE", "path-based raw-format table"))
    for lit in string_literals(sql):
        if _JAVA_REGEX_IN_LITERAL.search(lit):
            found.append(Blocker("JAVA_REGEX", "\\b, \\B or \\p{ in a string literal"))
            break

    if genie_space or (client_application and re.search(r"genie", client_application, re.I)):
        found.append(Blocker("CALLER_GENIE", "Genie does not run on Lakehouse//RT"))
    if sql_job_task:
        found.append(Blocker("CALLER_SQL_JOB_TASK", "Jobs SQL tasks are not supported"))
    if client_driver and re.search(r"simba|odbc", client_driver, re.I) and not re.search(r"oss", client_driver, re.I):
        found.append(Blocker("CALLER_DRIVER", f"{client_driver}: only the OSS ODBC driver works"))
    return found


# ---- Layer A: table types (from information_schema + lineage, not from text) -----------------------------
_RAW_FORMATS = frozenset({"CSV", "JSON", "AVRO", "PARQUET", "ORC", "TEXT"})
_OK_TABLE_TYPES = frozenset(
    {"MANAGED", "MANAGED_SHALLOW_CLONE", "MATERIALIZED_VIEW", "STREAMING_TABLE", "VIEW", "METRIC_VIEW"}
)


def table_blockers(full_name: str, table_type: str | None, data_source_format: str | None) -> list[Blocker]:
    """Blockers for one table. Unknown metadata yields no blocker (the caller records it as unresolved)."""
    name = full_name or "?"
    catalog = name.split(".", 1)[0].strip("`").lower()
    if catalog == "system":
        return [Blocker("SYSTEM_TABLE", name)]
    if catalog == "hive_metastore":
        return [Blocker("HMS_TABLE", name)]
    t = (table_type or "").upper()
    fmt = (data_source_format or "").upper()
    if not t:
        return []
    if t == "EXTERNAL":
        return [Blocker("EXTERNAL_TABLE", name)]
    if t == "FOREIGN":
        if "LAKEBASE" in fmt:
            return []
        return [Blocker("FOREIGN_TABLE", name)]
    if t in ("TABLE_SHARING", "SHARED", "DELTASHARING") or "SHARING" in t or fmt == "DELTASHARING":
        return [Blocker("DELTA_SHARING", name)]
    if t == "TEMPORARY" or t == "LOCAL_TEMPORARY":
        return [Blocker("TEMP_TABLE", name)]
    if fmt in _RAW_FORMATS:
        return [Blocker("RAW_FORMAT_TABLE", f"{name} ({fmt})")]
    if t in _OK_TABLE_TYPES or fmt in ("DELTA", "ICEBERG", "UNKNOWN_DATA_SOURCE_FORMAT", ""):
        return []
    return [Blocker("UNSUPPORTED_TABLE_TYPE", f"{name} ({t})")]


def is_managed_known(table_type: str | None) -> bool:
    return (table_type or "").upper() in _OK_TABLE_TYPES


# ---- Layer B: behavioural risks --------------------------------------------------------------------------
def layer_b_risks(
    *, p90_ms: float | None, cache_pct: float | None, sql_text: str, python_connector_version: str | None = None
) -> list[str]:
    risks: list[str] = []
    if p90_ms is not None and p90_ms > 120_000:
        risks.append("B_RUNTIME_2MIN: p90 above the 2-minute runtime guardrail")
    if cache_pct is not None and cache_pct >= 40:
        risks.append(f"B_CACHE_FLATTERED: {cache_pct:.0f}% served from result cache (RT has no result cache)")
    if _METRIC_MEASURE.search(sql_text) and _JOIN.search(sql_text):
        risks.append("B_METRIC_VIEW_JOIN: MEASURE() with a join; metric views with joins fail on RT")
    if python_connector_version and _version_lt(python_connector_version, (4, 3)):
        risks.append(f"B_CONNECTOR: Python connector {python_connector_version} < 4.3 needs upgrade + kernel extra")
    return risks


def _version_lt(version: str, target: tuple[int, ...]) -> bool:
    parts = [int(x) for x in re.findall(r"\d+", version)[:3]]
    if not parts:
        return False
    while len(parts) < len(target):
        parts.append(0)
    return tuple(parts[: len(target)]) < target


def connector_version(client_driver: str | None) -> str | None:
    if not client_driver or "python" not in client_driver.lower():
        return None
    m = re.search(r"(\d+\.\d+(?:\.\d+)?)", client_driver)
    return m.group(1) if m else None


def shape_of(sql: str) -> str:
    """Coarse workload shape used to label history patterns (not part of any verdict)."""
    code = code_only(sql).lower()
    if _METRIC_MEASURE.search(code):
        return "metric_view"
    if re.search(r"\bover\s*\(", code):
        return "window"
    if _JOIN.search(code):
        return "join"
    if re.search(r"\bgroup\s+by\b", code) or re.search(r"\b(sum|count|avg|max|min)\s*\(", code):
        return "aggregate"
    if re.search(r"\blimit\s+\d{1,3}\b", code) and re.search(r"\bwhere\b", code):
        return "selective_lookup"
    return "scan"


def is_select(sql: str) -> bool:
    return is_select_like(sql)
