"""Query-history analysis: SQL builders, pattern aggregation, Layer A/C evaluation.

Flow: `patterns_sql()` returns one row per distinct statement text (already aggregated in Spark, capped), then
`build_patterns()` fingerprints the texts, merges them into patterns, and applies the RT rules. Pure Python after
the fetch, so it is unit-testable with fake rows.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

from . import rt_rules
from .classify import fit_score
from .sqltext import OWN_MARKER, fingerprint, is_replay_safe, normalize
from .stats import p50, p90

TEXT_CHARS = 4000  # statement text is truncated in SQL; longer texts are not replayable
MAX_TEXTS = 5000  # distinct statement texts pulled per run (ordered by total execution time)
MAX_SAMPLES = 200  # duration/bytes samples kept per text for percentile estimation


def _in_list(values: list[str]) -> str:
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


def patterns_sql(workspace_id: str, lookback_days: int, source_warehouse_ids: list[str] | None = None) -> str:
    """One row per distinct statement text, with execution stats and the UC tables each text read."""
    wh_filter = ""
    if source_warehouse_ids:
        wh_filter = f"AND compute.warehouse_id IN ({_in_list(source_warehouse_ids)})"
    return f"""
/* {OWN_MARKER}fit history */
WITH h AS (
  SELECT statement_id, left(statement_text, {TEXT_CHARS}) AS txt, length(statement_text) AS txt_len,
         total_duration_ms, read_bytes, produced_rows, from_result_cache, compute.warehouse_id AS wh,
         client_application, client_driver, executed_as,
         CASE WHEN query_source.genie_space_id IS NOT NULL THEN 1 ELSE 0 END AS genie,
         CASE WHEN query_source.job_info.job_id IS NOT NULL THEN 1 ELSE 0 END AS job,
         start_time
  FROM system.query.history
  WHERE workspace_id = '{workspace_id}'
    AND start_time >= current_timestamp() - INTERVAL {int(lookback_days)} DAYS
    AND statement_type = 'SELECT'
    AND execution_status = 'FINISHED'
    AND compute.type = 'WAREHOUSE'
    AND statement_text IS NOT NULL
    {wh_filter}
    AND NOT (statement_text LIKE '%{OWN_MARKER}%' OR lower(statement_text) LIKE '%information_schema%'
             OR lower(statement_text) LIKE '%system.%')
),
t AS (
  SELECT statement_id, array_distinct(collect_list(source_table_full_name)) AS tables
  FROM system.access.table_lineage
  WHERE workspace_id = '{workspace_id}'
    AND event_time >= current_timestamp() - INTERVAL {int(lookback_days)} DAYS
    AND statement_id IS NOT NULL AND source_table_full_name IS NOT NULL
  GROUP BY statement_id
)
SELECT h.txt, max(h.txt_len) AS txt_len, count(*) AS n, sum(h.total_duration_ms) AS total_ms,
       sum(coalesce(h.read_bytes, 0)) AS read_bytes, sum(coalesce(h.produced_rows, 0)) AS produced_rows,
       sum(CASE WHEN h.from_result_cache THEN 1 ELSE 0 END) AS cache_hits,
       collect_set(h.wh) AS warehouses, collect_set(h.client_application) AS apps,
       collect_set(h.client_driver) AS drivers, collect_set(h.executed_as) AS users,
       slice(collect_list(h.total_duration_ms), 1, {MAX_SAMPLES}) AS durations,
       slice(collect_list(coalesce(h.read_bytes, 0)), 1, {MAX_SAMPLES}) AS reads,
       max(h.genie) AS genie, max(h.job) AS job,
       min(h.start_time) AS first_seen, max(h.start_time) AS last_seen,
       array_distinct(flatten(collect_list(coalesce(t.tables, array())))) AS tables
FROM h LEFT JOIN t ON h.statement_id = t.statement_id
GROUP BY h.txt
ORDER BY sum(h.total_duration_ms) DESC
LIMIT {MAX_TEXTS}
"""


def table_types_sql(full_names: list[str]) -> str:
    return f"""
/* {OWN_MARKER}fit table-types */
SELECT concat(table_catalog, '.', table_schema, '.', table_name) AS full_name, table_type, data_source_format
FROM system.information_schema.tables
WHERE concat(table_catalog, '.', table_schema, '.', table_name) IN ({_in_list(full_names)})
"""


def usage_sql(workspace_id: str, lookback_days: int) -> str:
    """List-price SQL warehouse spend per warehouse id over the lookback window (current spend, not savings)."""
    return f"""
/* {OWN_MARKER}fit usage */
SELECT u.usage_metadata.warehouse_id AS wh, sum(u.usage_quantity) AS dbu,
       sum(u.usage_quantity * p.pricing.default) AS list_usd
FROM system.billing.usage u
JOIN system.billing.list_prices p
  ON u.sku_name = p.sku_name AND u.cloud = p.cloud
 AND u.usage_start_time >= p.price_start_time
 AND (p.price_end_time IS NULL OR u.usage_start_time < p.price_end_time)
WHERE u.workspace_id = '{workspace_id}'
  AND u.billing_origin_product = 'SQL'
  AND u.usage_date >= date_sub(current_date(), {int(lookback_days)})
GROUP BY 1
"""


def udf_sql() -> str:
    return (
        f"/* {OWN_MARKER}fit udfs */ SELECT routine_catalog, routine_schema, routine_name "
        "FROM system.information_schema.routines WHERE external_language = 'PYTHON'"
    )


@dataclass
class Pattern:
    fingerprint: str
    sample_sql: str
    executions: int = 0
    total_ms: float = 0.0
    p50_ms: float | None = None
    p90_ms: float | None = None
    read_bytes_p50: float | None = None
    cache_pct: float = 0.0
    warehouses: list = field(default_factory=list)
    apps: list = field(default_factory=list)
    users: list = field(default_factory=list)
    drivers: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    unresolved_tables: list = field(default_factory=list)
    all_tables_managed: bool | None = None
    blockers: list = field(default_factory=list)
    risks: list = field(default_factory=list)
    shape: str = "scan"
    fit_score: int = 0
    distinct_users: int = 0
    replay_ok: bool = False
    replay_reason: str = ""
    first_seen: str | None = None
    last_seen: str | None = None
    # replay state (filled by the runner)
    replayed: bool = False
    replay_recs: list = field(default_factory=list)
    probe_rt: object = None
    probe_sql: object = None
    classification: object = None

    @property
    def eligible(self) -> bool:
        return not self.blockers

    @property
    def label(self) -> str:
        return f"h_{self.fingerprint[:8]}"


def _as_list(v) -> list:
    if v is None:
        return []
    return list(v)


def build_patterns(
    rows: list[dict],
    *,
    table_types: dict[str, tuple[str | None, str | None]],
    udf_names: set[str] | frozenset = frozenset(),
    lookback_days: float = 14,
) -> list[Pattern]:
    """Merge text rows into fingerprint patterns and evaluate RT rules on each.

    table_types: full table name -> (table_type, data_source_format); missing names are unresolved.
    """
    groups: dict[str, dict] = {}
    for r in rows:
        fp = fingerprint(r["txt"])
        g = groups.setdefault(fp, {"texts": [], "n": 0, "rows": []})
        g["texts"].append(r)
        g["n"] += int(r.get("n") or 0)
        g["rows"].append(r)

    patterns: list[Pattern] = []
    for fp, g in groups.items():
        rs = g["rows"]
        rep = max(rs, key=lambda r: int(r.get("n") or 0))
        sample = rep["txt"]
        executions = sum(int(r.get("n") or 0) for r in rs)
        total_ms = float(sum(float(r.get("total_ms") or 0) for r in rs))
        durations: list[float] = []
        reads: list[float] = []
        for r in rs:
            durations += [float(x) for x in _as_list(r.get("durations")) if x is not None]
            reads += [float(x) for x in _as_list(r.get("reads")) if x is not None]
        cache_hits = sum(int(r.get("cache_hits") or 0) for r in rs)
        tables = sorted({t for r in rs for t in _as_list(r.get("tables")) if t})
        warehouses = sorted({w for r in rs for w in _as_list(r.get("warehouses")) if w})
        apps = sorted({a for r in rs for a in _as_list(r.get("apps")) if a})
        drivers = sorted({d for r in rs for d in _as_list(r.get("drivers")) if d})
        users = sorted({u for r in rs for u in _as_list(r.get("users")) if u})
        genie = any(int(r.get("genie") or 0) for r in rs)
        job = any(int(r.get("job") or 0) for r in rs)
        truncated = any(int(r.get("txt_len") or 0) > TEXT_CHARS for r in rs)

        p = Pattern(
            fingerprint=fp,
            sample_sql=sample,
            executions=executions,
            total_ms=total_ms,
            p50_ms=p50(durations),
            p90_ms=p90(durations),
            read_bytes_p50=p50(reads),
            cache_pct=(100.0 * cache_hits / executions) if executions else 0.0,
            warehouses=warehouses,
            apps=apps,
            users=users,
            drivers=drivers,
            tables=tables,
            shape=rt_rules.shape_of(sample),
            distinct_users=len(users),
            first_seen=str(min(str(r.get("first_seen")) for r in rs)) if rs else None,
            last_seen=str(max(str(r.get("last_seen")) for r in rs)) if rs else None,
        )

        blockers: list[str] = [
            str(b)
            for b in rt_rules.static_blockers(
                sample,
                udf_names=udf_names,
                client_application=apps[0] if len(apps) == 1 else None,
                client_driver=drivers[0] if len(drivers) == 1 else None,
                genie_space=genie,
                sql_job_task=job,
            )
        ]
        # Driver blockers apply to any driver seen, not only a single one.
        for d in drivers:
            for b in rt_rules.static_blockers(sample, client_driver=d):
                if b.code == "CALLER_DRIVER" and str(b) not in blockers:
                    blockers.append(str(b))
        managed_flags = []
        for t in tables:
            if t not in table_types:
                p.unresolved_tables.append(t)
                continue
            ttype, fmt = table_types[t]
            tb = rt_rules.table_blockers(t, ttype, fmt)
            blockers += [str(b) for b in tb]
            managed_flags.append(rt_rules.is_managed_known(ttype) and not tb)
        if p.unresolved_tables or not managed_flags:
            p.all_tables_managed = None  # unknown: lineage did not resolve every table
        else:
            p.all_tables_managed = all(managed_flags)
        if truncated:
            p.risks.append("statement text truncated in history; cannot replay")
        p.blockers = sorted(set(blockers))
        p.risks += rt_rules.layer_b_risks(
            p90_ms=p.p90_ms,
            cache_pct=p.cache_pct,
            sql_text=sample,
            python_connector_version=next(
                (rt_rules.connector_version(d) for d in drivers if rt_rules.connector_version(d)), None
            ),
        )
        p.replay_ok, p.replay_reason = is_replay_safe(sample)
        if truncated:
            p.replay_ok, p.replay_reason = False, "statement text truncated in history"
        p.fit_score = fit_score(
            p50_ms=p.p50_ms,
            executions=p.executions,
            days=lookback_days,
            distinct_users=p.distinct_users,
            read_bytes_p50=p.read_bytes_p50,
            all_tables_managed=p.all_tables_managed,
        )
        patterns.append(p)
    return patterns


def select_for_replay(
    patterns: list[Pattern], max_patterns: int, *, max_p50_ms: float = 60_000, max_read_bytes: float = 5e9
) -> list[Pattern]:
    """Eligible (no Layer A blockers), replay-safe, cheap enough patterns, ranked by frequency x duration."""
    cands = []
    for p in patterns:
        if not p.eligible or not p.replay_ok or not p.tables:  # no tables: health checks, constant queries
            continue
        if p.p50_ms is not None and p.p50_ms > max_p50_ms:
            continue
        if p.read_bytes_p50 is not None and p.read_bytes_p50 > max_read_bytes:
            continue
        cands.append(p)
    cands.sort(key=lambda p: -(p.executions * (p.p50_ms or 0.0)))
    return cands[:max_patterns]


def allocate_spend(patterns: list[Pattern], usage_by_wh: dict[str, float], source_wh: list[str] | None) -> dict:
    """Allocate list-price SQL spend to patterns in proportion to their share of total execution time."""
    total_usd = sum(v for k, v in usage_by_wh.items() if not source_wh or k in source_wh)
    total_ms = sum(p.total_ms for p in patterns) or 1.0
    return {p.fingerprint: total_usd * p.total_ms / total_ms for p in patterns}


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def pattern_rows(patterns: list[Pattern]) -> list[dict]:
    return [
        {
            "fingerprint": p.fingerprint, "sample": p.sample_sql[:2000], "executions": p.executions,
            "p50_ms": p.p50_ms, "p90_ms": p.p90_ms, "total_ms": p.total_ms, "read_bytes": p.read_bytes_p50,
            "blockers": p.blockers, "risks": p.risks, "fit_score": p.fit_score, "shape": p.shape,
            "eligible": p.eligible, "label": p.label,
        }
        for p in patterns
    ]


__all__ = [
    "Pattern", "build_patterns", "select_for_replay", "patterns_sql", "table_types_sql", "usage_sql",
    "udf_sql", "allocate_spend", "pattern_rows", "normalize",
]
