"""Delta output tables for Warehouse Fit (docs/CONTRACTS.md §6.2; `fit_engine_stats` is an addition, see docs)."""

from __future__ import annotations

from .. import api
from .sqltext import OWN_MARKER

TABLES = {
    "fit_runs": [
        ("run_id", "STRING"), ("mode", "STRING"), ("started_at", "TIMESTAMP"), ("finished_at", "TIMESTAMP"),
        ("sql_warehouse_id", "STRING"), ("rt_warehouse_id", "STRING"), ("verdict", "STRING"),
        ("summary", "STRING"), ("params_json", "STRING"),
    ],
    "fit_results": [
        ("run_id", "STRING"), ("query_id", "STRING"), ("archetype", "STRING"), ("category", "STRING"),
        ("engine", "STRING"), ("rep", "INT"), ("client_ms", "DOUBLE"), ("server_ms", "DOUBLE"),
        ("status", "STRING"), ("error", "STRING"), ("rows", "BIGINT"),
    ],
    "fit_recommendations": [
        ("run_id", "STRING"), ("archetype", "STRING"), ("category", "STRING"), ("sql_p50_ms", "DOUBLE"),
        ("rt_p50_ms", "DOUBLE"), ("sql_p90_ms", "DOUBLE"), ("rt_p90_ms", "DOUBLE"), ("speedup_p50", "DOUBLE"),
        ("recommendation", "STRING"), ("reason", "STRING"),
    ],
    "fit_history_patterns": [
        ("run_id", "STRING"), ("fingerprint", "STRING"), ("sample_sql", "STRING"), ("executions", "BIGINT"),
        ("p50_ms", "DOUBLE"), ("p90_ms", "DOUBLE"), ("total_duration_ms", "DOUBLE"), ("read_bytes", "DOUBLE"),
        ("eligible", "BOOLEAN"), ("blockers", "STRING"), ("fit_score", "INT"), ("replayed", "BOOLEAN"),
        ("recommendation", "STRING"),
    ],
    "fit_engine_stats": [
        ("run_id", "STRING"), ("engine", "STRING"), ("metric", "STRING"), ("value", "DOUBLE"),
        ("unit", "STRING"), ("detail", "STRING"),
    ],
}


def table_fqn(catalog: str, schema: str, name: str) -> str:
    return f"`{catalog}`.`{schema}`.`{name}`"


def ensure_tables(w, sql_warehouse_id: str, catalog: str, schema: str) -> None:
    for name, cols in TABLES.items():
        ddl = ", ".join(f"{c} {t}" for c, t in cols)
        api.run_sql(
            w, sql_warehouse_id,
            f"/* {OWN_MARKER}fit ddl */ CREATE TABLE IF NOT EXISTS {table_fqn(catalog, schema, name)} ({ddl}) USING DELTA",
        )


def _lit(v, typ: str) -> str:
    if v is None:
        return "NULL"
    if typ == "TIMESTAMP":
        return f"CAST({api.sql_literal(str(v))} AS TIMESTAMP)"
    if typ == "BOOLEAN":
        return "TRUE" if v else "FALSE"
    if typ in ("INT", "BIGINT", "DOUBLE"):
        try:
            return repr(float(v)) if typ == "DOUBLE" else str(int(v))
        except (TypeError, ValueError):
            return "NULL"
    return api.sql_literal(str(v) if not isinstance(v, str) else v)


def insert_rows(w, sql_warehouse_id: str, catalog: str, schema: str, table: str, rows: list[dict],
                chunk: int = 200) -> int:
    if not rows:
        return 0
    cols = TABLES[table]
    names = [c for c, _ in cols]
    total = 0
    for i in range(0, len(rows), chunk):
        values = []
        for r in rows[i : i + chunk]:
            values.append("(" + ", ".join(_lit(r.get(c), t) for c, t in cols) + ")")
        sql = (
            f"/* {OWN_MARKER}fit insert */ INSERT INTO {table_fqn(catalog, schema, table)} "
            f"({', '.join(names)}) VALUES " + ", ".join(values)
        )
        api.run_sql(w, sql_warehouse_id, sql)
        total += len(values)
    return total
