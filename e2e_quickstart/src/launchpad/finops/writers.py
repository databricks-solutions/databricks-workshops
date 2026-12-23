"""Writers for the FinOps tables (CONTRACTS §6.2): fin_usage_daily, fin_spend_limit, fin_guard_events.

Everything here is SQL text plus a generic `execute(sql) -> list[dict]` callable, so the same code runs through
Spark (serverless job, notebook) or the Statement Execution API (CLI, tests against a warehouse).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from ..api import sql_literal
from .forecast import DEMO_DAYS

Execute = Callable[[str], list]

USAGE_TABLE = "fin_usage_daily"
LIMIT_TABLE = "fin_spend_limit"  # exactly one row: the spend limit (budget_usd) the guard and dashboards compare against
EVENTS_TABLE = "fin_guard_events"
REFRESH_DAYS = 35  # system.billing.usage is re-read for this many days on every run (late corrections)

USAGE_DDL = (
    "usage_date DATE, module STRING, billing_origin_product STRING, sku_name STRING, "
    "dbus DOUBLE, usd DOUBLE, attributed_by STRING"
)
LIMIT_DDL = "budget_usd DOUBLE, demo_days INT, updated_at TIMESTAMP"
EVENTS_DDL = (
    "event_ts TIMESTAMP, level STRING, threshold_pct DOUBLE, spend_usd DOUBLE, projected_usd DOUBLE, "
    "action STRING, detail STRING"
)


def fqn(catalog: str, schema: str, table: str) -> str:
    return f"`{catalog}`.`{schema}`.`{table}`"


def ddl(catalog: str, schema: str) -> list[str]:
    return [
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, USAGE_TABLE)} ({USAGE_DDL}) USING DELTA "
        "COMMENT 'Quickstart FinOps: daily workspace usage in USD; attributed_by <> none is demo spend'",
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, LIMIT_TABLE)} ({LIMIT_DDL}) USING DELTA "
        "COMMENT 'Quickstart FinOps: the spend limit (one row, budget_usd)'",
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, EVENTS_TABLE)} ({EVENTS_DDL}) USING DELTA "
        "COMMENT 'Quickstart FinOps: cost guard evaluations and actions'",
    ]


def usage_refresh_sql(catalog: str, schema: str, select_sql: str, days: int = REFRESH_DAYS) -> str:
    """Atomically replace the last `days` days of fin_usage_daily with the freshly computed rows."""
    return (
        f"INSERT INTO {fqn(catalog, schema, USAGE_TABLE)} REPLACE WHERE "
        f"usage_date >= date_sub(current_date(), {int(days)})\n"
        f"{select_sql}"
    )


def spend_limit_refresh_sql(catalog: str, schema: str, budget_usd: float, demo_days: int = DEMO_DAYS) -> str:
    """Overwrite fin_spend_limit with its single row: the spend limit, the demo length and the time written."""
    return (
        f"INSERT OVERWRITE {fqn(catalog, schema, LIMIT_TABLE)} (budget_usd, demo_days, updated_at)\n"
        f"VALUES ({sql_literal(float(budget_usd))}, {int(demo_days)}, current_timestamp())"
    )


def events_insert_sql(catalog: str, schema: str, rows: list[dict]) -> str | None:
    if not rows:
        return None
    vals = []
    for r in rows:
        ts = r["event_ts"]
        ts_s = ts.isoformat(sep=" ") if isinstance(ts, dt.datetime) else str(ts)
        vals.append(
            "(" + ", ".join([
                f"CAST({sql_literal(ts_s)} AS TIMESTAMP)",
                sql_literal(r["level"]),
                sql_literal(float(r["threshold_pct"])),
                sql_literal(float(r["spend_usd"])),
                sql_literal(float(r["projected_usd"])),
                sql_literal(str(r["action"])[:500]),
                sql_literal(str(r["detail"])[:4000]),
            ]) + ")"
        )
    return (
        f"INSERT INTO {fqn(catalog, schema, EVENTS_TABLE)} "
        "(event_ts, level, threshold_pct, spend_usd, projected_usd, action, detail)\n"
        "VALUES\n" + ",\n".join(vals)
    )


def daily_attributed_sql(catalog: str, schema: str) -> str:
    """(usage_date, usd) for demo-attributed spend, straight from the table (cheap)."""
    return (
        f"SELECT usage_date, CAST(sum(usd) AS DOUBLE) AS usd FROM {fqn(catalog, schema, USAGE_TABLE)} "
        "WHERE attributed_by <> 'none' GROUP BY usage_date ORDER BY usage_date"
    )


def write_all(execute: Execute, statements: list[str | None]) -> int:
    n = 0
    for s in statements:
        if s:
            execute(s)
            n += 1
    return n


def as_daily_pairs(rows: list[dict[str, Any]]) -> list[tuple]:
    return [(r["usage_date"], float(r["usd"] or 0.0)) for r in rows]
