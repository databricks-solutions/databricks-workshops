"""Writers for the FinOps tables (CONTRACTS §6.2): fin_usage_daily, fin_budget_plan, fin_guard_events.

Everything here is SQL text plus a generic `execute(sql) -> list[dict]` callable, so the same code runs through
Spark (serverless job, notebook) or the Statement Execution API (CLI, tests against a warehouse).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from ..api import sql_literal

Execute = Callable[[str], list]

USAGE_TABLE = "fin_usage_daily"
PLAN_TABLE = "fin_budget_plan"
EVENTS_TABLE = "fin_guard_events"
REFRESH_DAYS = 35  # system.billing.usage is re-read for this many days on every run (late corrections)

USAGE_DDL = (
    "usage_date DATE, module STRING, billing_origin_product STRING, sku_name STRING, "
    "dbus DOUBLE, usd DOUBLE, attributed_by STRING"
)
PLAN_DDL = (
    "bucket STRING, label STRING, modules STRING, shape STRING, planned_usd DOUBLE, plan_pct DOUBLE, "
    "budget_usd DOUBLE, day_index INT, planned_cumulative_usd DOUBLE"
)
EVENTS_DDL = (
    "event_ts TIMESTAMP, level STRING, threshold_pct DOUBLE, spend_usd DOUBLE, projected_usd DOUBLE, "
    "action STRING, detail STRING"
)


def fqn(catalog: str, schema: str, table: str) -> str:
    return f"`{catalog}`.`{schema}`.`{table}`"


def ddl(catalog: str, schema: str) -> list[str]:
    return [
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, USAGE_TABLE)} ({USAGE_DDL}) USING DELTA "
        "COMMENT 'Launchpad FinOps: daily workspace usage in USD; attributed_by <> none is demo spend'",
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, PLAN_TABLE)} ({PLAN_DDL}) USING DELTA "
        "COMMENT 'Launchpad FinOps: budget plan (DEMO.md section 5) scaled to budget_usd'",
        f"CREATE TABLE IF NOT EXISTS {fqn(catalog, schema, EVENTS_TABLE)} ({EVENTS_DDL}) USING DELTA "
        "COMMENT 'Launchpad FinOps: cost guard evaluations and actions'",
    ]


def usage_refresh_sql(catalog: str, schema: str, select_sql: str, days: int = REFRESH_DAYS) -> str:
    """Atomically replace the last `days` days of fin_usage_daily with the freshly computed rows."""
    return (
        f"INSERT INTO {fqn(catalog, schema, USAGE_TABLE)} REPLACE WHERE "
        f"usage_date >= date_sub(current_date(), {int(days)})\n"
        f"{select_sql}"
    )


def plan_refresh_sql(catalog: str, schema: str, budget_usd: float, pace: str = "lean") -> str:
    """Overwrite fin_budget_plan with the scaled bucket plan (for the pace) and the daily cumulative plan."""
    from .plan import daily_plan, scaled_plan

    buckets = {b["bucket"]: b for b in scaled_plan(budget_usd, pace)}
    rows = []
    for d in daily_plan(budget_usd, pace=pace):
        b = buckets.get(d["bucket"], {"label": "Total", "modules": "", "shape": "total", "planned_usd": 0.0,
                                       "plan_pct": 1.0})
        rows.append((
            d["bucket"], b["label"], b["modules"], b["shape"], b["planned_usd"], b["plan_pct"],
            float(budget_usd), d["day_index"], d["planned_cumulative_usd"],
        ))
    values = ",\n".join(
        "(" + ", ".join(sql_literal(v) for v in r) + ")" for r in rows
    )
    cols = "bucket, label, modules, shape, planned_usd, plan_pct, budget_usd, day_index, planned_cumulative_usd"
    return (
        f"INSERT OVERWRITE {fqn(catalog, schema, PLAN_TABLE)} ({cols})\n"
        f"VALUES\n{values}"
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
