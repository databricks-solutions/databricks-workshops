"""One FinOps run: refresh fin_* tables, forecast, evaluate the guard, record events.

`execute` is any callable taking SQL text and returning a list of dict rows: the notebook passes a Spark-backed
executor (serverless, no warehouse wake-up); the CLI / tests pass a warehouse-backed one (`sql_executor`).
"""

from __future__ import annotations

import copy
import datetime as dt
from collections.abc import Callable
from typing import Any

from .. import api
from .. import pace as pace_mod
from .. import state as state_mod
from . import forecast, guard, usage, writers

Execute = Callable[[str], list]


def sql_executor(w, warehouse_id: str) -> Execute:
    def _exec(sql: str) -> list:
        return api.run_sql(w, warehouse_id, sql).dicts()

    return _exec


def spark_executor(spark) -> Execute:  # pragma: no cover - exercised in the notebook
    def _exec(sql: str) -> list:
        return [r.asDict(recursive=True) for r in spark.sql(sql).collect()]

    return _exec


def _start_date(state: dict, now: dt.datetime) -> dt.date:
    created = state.get("created_at")
    if created:
        return forecast._as_date(created)
    return now.date()


def run_finops(
    w,
    cfg,
    execute: Execute,
    *,
    mode: str = "daily",
    dry_run: bool = False,
    now: dt.datetime | None = None,
    state: dict | None = None,
    guard_ctx_overrides: dict[str, Any] | None = None,
) -> dict:
    """Refresh FinOps tables and run the guard. Returns a JSON-friendly summary (also used by the dashboard test)."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    st = state if state is not None else state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    original = copy.deepcopy(st)   # the guard holds `st` for minutes; only its own changes are written back
    ws = str(st.get("workspace_id") or api.workspace_id(w) or "")
    if not ws:
        raise RuntimeError("cannot determine workspace id for billing scope")
    lb_name = ((st.get("resources") or {}).get("lakebase") or {}).get("project")
    lb_uid = None
    if lb_name:
        got = api.get_or_none(w, f"/api/2.0/postgres/projects/{lb_name}") or {}
        lb_uid = got.get("uid")
    scope = usage.scope_from_state(st, ws, lakebase_uid=lb_uid)
    select_sql = usage.daily_usage_select(scope, writers.REFRESH_DAYS)

    if not dry_run:
        writers.write_all(execute, writers.ddl(cfg.catalog, cfg.schema))
        writers.write_all(execute, [
            writers.usage_refresh_sql(cfg.catalog, cfg.schema, select_sql),
            writers.plan_refresh_sql(cfg.catalog, cfg.schema, cfg.budget_usd, pace_mod.mode(st)),
        ])
        daily_rows = execute(writers.daily_attributed_sql(cfg.catalog, cfg.schema))
    else:
        daily_rows = execute(
            f"SELECT usage_date, CAST(sum(usd) AS DOUBLE) AS usd FROM ({select_sql}) x "
            "WHERE attributed_by <> 'none' GROUP BY usage_date ORDER BY usage_date"
        )
    daily = writers.as_daily_pairs(daily_rows)
    today = now.date()
    start = _start_date(st, now)
    summary = forecast.summarize(daily, cfg.budget_usd, start, today)

    ctx = guard.GuardContext(w=w, cfg=cfg, state=st, now=now, dry_run=dry_run, **(guard_ctx_overrides or {}))
    result = guard.run_guard(ctx, mode, summary["spend_usd"], summary["projected_usd"], cfg.budget_usd)

    if not dry_run:
        writers.write_all(execute, [writers.events_insert_sql(cfg.catalog, cfg.schema,
                                                              guard.guard_events(result, now))])
        if result["state_changed"]:
            state_mod.update(w, cfg.catalog, cfg.schema, lambda fresh: state_mod.apply_changes(fresh, original, st))

    return {
        "summary": summary,
        "guard": result,
        "scope": {
            "workspace_id": scope.workspace_id,
            "demo_id": scope.demo_id,
            "sql_warehouse_ids": scope.sql_warehouse_ids,
            "rt_warehouse_ids": scope.rt_warehouse_ids,
            "job_ids": scope.job_ids,
            "pipeline_ids": scope.pipeline_ids,
            "app_names": scope.app_names,
            "lakebase_projects": scope.lakebase_projects,
            "endpoint_names": scope.endpoint_names,
        },
        "dry_run": dry_run,
        "tables": [writers.USAGE_TABLE, writers.PLAN_TABLE, writers.EVENTS_TABLE],
    }
