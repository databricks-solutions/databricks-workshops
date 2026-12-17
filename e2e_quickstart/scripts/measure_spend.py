"""Measure what a Launchpad deployment has actually spent, from system.billing.usage (list price).

  uv run --no-sync python scripts/measure_spend.py -p <profile> --catalog <catalog> \
      [--schema launchpad] [--warehouse <id for running the query>] [--since 2026-12-10]
      [--window-start 2026-12-17T16:00:00Z --window-end 2026-12-18T16:00:00Z]   (e.g. one day of steady pace)

Uses the same attribution rules as the cost guard (launchpad.finops.usage) and adds per-job-run and per-day views
so unit costs (launch, one daily run, one benchmark, app hours, ...) can be read off directly.
Billing data lags a few hours behind real usage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from launchpad import api  # noqa: E402
from launchpad import state as st  # noqa: E402
from launchpad.finops import prices, usage  # noqa: E402


def table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "(no rows yet — billing lags a few hours)"
    width = {c: max(len(c), *(len(f"{r.get(c)}") for r in rows)) for c in cols}
    out = [" | ".join(c.ljust(width[c]) for c in cols), "-+-".join("-" * width[c] for c in cols)]
    out += [" | ".join(f"{r.get(c)}".ljust(width[c]) for c in cols) for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--profile", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--schema", default="e2e_quickstart_launchpad")
    ap.add_argument("--warehouse", help="warehouse to run the measurement queries on (default: demo SQL warehouse)")
    ap.add_argument("--since", help="ISO date (default: state created_at)")
    ap.add_argument("--state-file", help="saved state JSON (to measure a deployment that was already torn down)")
    ap.add_argument("--window-start", help="only usage starting at or after this UTC timestamp (ISO)")
    ap.add_argument("--window-end", help="only usage starting before this UTC timestamp (ISO)")
    a = ap.parse_args()

    w = api.client(a.profile)
    if a.state_file:
        import json

        s = json.load(open(a.state_file))
        uid = s.get("_lakebase_uid")
        for pid in s.get("_sync_pipeline_ids", []):  # older states: synced-table pipelines saved alongside
            s.setdefault("registry", []).append({"type": "synced_table", "id": pid, "extra": {"pipeline_id": pid}})
    else:
        s = st.load(w, a.catalog, a.schema)
        proj = (s.get("resources", {}).get("lakebase") or {}).get("project")
        uid = (api.get_or_none(w, f"/api/2.0/postgres/projects/{proj}") or {}).get("uid") if proj else None
    scope = usage.scope_from_state(s, workspace_id=api.workspace_id(w), lakebase_uid=uid)
    if a.since:
        scope.start_date = a.since
    wh = a.warehouse or s["resources"].get("sql_warehouse_id")
    if not wh:
        sys.exit("--warehouse is required (the deployment's warehouse is gone)")
    base = (f"WITH {prices.price_cte_sql(usage.sql_str(scope.workspace_id))}\n"
            f"SELECT u.*, {usage.module_sql(scope)} AS module, {usage.attributed_by_sql(scope)} AS attributed_by,\n"
            f"       u.usage_quantity * {prices.unit_price_sql('p')} AS usd\n"
            f"FROM system.billing.usage u LEFT JOIN prices p ON u.sku_name = p.sku_name\n"
            f"WHERE {usage.attribution_predicate(scope)}")
    for flag, op in ((a.window_start, ">="), (a.window_end, "<")):
        if flag:
            base += f"\n  AND u.usage_start_time {op} to_timestamp({usage.sql_str(flag.rstrip('Z'))})"

    def q(sql: str) -> list[dict]:
        return api.run_sql(w, wh, sql).dicts()

    print(f"\nLaunchpad spend for {a.catalog}.{a.schema} since {scope.start_date} (list price, USD)\n")
    total = q(f"SELECT round(sum(usd), 2) AS usd, round(sum(usage_quantity), 2) AS dbus FROM ({base})")
    print(f"TOTAL: ${total[0]['usd']}  ({total[0]['dbus']} DBU)\n")
    print("By product / module:")
    print(table(q(f"""SELECT billing_origin_product AS product, module, round(sum(usage_quantity), 3) AS dbus,
                       round(sum(usd), 2) AS usd FROM ({base}) GROUP BY ALL ORDER BY usd DESC"""),
                ["product", "module", "dbus", "usd"]))
    print("\nBy job run (jobs + their serverless tasks):")
    print(table(q(f"""SELECT usage_metadata.job_id AS job_id, usage_metadata.job_run_id AS run_id,
                       min(usage_start_time) AS started, round(sum(usage_quantity), 3) AS dbus, round(sum(usd), 2) AS usd
                       FROM ({base}) WHERE usage_metadata.job_id IS NOT NULL GROUP BY ALL ORDER BY started"""),
                ["job_id", "run_id", "started", "dbus", "usd"]))
    print("\nPipeline updates:")
    print(table(q(f"""SELECT usage_metadata.dlt_update_id AS update_id, min(usage_start_time) AS started,
                       round(sum(usage_quantity), 3) AS dbus, round(sum(usd), 2) AS usd
                       FROM ({base}) WHERE usage_metadata.dlt_pipeline_id IS NOT NULL GROUP BY ALL ORDER BY started"""),
                ["update_id", "started", "dbus", "usd"]))
    if a.window_start or a.window_end:
        print(f"\nWindow {a.window_start or '-'} → {a.window_end or '-'}, by hour (UTC) and product:")
        print(table(q(f"""SELECT date_trunc('HOUR', usage_start_time) AS hour, billing_origin_product AS product,
                           round(sum(usd), 2) AS usd FROM ({base}) GROUP BY ALL ORDER BY 1, 2"""),
                    ["hour", "product", "usd"]))
    print("\nBy day:")
    print(table(q(f"""SELECT usage_date, round(sum(usd), 2) AS usd FROM ({base}) GROUP BY ALL ORDER BY 1"""),
                ["usage_date", "usd"]))
    print("\nWarehouse / app / Lakebase active hours:")
    print(table(q(f"""SELECT billing_origin_product AS product,
                       coalesce(usage_metadata.warehouse_id, usage_metadata.app_name, usage_metadata.project_id) AS id,
                       count(DISTINCT date_trunc('HOUR', usage_start_time)) AS active_hours,
                       round(sum(usage_quantity), 3) AS dbus, round(sum(usd), 2) AS usd
                       FROM ({base}) WHERE billing_origin_product IN ('SQL', 'LAKEHOUSE_REAL_TIME', 'APPS', 'LAKEBASE')
                       GROUP BY ALL ORDER BY usd DESC"""),
                ["product", "id", "active_hours", "dbus", "usd"]))


if __name__ == "__main__":
    main()
