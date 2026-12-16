# Databricks notebook source
import sys

def _lp_files_root():
    try:
        v = dbutils.widgets.get("files_root")
        if v:
            return v
    except Exception:
        pass
    p = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    root = p.split("/src/notebooks/")[0]
    return root if root.startswith("/Workspace") else "/Workspace" + root

sys.path.insert(0, f"{_lp_files_root()}/src")
from launchpad.config import LaunchpadConfig
from launchpad import api, state, log
cfg = LaunchpadConfig.from_widgets(dbutils)
w = api.client()

# COMMAND ----------

# MAGIC %md
# MAGIC # Synthetic data generator
# MAGIC Writes raw landing files for Lakeshore Outfitters into `landing/<entity>/<YYYY-MM-DD>/` (CONTRACTS 6.1).
# MAGIC * `mode=history`: every day in `[run_date - history_days, run_date - 1]` (products/stores snapshot on the first day).
# MAGIC * `mode=increment`: `run_date` only (orders/clickstream/tickets/customers + price updates + late events).
# MAGIC Idempotent: a day with a `_SUCCESS` marker is skipped unless `force=true`.

# COMMAND ----------

from datetime import datetime, timezone

from launchpad.datagen import core
from launchpad.datagen import spark_gen as sg

dbutils.widgets.text("mode", "history")
dbutils.widgets.text("run_date", "")
dbutils.widgets.text("force", "false")
dbutils.widgets.text("scenario", "normal")

mode = (dbutils.widgets.get("mode") or "history").strip().lower()
run_date = core.parse_run_date(dbutils.widgets.get("run_date"))
force = (dbutils.widgets.get("force") or "false").strip().lower() == "true"
scenario = core.check_scenario(mode, dbutils.widgets.get("scenario"))
scale = float(cfg.scale)
history_days = int(cfg.history_days)
landing = cfg.landing_path

spark.conf.set("spark.sql.session.timeZone", "UTC")
# Missions M7/M13 run a scenario AFTER today's scheduled run already wrote today's data: it moves to the next
# day without data so its effect shows up in the pipeline, dashboards and alerts.
shifted = core.scenario_run_date(mode, scenario, run_date, force,
                                 has_data=lambda d: bool(sg.existing_days(landing, "orders", [d])))
if shifted != run_date:
    log.warn(f"{run_date} already has data — applying scenario '{scenario}' to the next day without data: {shifted}")
    run_date = shifted
days = core.emit_days(mode, run_date, history_days)
first_day = core.first_history_day(run_date, history_days) if mode == "history" else None
log.banner(f"generate mode={mode} run_date={run_date} days={days[0]}..{days[-1]} scale={scale} force={force}")
log.info(f"scenario applied: {scenario}" + ("" if scenario == "normal" else f" (run_date {run_date} slice only)"))
if scenario == "outage":
    # Simulated upstream failure (mission M4 repair demo). Raised before any file is written, so no partial
    # days or _SUCCESS markers are left behind and a repair run with scenario=normal starts clean.
    raise RuntimeError(f"Simulated upstream outage: the Lakeshore order API returned HTTP 503 for {run_date}. "
                       "Re-run (repair) this task with scenario=normal.")

def todo(entity, candidate_days):
    existing = sg.existing_days(landing, entity, candidate_days)
    return core.days_to_entity_skip(existing, candidate_days, force)

results = {}

# ---- products & stores: snapshot on the first history day; increment writes price updates -----
if mode == "history":
    snap = todo("products", [first_day])
    if snap:
        results["products"] = sg.write_days(spark, sg.products_df(spark, first_day), "products", landing, snap, force)
    snap = todo("stores", [first_day])
    if snap:
        results["stores"] = sg.write_days(spark, sg.stores_df(spark, first_day), "stores", landing, snap, force)
else:
    upd = todo("products", [run_date])
    if upd:
        results["products"] = sg.write_days(spark, sg.product_price_updates(spark, run_date), "products", landing, upd, force)

# ---- customers (signups + ~1%/day updates + rare deletes) -------------------------------------
cust_days = todo("customers", days)
if cust_days:
    rows = []
    for d in cust_days:
        lo, hi, prev = core.cust_range_for_day(d, scale, first_day)
        n_upd = 0 if (first_day is not None and d == first_day) else int(round(0.01 * prev))
        ver = (d - core.EPOCH).days + 1
        bad_rate = core.DQ_EMAIL_RATE if (scenario == "dq_spike" and d == run_date) else core.DEFAULT_EMAIL_RATE
        rows.append((d, lo, hi, prev, n_upd, ver, bad_rate))
    df = sg.customers_df(spark, rows, scale)
    results["customers"] = sg.write_days(spark, df, "customers", landing, cust_days, force)
    log.ok(f"customers: {len(cust_days)} day(s)")

# ---- orders (CDC re-emits across the lifecycle window) -----------------------------------------
order_days = todo("orders", days)
if order_days:
    results["orders"] = sg.write_days(
        spark, sg.orders_df(spark, order_days, scale, scenario=scenario, scenario_day=run_date, min_placed=first_day),
        "orders", landing, order_days, force)
    log.ok(f"orders: {len(order_days)} day(s)")

# ---- clickstream (+ late-arriving events in increment mode) -------------------------------------
click_days = todo("clickstream", days)
if click_days:
    df = sg.clickstream_df(spark, scale, click_days, run_date=run_date, late=(mode == "increment"),
                           scenario=scenario)
    results["clickstream"] = sg.write_days(spark, df, "clickstream", landing, click_days, force)
    log.ok(f"clickstream: {len(click_days)} day(s)")

# ---- tickets (template text, labelled) ----------------------------------------------------------
ticket_days = todo("tickets", days)
if ticket_days:
    spike_day = run_date if (scenario == "sentiment_spike" and run_date in ticket_days) else None
    results["tickets"] = sg.write_days(spark, sg.tickets_df(spark, scale, ticket_days, spike_day=spike_day),
                                       "tickets", landing, ticket_days, force)
    log.ok(f"tickets: {len(ticket_days)} day(s)")

for entity, per_day in results.items():
    files = sum(per_day.values())
    log.info(f"{entity}: wrote {files} file(s) across {len(per_day)} day(s)")

summary = {"mode": mode, "scenario": scenario, "run_date": run_date.isoformat(), "days": len(days), "scale": scale,
           "history_days": history_days, "landing": landing,
           "entities": {k: sorted(v.keys()) for k, v in results.items()},
           "finished_at": datetime.now(timezone.utc).isoformat()}
log.ok(f"generation complete: {summary['finished_at']}")
dbutils.notebook.exit(str({"mode": mode, "scenario": scenario, "run_date": run_date.isoformat(),
                           "entities": list(results.keys())}))
