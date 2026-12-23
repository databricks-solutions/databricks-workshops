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
# MAGIC ## Quickstart cost guard
# MAGIC Refreshes `fin_usage_daily`, `fin_spend_limit` and `fin_guard_events` from system tables (Spark on serverless,
# MAGIC no warehouse wake-up), forecasts spend to day 30 and runs the guard.
# MAGIC `mode`: `status` (evaluate only), `daily` (safe mode at >= 90%), `evening` (stop idle app and warehouses,
# MAGIC enforce time boxes, safe mode at >= 90%).

# COMMAND ----------
import json

from launchpad.finops import run as finops_run

dbutils.widgets.text("mode", "daily")
dbutils.widgets.text("dry_run", "false")
mode = (dbutils.widgets.get("mode") or "daily").strip().lower()
dry_run = (dbutils.widgets.get("dry_run") or "false").strip().lower() in ("true", "1", "yes")
if mode not in ("status", "daily", "evening"):
    raise ValueError(f"mode must be status|daily|evening, got {mode!r}")

result = finops_run.run_finops(w, cfg, finops_run.spark_executor(spark), mode=mode, dry_run=dry_run)
s, g = result["summary"], result["guard"]
log.banner(f"cost guard · {mode}{' (dry run)' if dry_run else ''} · level {g['level']}")
log.info(f"spend ${s['spend_usd']:,.2f} of ${s['budget_usd']:,.0f} ({s['spend_pct']:.1%}) · "
         f"projected day {s['demo_days']} ${s['projected_usd']:,.2f} · runway {s['runway_days']} days")
for a in g["actions"]:
    log.info(f"{a['status']:<8} {a['name']} {a['target']} - {a['reason']} {a['detail']}")
if not g["actions"]:
    log.ok("no actions")

# COMMAND ----------
dbutils.notebook.exit(json.dumps({"level": g["level"], "spend_usd": s["spend_usd"],
                                  "projected_usd": s["projected_usd"], "actions": g["actions"]}, default=str))
