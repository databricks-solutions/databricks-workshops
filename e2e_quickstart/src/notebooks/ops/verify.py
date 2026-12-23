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
# MAGIC ## Quickstart verify
# MAGIC Runs the checkpoints for a mission (`M0` = launch), records them in the state file and prints the Launch card.
# MAGIC `mission=TRACK` (used by the daily job) re-checks M1–M16 and ticks off the ones that pass.

# COMMAND ----------
from launchpad import verify

dbutils.widgets.text("mission", "M0")
mission = (dbutils.widgets.get("mission") or "M0").strip().upper()
if mission == "TRACK":
    # daily job: tick off missions M1–M16 that pass (Mission Control reads this); never fails the run
    progress = verify.track_missions(w, cfg, host=w.config.host or "")
    for mid, r in progress.items():
        print(f"{'✔' if r['status'] == 'done' else '·'} {mid:<4} {r['status']:<8} {r['detail'][:150]}")
    done = sum(r["status"] == "done" for r in progress.values())
    dbutils.notebook.exit(f"{done}/{len(progress)} missions done")
report = verify.run_mission(w, cfg, mission, host=w.config.host or "")
verify.print_report(report)
displayHTML(report["card_html"])
if report["status"] == "failed":
    raise RuntimeError(f"{mission} failed: {report['detail']}")
