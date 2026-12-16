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
# MAGIC ## Launchpad preflight
# MAGIC Checks the workspace can run Launchpad (about 30 s). `fix` = true enables the previews and settings Launchpad
# MAGIC needs; each change is recorded in the state file so teardown restores it.

# COMMAND ----------
from launchpad.preflight import run_preflight

dbutils.widgets.text("fix", "false")
fix = (dbutils.widgets.get("fix") or "false").strip().lower() in ("true", "1", "yes")
summary = run_preflight(w, cfg, fix=fix, raise_on_fail=True, display_html=displayHTML)
log.ok(f"preflight ok in {summary['seconds']} s · {summary['counts']}")
