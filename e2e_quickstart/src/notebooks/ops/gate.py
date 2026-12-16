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
# MAGIC # Daily job gate
# MAGIC The first task of `launchpad-02-daily`. Until the launch is complete (mission M0 passed, at the end of chapter 5
# MAGIC of the guided build or of the whole launch job), the daily job's data tasks are skipped: the If/else task
# MAGIC `launched` reads the task value set here, and the data tasks depend on its `true` branch. The cost guard and the
# MAGIC spend alerts run either way. This task never fails, so a half-built deployment sends no failure emails.

# COMMAND ----------

try:
    s = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    launched = state.launch_complete(s)
    reason = "launch complete" if launched else "launch not complete yet (guided build in progress, or not started)"
except Exception as exc:  # unreadable state: skip the data tasks rather than fail every task with an email
    launched, reason = False, f"state file not readable: {str(exc)[:200]}"
dbutils.jobs.taskValues.set(key="launched", value="true" if launched else "false")
(log.ok if launched else log.warn)(f"daily data tasks {'run' if launched else 'skipped'}: {reason}")
dbutils.notebook.exit("true" if launched else "false")
