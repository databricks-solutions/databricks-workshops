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
# MAGIC # Job gate (daily and pulse)
# MAGIC `job=daily`: the first task of `launchpad-02-daily`. Until the launch is complete (mission M0 passed, at the end
# MAGIC of chapter 5 of the guided build or of the whole launch job), the daily job's data tasks are skipped: the If/else
# MAGIC task `launched` reads the task value set here, and the data tasks depend on its `true` branch. The cost guard and
# MAGIC the spend alerts run either way. It also puts the pulse job's schedule back in line with the pace in the state
# MAGIC file (a redeploy pauses it).
# MAGIC
# MAGIC `job=pulse`: the first task of `launchpad-05-pulse` (steady pace). Sets `steady`, `pipeline_idle` and
# MAGIC `briefing_due`; with steady pace it starts the app if it's stopped, and with lean pace it pauses its own schedule.
# MAGIC
# MAGIC This task never fails, so a half-built deployment sends no failure emails.

# COMMAND ----------

from launchpad import pace

dbutils.widgets.text("job", "daily")
job = (dbutils.widgets.get("job") or "daily").strip().lower()

try:
    s = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    launched = state.launch_complete(s)
    reason = "launch complete" if launched else "launch not complete yet (guided build in progress, or not started)"
except Exception as exc:  # unreadable state: skip the data tasks rather than fail every task with an email
    s, launched, reason = {}, False, f"state file not readable: {str(exc)[:200]}"
pulse_job_id = ((s.get("resources") or {}).get("jobs") or {}).get("pulse")

if job == "pulse":
    busy, last_briefing = True, None
    try:
        busy = pace.pipeline_busy(w, cfg.pipeline_id or (s.get("resources") or {}).get("pipeline_id"))
    except Exception as exc:
        log.warn(f"pipeline state unknown ({str(exc)[:160]}); skipping this hour's update")
    try:
        row = spark.sql(f"SELECT max(briefing_date) AS d FROM {cfg.table('genie_briefings')} "
                        "WHERE status = 'answered'").first()
        last_briefing = row["d"] if row else None
    except Exception:  # table missing (older bootstrap): the briefing notebook creates it
        last_briefing = None
    d = pace.pulse_decision(s, launched=launched, pipeline_busy=busy, last_briefing_date=last_briefing)
    for k in ("steady", "pipeline_idle", "briefing_due"):
        dbutils.jobs.taskValues.set(key=k, value="true" if d[k] else "false")
    if d["steady"]:
        try:
            app = pace.ensure_app_running(w, ((s.get("resources") or {}).get("app") or {}).get("name") or cfg.app_name)
            log.info(f"app: {app}")
        except Exception as exc:
            log.warn(f"couldn't check or start the app: {str(exc)[:200]}")
    elif launched and pulse_job_id:
        try:
            log.info(f"pulse schedule: {pace.reconcile(w, s, pulse_job_id)} (pace is {d['mode']})")
        except Exception as exc:
            log.warn(f"couldn't pause the pulse schedule: {str(exc)[:200]}")
    (log.ok if d["steady"] else log.warn)(f"pulse: {d['reason']}")
    dbutils.notebook.exit("true" if d["steady"] else "false")

# job == daily
dbutils.jobs.taskValues.set(key="launched", value="true" if launched else "false")
(log.ok if launched else log.warn)(f"daily data tasks {'run' if launched else 'skipped'}: {reason}")
if launched and pulse_job_id:
    try:
        log.info(f"pace {pace.mode(s)} · pulse schedule: {pace.reconcile(w, s, pulse_job_id)}")
    except Exception as exc:  # never fail the gate
        log.warn(f"couldn't reconcile the pulse schedule: {str(exc)[:200]}")
dbutils.notebook.exit("true" if launched else "false")
