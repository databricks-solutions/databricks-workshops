# Databricks notebook source
# MAGIC %md
# MAGIC # Quickstart · Provision
# MAGIC Runs after the launch's pipeline full refresh (needs the gold tables):
# MAGIC 1. Unity Catalog **metric view** `mv_lakeshore_sales` (semantic layer for dashboards, Genie and the app; the
# MAGIC    deploy-time setup job created it first, this re-creates it)
# MAGIC 2. **Column masks** on raw PII in `silver_customers`
# MAGIC 3. **App access**: UC grants + permission for the app to put itself to sleep when idle
# MAGIC 4. **Genie Agent** `Quickstart · Lakeshore Analyst`: the deploy created it (a bundle resource, after the setup job
# MAGIC    built its tables); this records its id and lets the app run it
# MAGIC 5. **Publish dashboards** with embedded credentials (the app embeds the executive dashboard)
# MAGIC 6. **Genie Code skills**: nothing to install (Genie Code loads them from the Git folder's `.agents/skills`)
# MAGIC
# MAGIC Every step is idempotent and recorded in the Quickstart state file so TEARDOWN can remove it.

# COMMAND ----------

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
files_root = _lp_files_root()

# Exact resource ids passed by the job (bundle references) — used instead of name lookups.
for _k in ("setup_job_id", "launch_job_id", "daily_job_id", "evening_guard_job_id", "warehouse_fit_job_id",
           "pulse_job_id", "executive_dashboard_id", "finops_dashboard_id", "warehouse_fit_dashboard_id", "genie_space_id",
           "app_idle_stop_minutes"):
    try:
        cfg.extra[_k] = dbutils.widgets.get(_k)
    except Exception:
        pass

# COMMAND ----------

import os
from launchpad import provision, sqlfiles

log.banner(f"Quickstart provision · {cfg.catalog}.{cfg.schema}")
user = api.current_user(w)
s = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
_loaded = __import__("copy").deepcopy(s)   # lakebase_setup writes the state in parallel: only our changes go back
provision.populate_state(w, cfg, s)
problems = []

def run_sql_file(rel_path):
    path = f"{files_root}/{rel_path}"
    if not os.path.exists(path):
        log.warn(f"{rel_path} not found — skipped")
        return False
    for stmt in sqlfiles.render(path, catalog=cfg.catalog, schema=cfg.schema):
        spark.sql(stmt)
    return True

# COMMAND ----------

# 1. Metric view
try:
    if run_sql_file("src/sql/metric_views/mv_lakeshore_sales.sql"):
        state.add_registry_entry(s, "metric_view", cfg.table_plain("mv_lakeshore_sales"), "mv_lakeshore_sales")
        n = spark.sql(f"SELECT MEASURE(`Revenue`) AS r FROM {cfg.table('mv_lakeshore_sales')}").collect()[0][0]
        log.ok(f"metric view mv_lakeshore_sales ready (total revenue {n:,.0f})")
except Exception as e:
    problems.append(f"metric view: {e}")
    log.fail(f"metric view: {e}")

# 2. PII column masks: the functions are created by bootstrap and attached by the pipeline (silver.sql) — confirm
try:
    _masks = spark.sql(f"SELECT column_name FROM {cfg.catalog}.information_schema.column_masks "
                       f"WHERE table_schema = '{cfg.schema}' AND table_name = 'silver_customers'").collect()
    if len(_masks) >= 3:
        log.ok(f"PII column masks on silver_customers: {sorted(r.column_name for r in _masks)} "
               "(unmasked for group launchpad_pii_readers)")
    else:
        problems.append(f"pii masks: expected 3 masked columns on silver_customers, found {len(_masks)}")
except Exception as e:
    problems.append(f"pii masks: {e}")
    log.fail(f"pii masks: {e}")

# COMMAND ----------

# 3. App access
app = s["resources"].get("app", {})
sp = app.get("sp_client_id")
if sp:
    for g in provision.app_grant_statements(cfg, sp):
        try:
            spark.sql(g)
            log.ok(g)
        except Exception as e:
            problems.append(f"grant: {g}: {e}")
            log.fail(f"{g}: {e}")
    try:
        provision.grant_app_manage_self(w, cfg.app_name, sp)
        log.ok(f"app service principal can stop {cfg.app_name} when idle")
    except Exception as e:
        log.warn(f"could not grant CAN_MANAGE on the app to its service principal (idle self-sleep disabled): {e}")
else:
    log.warn("app not found in workspace yet; skipping app grants (re-run this notebook after the app is deployed)")

# COMMAND ----------

# 4. Genie Agent (a bundle resource: record its id and give the app access)
try:
    space_id = provision.record_genie_space(w, cfg, s)
    log.ok(f"Genie Agent ready: {w.config.host}/genie/rooms/{space_id}")
    if sp:
        try:
            provision.grant_genie_space(w, space_id, sp)
            log.ok("app service principal can run the Genie Agent")
        except Exception as e:
            log.warn(f"Genie permission for the app failed (Ask Genie in the app will be unavailable): {e}")
except Exception as e:
    problems.append(f"Genie Agent: {e}")
    log.fail(f"Genie Agent: {e}")

# 5. Publish dashboards with embedded credentials
pub = provision.publish_dashboards(w, s["resources"].get("dashboards", {}), cfg.sql_warehouse_id)
log.ok(f"dashboards: {pub}")

# 6. Genie Code skills: nothing to install. Genie Code loads them straight from the Git folder (Customizations →
#    Skills → Add from workspace folder → <git folder>/e2e_quickstart/.agents/skills); see README "Run the workshop".
log.ok(f"Genie Code skills ship in {files_root}/.agents/skills (add your Git folder's copy in Genie Code → Customizations)")

# COMMAND ----------

state.update(w, cfg.catalog, cfg.schema, lambda fresh: state.apply_changes(fresh, _loaded, s))
if problems:
    raise RuntimeError("provision finished with problems:\n - " + "\n - ".join(problems))
log.ok("provision complete")
dbutils.notebook.exit("ok")
