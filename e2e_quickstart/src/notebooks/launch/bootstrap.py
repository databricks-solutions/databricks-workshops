# Databricks notebook source
# MAGIC %md
# MAGIC # Quickstart · Bootstrap
# MAGIC Initializes the Quickstart state file (resource registry), records the IDs of everything the bundle deployed,
# MAGIC and creates the two tables the pipeline and the app need before the first pipeline run
# MAGIC (`lb_app_orders`, `bronze_app_events`). Safe to re-run.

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

from launchpad import provision, sqlfiles

log.banner(f"Quickstart bootstrap · {cfg.catalog}.{cfg.schema}")
s = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
_loaded = __import__("copy").deepcopy(s)
provision.populate_state(w, cfg, s)
state.update(w, cfg.catalog, cfg.schema, lambda fresh: state.apply_changes(fresh, _loaded, s))
r = s["resources"]
log.ok(f"state initialized at {state.state_path(cfg.catalog, cfg.schema)}")
log.info(f"warehouses: sql={r.get('sql_warehouse_id')} rt={r.get('rt_warehouse_id')} · pipeline={r.get('pipeline_id')}")
log.info(f"jobs={r.get('jobs')} · dashboards={r.get('dashboards')}")
log.info(f"app={r.get('app', {}).get('name')} ({r.get('app', {}).get('compute_state')}) · lakebase={r.get('lakebase', {}).get('project')}")

# COMMAND ----------

# Tables owned by the daily job (lb_app_orders) and the app/Zerobus (bronze_app_events) must exist before the
# pipeline's first run so silver_app_orders / silver_app_events can read them.
# The PII mask functions must exist before the pipeline creates silver_customers with its column masks.
for rel in ("src/sql/governance/bootstrap_tables.sql", "src/sql/ops/ops_tables.sql", "src/sql/governance/pii_masks.sql"):
    for stmt in sqlfiles.render(f"{files_root}/{rel}", catalog=cfg.catalog, schema=cfg.schema):
        spark.sql(stmt)
        log.ok(stmt.strip().splitlines()[0][:110])

# COMMAND ----------

dbutils.notebook.exit("ok")
