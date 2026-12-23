# Databricks notebook source
# MAGIC %md
# MAGIC # Quickstart · Metric view
# MAGIC Creates the Unity Catalog metric view `mv_lakeshore_sales` over `gold_sales_lines`. The deploy-time setup job runs
# MAGIC it after the first pipeline update, because the Genie Agent reads the metric view and the bundle creates the
# MAGIC Genie Agent right after this job. The launch's provision step re-creates it after the 90-day history. Safe to
# MAGIC re-run.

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

# COMMAND ----------

from launchpad import sqlfiles

log.banner(f"Quickstart metric view · {cfg.catalog}.{cfg.schema}")
for stmt in sqlfiles.render(f"{files_root}/src/sql/metric_views/mv_lakeshore_sales.sql",
                            catalog=cfg.catalog, schema=cfg.schema):
    spark.sql(stmt)
n = spark.sql(f"SELECT MEASURE(`Revenue`) AS r FROM {cfg.table('mv_lakeshore_sales')}").collect()[0][0] or 0
log.ok(f"metric view mv_lakeshore_sales ready (revenue so far {n:,.0f})")
dbutils.notebook.exit("ok")
