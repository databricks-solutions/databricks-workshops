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
# MAGIC # Lakebase setup
# MAGIC Creates the app tables `app_orders` and `inventory` (CONTRACTS 6.3) in Postgres's default schema `public` in the project's built-in database and seeds `inventory`
# MAGIC with every physical store x the top 300 products (on_hand 0..200, deterministic). Idempotent.

# COMMAND ----------

from launchpad import lakebase

project = cfg.lakebase_project
database = cfg.lakebase_database
TOP_PRODUCTS = 300

conn = lakebase.connect(w, project, database=database)
try:
    lakebase.ensure_app_tables(conn)
    log.ok(f"app tables ready in {project}/{database}")

    stores = [r["store_id"] for r in
              spark.table(cfg.table_plain("silver_stores")).where("store_id <> 'S000'").select("store_id").collect()]
    top = spark.table(cfg.table_plain("gold_product_performance"))
    top_ids = [r["product_id"] for r in
               top.orderBy("units_30d", "product_id", ascending=[False, True]).limit(TOP_PRODUCTS).select("product_id").collect()]
    if len(top_ids) < TOP_PRODUCTS:
        top_ids = [r["product_id"] for r in
                   spark.table(cfg.table_plain("silver_products")).orderBy("product_id").limit(TOP_PRODUCTS)
                   .select("product_id").collect()]
    seeded = lakebase.seed_inventory(conn, stores, top_ids)
    log.ok(f"inventory seeded: {len(stores)} stores x {len(top_ids)} products = {seeded} rows (ON CONFLICT DO NOTHING)")
finally:
    conn.close()

def _record(s):
    s.setdefault("resources", {}).setdefault("lakebase", {}).update({
        "project": project, "branch": cfg.lakebase_branch, "endpoint": cfg.lakebase_endpoint,
        "database": database,
    })

state.update(w, cfg.catalog, cfg.schema, _record)
dbutils.notebook.exit(f"ops ready; inventory rows {seeded}")
