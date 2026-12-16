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
# MAGIC # Export Lakebase app orders to Delta
# MAGIC Snapshots `app_orders` (Lakebase) into the regular Delta table `lb_app_orders`, which the pipeline reads as
# MAGIC `silver_app_orders`. Full snapshot via INSERT OVERWRITE (keeps the bootstrap schema); creates the table if missing.

# COMMAND ----------

from launchpad import lakebase, sqlfiles

table = cfg.table_plain("lb_app_orders")
for stmt in sqlfiles.render(f"{cfg.files_root}/src/sql/governance/bootstrap_tables.sql",
                            catalog=cfg.catalog, schema=cfg.schema):
    if "lb_app_orders" in stmt:
        spark.sql(stmt)

conn = lakebase.connect(w, cfg.lakebase_project, database=cfg.lakebase_database)
try:
    with conn.cursor() as cur:
        cur.execute("""SELECT order_id::text, customer_id, product_id, store_id, quantity, amount::text,
                              status, created_at AT TIME ZONE 'UTC' FROM app_orders""")
        rows = cur.fetchall()
finally:
    conn.close()

schema = ("order_id string, customer_id string, product_id string, store_id string, quantity int, "
          "amount string, status string, created_at timestamp")
from pyspark.sql import functions as F
df = (spark.createDataFrame(rows, schema)
      .withColumn("amount", F.col("amount").cast("decimal(12,2)")))
df.createOrReplaceTempView("v_lb_app_orders_export")
spark.sql(f"INSERT OVERWRITE {table} SELECT order_id, customer_id, product_id, store_id, quantity, amount, status, "
          f"created_at FROM v_lb_app_orders_export")
n = spark.table(table).count()
log.ok(f"exported {n} app_orders rows -> {table}")
dbutils.notebook.exit(str({"rows": n, "table": table}))
