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
# MAGIC # Synced table: gold_customer_360 -> Lakebase (SNAPSHOT)
# MAGIC Creates the synced table if missing, otherwise drops and re-creates it (Autoscaling has no in-place refresh
# MAGIC call in SDK 0.174, so a re-create is the refresh). The UC destination must be a NEW name, so it is
# MAGIC `<catalog>.<schema>.gold_customer_360_lakebase`, which lands in Postgres as `<schema>.gold_customer_360_lakebase`.
# MAGIC The Postgres table name is recorded in the state registry as type `synced_table`.

# COMMAND ----------

import time
from launchpad import lakebase

project = cfg.lakebase_project
database = cfg.lakebase_database
source = cfg.table_plain("gold_customer_360")
table_id = cfg.table_plain("gold_customer_360_lakebase")   # synced table id = {catalog}.{schema}.{table} (new name)
pg_table = lakebase.pg_table_name(cfg.schema, "gold_customer_360_lakebase")

existing = None
try:
    existing = lakebase.get_synced_table(w, table_id)
except Exception:
    existing = None

t0 = time.time()
refreshed = False
if existing is not None:
    # In-place refresh: re-run the synced table's managed pipeline (no downtime for the app, grants survive).
    try:
        st_ = lakebase.refresh_synced_table(w, table_id)
        refreshed = st_ == "COMPLETED"
        log.ok(f"synced table refreshed in place ({st_}, {time.time() - t0:.0f}s)")
    except Exception as e:
        log.warn(f"in-place refresh failed ({e}); re-creating the synced table")
        lakebase.delete_synced_table(w, table_id)
if not refreshed:
    log.step(f"creating synced table {table_id} -> {pg_table}")
    lakebase.create_synced_table(w, source, table_id, ["customer_id"], project, database=database, wait=True)
state_name = lakebase.wait_synced_table_online(w, table_id)
log.ok(f"synced table online in {time.time() - t0:.0f}s ({state_name})")

conn = lakebase.connect(w, project, database=database)
try:
    # Grant the app's service principal access to the OLTP tables and the synced table (idempotent, every run).
    app_role = (state.load(w, cfg.catalog, cfg.schema).get("resources", {}).get("app") or {}).get("sp_client_id")
    if app_role and lakebase.role_exists(conn, app_role):
        lakebase.run_ddl(conn, lakebase.app_grant_statements(app_role, cfg.schema))
        log.ok(f"granted the app role {app_role} access to app_orders, inventory and {pg_table}")
    else:
        log.warn("app service-principal role not found in Postgres yet; app grants skipped")
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {pg_table}")
        n = cur.fetchone()[0]
        cur.execute(f"SELECT customer_id FROM {pg_table} LIMIT 1")
        sample = cur.fetchone()[0]
        t1 = time.perf_counter()
        cur.execute(f"SELECT * FROM {pg_table} WHERE customer_id = %s", (sample,))
        cur.fetchall()
        lookup_ms = (time.perf_counter() - t1) * 1000
finally:
    conn.close()
log.ok(f"{pg_table}: {n} rows; point lookup {lookup_ms:.1f} ms")

state.update(w, cfg.catalog, cfg.schema, lambda s: state.add_registry_entry(
    s, "synced_table", table_id, name=pg_table, created_by="launch",
    extra={"pg_table": pg_table, "source": source, "database": database, "project": project,
           # the managed sync pipeline bills separately: the cost guard attributes it via this id
           "pipeline_id": getattr(getattr(lakebase.get_synced_table(w, table_id), "status", None), "pipeline_id", None)}))
dbutils.notebook.exit(str({"pg_table": pg_table, "rows": n, "lookup_ms": round(lookup_ms, 1)}))
