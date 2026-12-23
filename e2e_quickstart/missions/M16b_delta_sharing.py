# Databricks notebook source
# MAGIC %md
# MAGIC # M16b · Share gold data with a partner (Delta Sharing)
# MAGIC Creates a **share** with two Lakeshore gold datasets and an **open-sharing recipient** (token-based, for partners
# MAGIC who don't use Databricks). Prints the activation link for the partner.
# MAGIC This notebook creates no compute. Check current Delta Sharing pricing before inviting partners.
# MAGIC Requires CREATE SHARE / CREATE RECIPIENT
# MAGIC on the metastore (ask your metastore admin if this fails). TEARDOWN deletes the share and recipient.

# COMMAND ----------

%pip install -q "databricks-sdk==0.174.0"
dbutils.library.restartPython()

# COMMAND ----------

import os, sys, datetime as dt
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
REPO = os.path.dirname(os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb))
sys.path.insert(0, f"{REPO}/src")
from launchpad import api, state, log, naming
from launchpad.config import LaunchpadConfig
w = api.client()
me = api.current_user(w)
try:
    _cat = w.metastores.current().default_catalog_name or ""
except Exception:
    _cat = ""
dbutils.widgets.text("catalog", _cat, "Catalog")
dbutils.widgets.text("schema", naming.DEFAULT_SCHEMA, "Schema")
cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), schema=dbutils.widgets.get("schema"))
s = state.load(w, cfg.catalog, cfg.schema)
EXPIRES = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=24)).replace(microsecond=0).isoformat()
def register(rtype, rid, name, **extra):
    state.register(w, cfg.catalog, cfg.schema, rtype, rid, name, "mission:M16", extra)
    log.ok(f"registered {rtype} {rid} (TEARDOWN removes it)")

# COMMAND ----------

share = f"launchpad_{cfg.schema}_share"[:60]
recipient = "launchpad-partner"
# Create the share first: it is the step that needs metastore privileges, so nothing else is created without them.
try:
    if not api.get_or_none(w, f"/api/2.1/unity-catalog/shares/{share}"):
        api.call(w, "POST", "/api/2.1/unity-catalog/shares", body={"name": share, "comment": "Quickstart sample share"})
except api.ApiError as exc:
    if exc.status == 403 or exc.error_code == "PERMISSION_DENIED" or "does not have" in str(exc):
        msg = ("Delta Sharing needs the CREATE SHARE and CREATE RECIPIENT privileges on the metastore, and you don't "
               "have them here. Ask your metastore admin to run:\n\n"
               f"    GRANT CREATE SHARE, CREATE RECIPIENT ON METASTORE TO `{me}`;\n\n"
               "then re-run this notebook. Nothing was created.")
        log.warn(msg)
        dbutils.notebook.exit("skipped: missing CREATE SHARE / CREATE RECIPIENT on the metastore")
    raise
register("share", share, share)
# Share snapshots as regular Delta tables (widest compatibility for open-sharing recipients)
for t in ("gold_daily_sales", "gold_product_performance"):
    spark.sql(f"CREATE OR REPLACE TABLE {cfg.table('share_' + t)} AS SELECT * FROM {cfg.table(t)}")
current = api.call(w, "GET", f"/api/2.1/unity-catalog/shares/{share}", query={"include_shared_data": "true"})
already = {o["name"] for o in (current.get("objects") or [])}
updates = [{"action": "ADD", "data_object": {"name": cfg.table_plain("share_" + t), "data_object_type": "TABLE",
                                             "shared_as": f"lakeshore.{t}"}}
           for t in ("gold_daily_sales", "gold_product_performance") if cfg.table_plain("share_" + t) not in already]
if updates:
    api.call(w, "PATCH", f"/api/2.1/unity-catalog/shares/{share}", body={"updates": updates})
rec = api.get_or_none(w, f"/api/2.1/unity-catalog/recipients/{recipient}") or api.call(
    w, "POST", "/api/2.1/unity-catalog/recipients",
    body={"name": recipient, "authentication_type": "TOKEN", "comment": "Quickstart sample partner"})
register("recipient", recipient, recipient)
api.call(w, "PATCH", f"/api/2.1/unity-catalog/shares/{share}/permissions",
         body={"changes": [{"principal": recipient, "add": ["SELECT"]}]})
link = (rec.get("tokens") or [{}])[0].get("activation_url")
log.ok(f"share {share} → recipient {recipient}")
print("Activation link (send to the partner; it works once):", link or "(already activated — rotate the token in Catalog Explorer)")
