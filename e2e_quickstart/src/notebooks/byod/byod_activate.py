# Databricks notebook source
# MAGIC %md
# MAGIC # Launchpad · Bring Your Own Data — activate
# MAGIC Switches the demo from synthetic data to **your** data:
# MAGIC 1. re-validates the mapping (stops on any ❌),
# MAGIC 2. moves the synthetic landing files to `landing/_archive/<timestamp>/`,
# MAGIC 3. exports your mapped data (last `window_days`) into the landing volume in the contract format,
# MAGIC 4. sets `data_mode = byod` in the Launchpad state (the daily job then exports one new day of your data),
# MAGIC 5. runs a **full refresh** of the pipeline so bronze → silver → gold, dashboards, Genie, the app and the
# MAGIC    Lakebase synced table are rebuilt on your data.
# MAGIC Cost: one pipeline full refresh (typically a few dollars at list price for ≤ 90 days of data; list prices measured in a
# MAGIC test workspace, AWS us-east-1, Dec 2026; yours may differ).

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

# COMMAND ----------

import datetime as dt
from launchpad.byod import mapping as bm
from launchpad.byod.validate import validate
from launchpad.byod import spark_export

dbutils.widgets.text("mapping_path", f"{cfg.state_dir}/byod_mapping.yml")
mapping = bm.loads(w.files.download(dbutils.widgets.get("mapping_path")).contents.read().decode())
report = validate(mapping, lambda sql: [r.asDict(recursive=True) for r in spark.sql(sql).collect()])
print(report.to_markdown())
if not report.ok:
    raise RuntimeError("Mapping has blocking issues — run byod_validate, fix them, then activate again.")

# COMMAND ----------

stamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
moved = spark_export.archive_synthetic_landing(dbutils, cfg, stamp)
log.ok(f"archived synthetic landing folders: {len(moved)}")
written = spark_export.export(spark, dbutils, cfg, mapping, mode="history")
log.ok(f"exported your data: {written}")

def _set_mode(s):
    s.setdefault("config", {})["data_mode"] = "byod"
    s["config"]["byod_activated_at"] = stamp
state.update(w, cfg.catalog, cfg.schema, _set_mode)

# COMMAND ----------

import time
s = state.load(w, cfg.catalog, cfg.schema)
pipeline_id = cfg.pipeline_id or s["resources"].get("pipeline_id")
upd = api.call(w, "POST", f"/api/2.0/pipelines/{pipeline_id}/updates", body={"full_refresh": True})
update_id = upd["update_id"]
log.step(f"pipeline full refresh started: {w.config.host}/pipelines/{pipeline_id}/updates/{update_id}")
while True:
    u = api.call(w, "GET", f"/api/2.0/pipelines/{pipeline_id}/updates/{update_id}")["update"]
    if u["state"] in ("COMPLETED", "FAILED", "CANCELED"):
        break
    time.sleep(20)
if u["state"] != "COMPLETED":
    raise RuntimeError(f"pipeline update {u['state']}")
n = spark.table(cfg.table_plain("gold_customer_360")).count()
log.ok(f"gold rebuilt on your data: gold_customer_360 has {n:,} customers")
state.update(w, cfg.catalog, cfg.schema, lambda s: state.set_mission(s, "M15", "done", f"byod active, {n} customers"))
