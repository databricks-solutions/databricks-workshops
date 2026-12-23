# Databricks notebook source
# MAGIC %md
# MAGIC # Quickstart · Bring Your Own Data — validate
# MAGIC Checks your mapping (`/Volumes/<catalog>/<schema>/state/byod_mapping.yml`) against your real tables:
# MAGIC it compiles, keys are unique and non-null, types cast, values fit the contract, facts fall in the window,
# MAGIC and orders/lines/products/customers join up. Read-only: only SELECTs over your sources.
# MAGIC If no mapping exists yet, a template is written for you (or ask Genie Code: `@launchpad-byod`).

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

import io
from launchpad.byod import mapping as bm
from launchpad.byod.validate import validate

dbutils.widgets.text("mapping_path", f"{cfg.state_dir}/byod_mapping.yml")
path = dbutils.widgets.get("mapping_path")
try:
    text = w.files.download(path).contents.read().decode()
except Exception:
    w.files.upload(path, io.BytesIO(bm.TEMPLATE.encode()), overwrite=True)
    log.warn(f"No mapping found — wrote a template to {path}. Fill it in (or use Genie Code @launchpad-byod) and re-run.")
    dbutils.notebook.exit("template_written")

mapping = bm.loads(text)
report = validate(mapping, lambda sql: [r.asDict(recursive=True) for r in spark.sql(sql).collect()])
displayHTML("<div style='font-family:system-ui'>" + __import__("html").escape(report.to_markdown()).replace("\n", "<br>") + "</div>")
print(report.to_markdown())

# COMMAND ----------

import pandas as pd
spark.createDataFrame(pd.DataFrame([c.to_dict() for c in report.checks]))     .write.mode("overwrite").option("overwriteSchema", True).saveAsTable(cfg.table_plain("byod_validation"))
state.update(w, cfg.catalog, cfg.schema,
             lambda s: state.set_mission(s, "M15", "pending" if report.ok else "failed",
                                         f"validation {report.counts}"))
dbutils.notebook.exit("ok" if report.ok else "failed")
