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
# MAGIC # Warehouse Fit: Lakehouse//RT vs Serverless SQL
# MAGIC
# MAGIC Runs the same queries on both warehouses (Small, same run), and optionally analyses this workspace's
# MAGIC own `system.query.history`. Output: Delta tables `fit_*` in the demo schema, an HTML and Markdown report in
# MAGIC the `reports` volume, and the Lakeview dashboard. Reads only. The replay gate and budget guard are in
# MAGIC `launchpad.fit.history` and `launchpad.fit.runner`. Docs: `docs/WAREHOUSE_FIT.md`.

# COMMAND ----------

from launchpad.fit import runner as fit_runner

EXTRA_WIDGETS = {
    "mode": "synthetic",
    "quick": "false",
    "lookback_days": "14",
    "max_patterns": "25",
    "replays_per_pattern": "5",
    "concurrency": "8",
    "concurrency_seconds": "45",
    "max_replay_usd": "10",
    "replay": "true",
    "source_warehouse_ids": "",
}


def _widget(name, default):
    try:
        return dbutils.widgets.get(name)
    except Exception:
        dbutils.widgets.text(name, default)
        return dbutils.widgets.get(name)


params = fit_runner.FitParams.from_widgets({k: _widget(k, v) for k, v in EXTRA_WIDGETS.items()})
log.banner(f"Warehouse Fit · mode={params.mode} · quick={params.quick} · lookback={params.lookback_days}d")
result = fit_runner.run_fit(w, cfg, params)
print(result)
