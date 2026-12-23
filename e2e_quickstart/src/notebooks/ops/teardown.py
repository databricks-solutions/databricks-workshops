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
# MAGIC ## Quickstart teardown
# MAGIC **Dry run by default.** To delete, set `dry_run` to false and type `DELETE QUICKSTART` in `confirm`.
# MAGIC Only objects that carry the Quickstart name AND (the demo tag, a state-file entry, or a Quickstart folder) are
# MAGIC touched. The Git folder that holds this notebook is never deleted.

# COMMAND ----------
from launchpad import teardown

dbutils.widgets.text("confirm", "")
dbutils.widgets.text("dry_run", "true")
dbutils.widgets.text("include_bundle_root", "true")
confirm = (dbutils.widgets.get("confirm") or "").strip()
dry_run = (dbutils.widgets.get("dry_run") or "true").strip().lower() in ("true", "1", "yes")
include_root = (dbutils.widgets.get("include_bundle_root") or "true").strip().lower() in ("true", "1", "yes")

summary = teardown.run(w, cfg, confirm=confirm, dry_run=dry_run, include_bundle_root=include_root)
if dry_run:
    log.banner("teardown plan (dry run) - nothing deleted")
    print(teardown.format_table(summary["planned"]))
else:
    log.banner("teardown results")
    print(teardown.format_table(summary["results"]))
    print("\nleftovers:", summary["leftovers"] or "none")
    print("kept (not Quickstart):", [k["name"] for k in summary["remaining_kept"]] or "none")
    if not summary["clean"]:
        raise RuntimeError(f"teardown incomplete: {len(summary['failed'])} failed, {len(summary['leftovers'])} leftovers")
    log.ok("0 Quickstart resources remaining")

# COMMAND ----------
dbutils.notebook.exit(str(summary.get("clean", "dry-run")))
