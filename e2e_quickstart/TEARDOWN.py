# Databricks notebook source
# MAGIC %md
# MAGIC # 🧹 Databricks End-to-End Quickstart — TEARDOWN
# MAGIC
# MAGIC Deletes **everything** the Quickstart created: the app, jobs, pipeline, warehouses, dashboards, alerts, Genie Agent,
# MAGIC Lakebase project (permanently), synced tables, optional endpoints, the schema `e2e_quickstart_launchpad` (all tables
# MAGIC and volumes), Genie Code skills from earlier releases, and its bundle files. It then restores any workspace
# MAGIC settings it changed and **verifies that nothing is left**.
# MAGIC
# MAGIC Use this notebook rather than the bundle's **Destroy** button: Destroy removes only the bundle's resources, while
# MAGIC TEARDOWN also removes what the launch created through the API, and then runs Destroy itself.
# MAGIC
# MAGIC It does **not** delete this Git folder, other workspace content, or historical records such as query history
# MAGIC and billing usage (those are system tables).
# MAGIC
# MAGIC 1. Run all — the first pass is a **dry run** that lists what will be deleted.
# MAGIC 2. Type `DELETE QUICKSTART` in the **confirm** widget and re-run the last cells.
# MAGIC 3. In Genie Code, remove the skills folder you added: **Customizations** → **Skills** → **Folders** → remove
# MAGIC    `…/e2e_quickstart/.agents/skills` (this deletes no files; it's a setting of yours, which TEARDOWN can't change).

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk==0.174.0" "psycopg[binary]>=3.2,<3.3" "pyyaml>=6,<7"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
REPO = os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb)
sys.path.insert(0, f"{REPO}/src")
from launchpad import api, deployer, launcher, log, naming, state
from launchpad.config import LaunchpadConfig
w = api.client()
me = api.current_user(w)
# The bundle target for this workspace: the one whose workspace.host matches, otherwise the default `dev`.
targets = deployer.bundle_targets(REPO)
TARGET = deployer.target_for_host(targets, w.config.host)
TARGET_VARIABLES = deployer.target_variables(targets, TARGET)
print(f"Repo: {REPO}\nUser: {me}\nWorkspace: {w.config.host}\nBundle target: {TARGET}")

dbutils.widgets.text("catalog", str(TARGET_VARIABLES.get("catalog") or "workspace"), "1 · Catalog")
dbutils.widgets.text("demo_id", naming.DEFAULT_DEMO_ID, "2 · Demo id (advanced)")
dbutils.widgets.text("confirm", "", "3 · Type DELETE QUICKSTART to confirm")
from launchpad import teardown
cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), demo_id=dbutils.widgets.get("demo_id"))
saved_state = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)   # keep a copy: the schema (and state file) will be dropped

# COMMAND ----------

# MAGIC %md
# MAGIC ### Plan (dry run)

# COMMAND ----------

plan = teardown.run(w, cfg, dry_run=True, state=saved_state)
print(f"{len(plan['planned'])} resources will be deleted:\n")
print(teardown.format_table(plan["planned"]))
if plan["errors"]:
    log.warn(f"discovery warnings: {plan['errors']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Delete

# COMMAND ----------

if dbutils.widgets.get("confirm").strip() != "DELETE QUICKSTART":
    dbutils.notebook.exit("Not confirmed — type DELETE QUICKSTART in widget 3 and re-run this cell.")

result = teardown.run(w, cfg, confirm="DELETE QUICKSTART", dry_run=False, state=saved_state, include_bundle_root=False)
print(teardown.format_table(result["results"]))
try:  # clean up the bundle's own deployment state (resources are already gone)
    deployer.destroy(w, REPO, {"catalog": cfg.catalog, "demo_id": cfg.demo_id, "notification_email": me},
                     target=TARGET)
except Exception as e:
    log.warn(f"bundle destroy (best-effort cleanup of bundle state): {str(e)[:300]}")
final = teardown.run(w, cfg, confirm="DELETE QUICKSTART", dry_run=False, state=saved_state, include_bundle_root=True,
                     wait_s=20)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Verify

# COMMAND ----------

check = teardown.run(w, cfg, dry_run=True, state=saved_state)
if final.get("clean") and not check["planned"]:
    log.ok("Teardown complete — 0 Quickstart resources remaining.")
else:
    print(teardown.format_table(check["planned"] or final.get("failed", [])))
    raise RuntimeError("Some resources could not be deleted — see the table above, fix and re-run the Delete cell.")
