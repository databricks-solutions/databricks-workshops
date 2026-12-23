# Databricks notebook source
# MAGIC %md
# MAGIC # 🚀 Databricks End-to-End Quickstart — START HERE
# MAGIC
# MAGIC **A 30-day guided tour of the Databricks Data Intelligence Platform**, built on a fictional omni-channel
# MAGIC retailer, *Lakeshore Outfitters*. This notebook deploys the workshop (or confirms the deployment if you used
# MAGIC **Open in Databricks**), then builds the platform in **five chapters** — data, pipeline, Lakebase and the app,
# MAGIC BI and Genie, cost and benchmarks — and hands you a **Launch card** with links to every asset.
# MAGIC
# MAGIC | You get | Built with |
# MAGIC |---|---|
# MAGIC | Ingestion of orders, clickstream, support tickets & app events | Auto Loader · Zerobus Ingest · Lakebase |
# MAGIC | A governed medallion pipeline with data-quality rules and AI enrichment | Lakeflow Spark Declarative Pipelines · AI Functions |
# MAGIC | Orchestration, alerts and a daily heartbeat | Lakeflow Jobs · SQL alerts (+ Genie Code analysis) |
# MAGIC | BI and a semantic layer | Serverless SQL · Metric views · AI/BI dashboards · Genie Agents |
# MAGIC | Low-latency serving + an RT vs Serverless SQL report | Lakehouse Real-Time (Lakehouse//RT) · Warehouse Fit report |
# MAGIC | An operational app with an embedded dashboard and an AI assistant | Databricks Apps · Lakebase · Foundation Model APIs |
# MAGIC | Cost guardrails for the whole month | System tables · FinOps dashboard · cost guard |
# MAGIC | Guided missions and further-exploration prompts | Genie Code skills + prompts |
# MAGIC
# MAGIC ## Two ways to run it
# MAGIC
# MAGIC **A · Guided with Genie Code (recommended).** Genie Code runs these cells one at a time and explains each layer as it
# MAGIC appears.
# MAGIC 1. Once: Genie Code → **Customizations** → **Skills** → **New** → **Add from workspace folder** → pick this Git
# MAGIC    folder's `e2e_quickstart/.agents/skills`. The skills load straight from the folder; nothing is installed.
# MAGIC 2. Open Genie Code in this notebook (Agent mode) and paste the start prompt from `prompts/start.md`:
# MAGIC    `@launchpad-start Get me started with the Databricks End-to-End Quickstart in this workspace.`
# MAGIC 3. Come back any time with `@launchpad-start continue`.
# MAGIC
# MAGIC **B · Run all.** Check the widgets at the top (the defaults usually work), then **Run all**: about **50 minutes**,
# MAGIC most of it the first pipeline run and a baseline benchmark.
# MAGIC
# MAGIC Every bundle resource is named `[e2e_quickstart] …`, the schema is `e2e_quickstart_launchpad`, and the **TEARDOWN**
# MAGIC notebook removes everything.
# MAGIC
# MAGIC > **Heads-up on cost:** this is a real platform running in your own workspace, so it uses real Databricks usage. The
# MAGIC > full 30-day experience (the setup, a month of daily data, the app, and the missions and explorations you choose)
# MAGIC > typically comes to **around $1,000 at list price**. You decide how much you explore; the spend alerts and the cost
# MAGIC > guard help you stay under the limit you set (`budget_usd`, default $1,000), and TEARDOWN removes everything when
# MAGIC > you're done.
# MAGIC
# MAGIC > **Requirements** (details in README.md): a trial or company workspace (not Free Edition), serverless compute,
# MAGIC > workspace admin (recommended), **Lakehouse//RT** (an admin turns it on under **Previews**), a
# MAGIC > catalog on your own cloud storage (Lakehouse//RT can't read Default Storage), and
# MAGIC > **all 12 previews** in README.md's "Previews to turn on" list, turned on before you start (preflight checks them).
# MAGIC
# MAGIC > **Existing workspace?** Open in Databricks deploys right away with the settings in `databricks.yml`. Set your
# MAGIC > catalog (and anything else you change) on its `dev` target, then deploy again from the **Deployments** panel or
# MAGIC > here. The widgets below start from those values. See "Deploy in an existing workspace" in README.md.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1 · Install the Quickstart library

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk==0.174.0" "psycopg[binary]>=3.2,<3.3" "pyyaml>=6,<7"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2 · Settings  *(change the widgets at the top, then re-run from here)*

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

def _from_target(name, fallback):
    """The value the bundle target sets for this variable (README.md, "Deploy in an existing workspace")."""
    v = TARGET_VARIABLES.get(name)
    return str(v) if v not in (None, "") and "${" not in str(v) else fallback

dbutils.widgets.text("catalog", _from_target("catalog", "workspace"), "1 · Catalog")
dbutils.widgets.text("notification_email", _from_target("notification_email", me), "2 · Email for alerts")
dbutils.widgets.text("budget_usd", _from_target("budget_usd", "1000"), "3 · Spend limit (USD)")
TIMEZONES = ["UTC", "America/Los_Angeles", "America/Denver", "America/Chicago", "America/New_York",
             "America/Sao_Paulo", "Europe/London", "Europe/Berlin", "Asia/Kolkata", "Asia/Singapore", "Asia/Tokyo",
             "Australia/Sydney"]
_tz = _from_target("timezone", "UTC")
dbutils.widgets.dropdown("timezone", _tz, TIMEZONES + ([_tz] if _tz not in TIMEZONES else []), "4 · Time zone")
dbutils.widgets.dropdown("data_mode", "synthetic", ["synthetic", "byod"], "5 · Data (advanced)")
dbutils.widgets.dropdown("relaunch", "no", ["no", "yes"], "6 · Re-run chapters already done")
dbutils.widgets.dropdown("overwrite_dashboards", "no", ["no", "yes"], "7 · Overwrite my dashboard edits")
dbutils.widgets.dropdown("redeploy", "no", ["no", "yes"], "8 · Deploy again if already deployed")
dbutils.widgets.dropdown("pace", "keep", ["keep", "lean", "steady"], "9 · Pace (after the launch)")

cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), budget_usd=dbutils.widgets.get("budget_usd"),
                      data_mode=dbutils.widgets.get("data_mode"),
                      notification_email=dbutils.widgets.get("notification_email"))
variables = {
    "catalog": cfg.catalog, "notification_email": cfg.notification_email, "budget_usd": int(cfg.budget_usd),
    "timezone": dbutils.widgets.get("timezone"), "data_mode": cfg.data_mode,
}
RERUN = dbutils.widgets.get("relaunch") == "yes"

from IPython.display import HTML, clear_output, display
from launchpad import chapters, context


def _progress(title):
    """Live task progress of a chapter's job run (chapters.run calls it every 15 s)."""
    def show(run):
        clear_output(wait=True)
        display(HTML(launcher.render_html(run, title)))
    return show


import json
print(f"Schema: {cfg.catalog}.{cfg.schema}")
print(json.dumps(variables, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3 · Preflight checks
# MAGIC Verifies permissions, previews, storage, models and system tables (read-only). The deploy (its setup job) and chapter 1 re-run it and fix the safe items for you (e.g. enabling Genie Code analysis on alerts), recording each change so TEARDOWN can restore it.

# COMMAND ----------

from launchpad import preflight
report = preflight.run_preflight(w, cfg, fix=False, record=False, raise_on_fail=False, display_html=displayHTML)
if not report["ok"]:
    raise RuntimeError("Preflight found blocking issues — fix the FAIL items above and re-run this cell.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4 · Deploy the bundle
# MAGIC Creates the schema, warehouses, pipeline, jobs, Lakebase project, dashboards, alerts, the Genie Agent and the app. Before the Genie Agent, the deploy runs a short setup job (today's data and one pipeline run, about 10 minutes), because Genie needs its tables to exist. If the quickstart is already deployed in this catalog (by **Open in Databricks**, the bundle editor's **Deploy** or an earlier run), this step is skipped: set widget **8** to `yes` to deploy again, for example after pulling changes into the Git folder.

# COMMAND ----------

ctx = context.find(w)
if ctx["deployed"] and ctx["catalog"] == cfg.catalog and dbutils.widgets.get("redeploy") == "no":
    log.ok(f"Already deployed in {ctx['catalog']}.{ctx['schema']}: skipping the deploy (widget 8 deploys again).")
else:
    if ctx["deployed"] and ctx["catalog"] != cfg.catalog:
        log.warn(f"The quickstart is deployed in catalog {ctx['catalog']}; this deploy moves it to {cfg.catalog}.")
    try:
        deployer.deploy(w, REPO, variables, target=TARGET, force=dbutils.widgets.get("overwrite_dashboards") == "yes")
    except deployer.DashboardEditsError as e:
        log.warn(deployer.dashboard_edits_message(e.keys))   # the deployment from before is intact; keep going
    ctx = context.find(w)
if not ctx["deployed"]:
    raise RuntimeError("The deploy finished but the launch job wasn't found — see the output above.")
cfg = chapters.config_from_job(context.find_launch_job(w))   # the deployed settings, for the cells below
log.ok(f"deployed · launch job {ctx['launch_job_id']} · schema {ctx['catalog']}.{ctx['schema']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chapter 1 · Land the data
# MAGIC Checks the workspace again (and turns on the safe previews if you're an admin), creates the ops tables, column masks and tags, then writes 90 days of synthetic Lakeshore Outfitters data — customers, products, stores, orders, clickstream and support tickets — as JSON/CSV files into the `landing` volume, one folder per entity and day. Nothing reads them yet: Auto Loader picks them up in chapter 2.
# MAGIC
# MAGIC **Launch-job tasks:** `preflight`, `bootstrap`, `generate_history` · **Time:** ≈ 8–10 min · **Cost:** ≈ $0.50. Estimates at list price; your prices may differ.
# MAGIC Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.

# COMMAND ----------

ch = chapters.run(w, 1, rerun=RERUN, on_update=_progress("Chapter 1 · Land the data"))
displayHTML(chapters.summary_html(ch))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chapter 2 · Build the medallion
# MAGIC A full refresh of the Lakeflow Spark Declarative Pipeline `launchpad-medallion`: bronze (Auto Loader on the landing files) → silver (AUTO CDC, data-quality expectations, AI Functions on support tickets) → gold materialized views, over all 90 days.
# MAGIC
# MAGIC **Launch-job tasks:** `pipeline_full_refresh` · **Time:** ≈ 17 min · **Cost:** ≈ $29 (≈ $28 of it is AI Functions enriching the last 7 days of support tickets in one batch; the bundle variable `ai_backfill_days=0` skips that). Estimates at list price; your prices may differ.
# MAGIC Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.

# COMMAND ----------

ch = chapters.run(w, 2, rerun=RERUN, on_update=_progress("Chapter 2 · Build the medallion"))
displayHTML(chapters.summary_html(ch))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chapter 3 · Serve it: Lakebase and the app
# MAGIC Creates the app's tables (`app_orders`, `inventory`) in the Lakebase Autoscaling Postgres project, syncs `gold_customer_360` into Postgres as a synced table for low-latency lookups, grants the app's service principal what it needs (tables, warehouses, the Genie Agent) and, if you're an admin, allows the dashboard to be embedded in the app (recorded, and restored by TEARDOWN).
# MAGIC
# MAGIC **Launch-job tasks:** `provision`, `lakebase_setup`, `lakebase_sync` · **Time:** ≈ 4–5 min · **Cost:** < $1. Estimates at list price; your prices may differ.
# MAGIC Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.

# COMMAND ----------

ch = chapters.run(w, 3, rerun=RERUN, on_update=_progress("Chapter 3 · Serve it: Lakebase and the app"))
displayHTML(chapters.summary_html(ch))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chapter 4 · Analyze: dashboards, Genie Agent and alerts
# MAGIC Nothing to run: the deploy created the three AI/BI dashboards, the Genie Agent and the alerts, and they now read 90 days of data. This chapter checks them and shows you around.
# MAGIC
# MAGIC **Launch-job tasks:** none (nothing to run) · **Time:** ≈ 10–15 min of your time · **Cost:** ≈ $1–2 of Serverless SQL warehouse time while you browse ($8.40/h while it runs; it stops after 5 idle minutes). Estimates at list price; your prices may differ.
# MAGIC Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.

# COMMAND ----------

ch = chapters.run(w, 4, rerun=RERUN)
displayHTML(chapters.summary_html(ch))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chapter 5 · Optimize and verify
# MAGIC The first cost snapshot (spend attributed to the demo, against your spend limit), a quick Warehouse Fit benchmark of Lakehouse//RT against Serverless SQL on the demo's queries, and the launch verification (mission M0). From the next morning the daily job adds a day of data, refreshes everything and evaluates the alerts.
# MAGIC
# MAGIC **Launch-job tasks:** `cost_snapshot`, `fit_baseline`, `verify` · **Time:** ≈ 8 min · **Cost:** ≈ $2–3 (mostly the quick Warehouse Fit benchmark on both warehouses). Estimates at list price; your prices may differ.
# MAGIC Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.

# COMMAND ----------

ch = chapters.run(w, 5, rerun=RERUN, on_update=_progress("Chapter 5 · Optimize and verify"))
displayHTML(chapters.summary_html(ch))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Your Launch card

# COMMAND ----------

import time
from launchpad import verify
# The app sleeps after 30 idle minutes; wake it now so it's ready to use.
_app = state.load(w, cfg.catalog, cfg.schema).get("resources", {}).get("app", {}).get("name") or cfg.app_name
try:
    if (w.apps.get(_app).compute_status.state.value or "") != "ACTIVE":
        log.step(f"Waking the app {_app} (about 1–2 minutes)…")
        w.apps.start(_app).result()
    for _ in range(12):   # compute is up; the app process takes another ~30 s to serve requests
        _st = w.apps.get(_app).app_status
        if _st and _st.state and _st.state.value == "RUNNING":
            break
        time.sleep(10)
except Exception as e:
    log.warn(f"Couldn't start the app automatically ({e}); start it from Compute → Apps.")
card = verify.run_mission(w, cfg, "M0", save=False)
displayHTML(card["card_html"])
log.ok(f"Mission M0: {card['status']} — {card['detail']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Pace: lean or steady  *(optional; widget 9)*
# MAGIC How the platform runs between your sessions. **lean** (the default): the app sleeps when idle and the platform runs once
# MAGIC a day. **steady** keeps the platform running like production between your sessions: the app stays on, an hourly pulse
# MAGIC job takes a trickle of store orders during store hours (08:00–18:59 in widget 4's time zone), moves them through the
# MAGIC pipeline and checks a live-orders alert, and the Genie Agent emails you a morning briefing. Steady pace uses about $25 a
# MAGIC day at list price. Estimates at list price; your prices may differ. Switch back any time (here, `@launchpad-finops`,
# MAGIC or `launchpad pace lean`); at 90% of your spend limit the cost guard switches back to lean for you. Details:
# MAGIC docs/BUDGET.md, "Pace".

# COMMAND ----------

from launchpad import pace
_want = dbutils.widgets.get("pace")
if _want == "keep":
    _r = pace.status(w)
    log.info(f"pace {_r['summary']}  (set widget 9 to change it)")
else:
    _r = pace.set_pace(w, _want, timezone=dbutils.widgets.get("timezone"))
    log.ok(f"pace {_r['summary']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ What next?
# MAGIC 1. Open **Mission Control** (the app link above) — it tracks your missions and spend against your limit.
# MAGIC 2. Start **Week 1** in `docs/MISSIONS.md`; the Genie Code prompts for each mission are in `prompts/missions.md`.
# MAGIC 3. Go deeper in any area with the further-exploration prompts in `prompts/README.md`, or ask Genie Code
# MAGIC    `@launchpad-explore`.
# MAGIC 4. Watch spend on the **Quickstart · FinOps & Spend** dashboard. The cost guard emails you at 50%, 80% and 100% of
# MAGIC    your spend limit. To keep the platform running between sessions, see Pace above.
# MAGIC 5. Done? Run **TEARDOWN** to delete everything.
