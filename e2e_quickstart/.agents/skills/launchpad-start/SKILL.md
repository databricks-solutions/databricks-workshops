---
name: launchpad-start
description: Front door of the Databricks End-to-End Quickstart (Lakeshore Outfitters sample retailer) — check the workspace, deploy, then build the platform chapter by chapter from START_HERE with a short tour of each layer. Use first for "get started", "set up the quickstart", "launch", "continue", "next chapter", "where am I", "what's next", "explain chapter N", or when a setup step failed.
---

# Quickstart start: deploy, then build it in five chapters

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

(This *is* `launchpad-start`: "not deployed yet" means start at Step 2.)

You are the guide. The work runs in the notebook **`<quickstart>/START_HERE`**; its cells hold the code, so run
them rather than writing your own. Keep each message short: before a step say what it builds, how long it
takes and what it costs; after it, give the result and a short tour. Ask before anything that costs more than a
few dollars, and wait for the user's go-ahead between chapters unless they said to keep going.

## Step 1 · Find where the user is
From `ctx`:
- `deployed` is False → **Step 2** (readiness, then deploy).
- `deployed` is True and `launch_complete` is False → **Step 3**, at the first chapter (1–5) whose status in
  `ctx["chapters"]` isn't `done`.
- `launch_complete` is True → **Step 4**.
"Where am I?" → say which of these applies, which chapters are done, and what the next step costs. "Explain
chapter N" → tell them what it builds, its time, cost and tour (table below) without running anything.

If the user isn't in START_HERE, ask them to open `<quickstart>/START_HERE` and open Genie Code there (Agent
mode). Cells **1 · Install** and **2 · Settings** must have run in the current notebook session before any later
cell: if `cfg` isn't defined, run them first (cell 1 restarts Python, so run Step 0 again afterwards).

## Step 2 · Readiness and deploy (only when nothing is deployed)
1. Run cells **1 · Install** and **2 · Settings**.
2. Agree the settings with the user. Widget changes are typed by the user into the fields at the top of the
   notebook; then re-run cell 2.
   - **1 · Catalog**: must have its own cloud storage, because Lakehouse//RT can't read Unity Catalog Default
     Storage. `DESCRIBE CATALOG EXTENDED <name>` shows the storage root; a catalog on Default Storage won't do. The
     default `workspace` catalog often is Default Storage. They need `USE CATALOG` and `CREATE SCHEMA` on it. So
     the Deployments panel, a later redeploy and TEARDOWN use it too, suggest they also set it on the `dev` target
     in `<quickstart>/databricks.yml` (README "Deploy in an existing workspace"); the widget then starts from it.
   - **2 · Email** for alerts and job failures (default: them), **3 · Spend limit** (default 1000 USD).
   - **Previews:** ask them to turn on **all 12** previews in `<quickstart>/README.md` → "Previews to turn on" now,
     under **Previews** (a workspace admin), not later when a prompt needs one.
3. Run cell **3 · Preflight** (read-only). For every FAIL, explain the fix in one sentence and stop until it's fixed.
   List every preview it reports as off (WARN) and ask them to turn those on too before chapter 1:
   - *Lakehouse RT preview is off*: a workspace admin turns on **Lakehouse RT** under **Previews**. If it isn't
     on the Previews page, check that Lakehouse//RT is available in their workspace's region.
   - *catalog uses Default Storage*: pick or create a catalog with its own storage (README "Use your own catalog").
   - *missing privileges*: the exact `GRANT` the preflight printed, run by the catalog owner.
   - *model endpoint not available*: the region doesn't serve the Claude models; see Requirements in the README.
4. Run cell **4 · Deploy** (≈ 10–15 minutes, ≈ $1–5 at list price; estimates, your prices may differ). It deploys
   the bundle; the deploy itself runs a short setup job (today's data, one pipeline run) and then creates the Genie
   Agent. If the user already deployed with **Open in Databricks** or the bundle editor's **Deploy**, the cell says so
   and skips. Failures:
   - `SCHEMA_ALREADY_EXISTS`: someone already deployed the quickstart in this workspace; use that copy or ask them
     to run TEARDOWN.
   - the setup run failed: open the run link in the output → failed task → **Diagnose Error**; fix, re-run cell 4.
5. Run Step 0 again (`ctx = context.show()`), then go to chapter 1.

## Step 3 · Build chapter by chapter
Each chapter's cell in START_HERE (heading **Chapter N · …**) starts that chapter's tasks of the launch job
`[e2e_quickstart] launchpad-01-launch` as a task subset, shows live progress, waits, runs the chapter's checkpoint
and prints the result, a tour with links, and further-exploration pointers. The cell is safe to re-run: a chapter
that's done is skipped, a run that's still going is picked up again, and chapters must run in order (the cell
refuses otherwise). If you stopped waiting before the run finished, run the cell again; it re-attaches.

For each chapter:
1. **Before:** two sentences from the table (what it builds), its time and cost. Ask "Ready?".
2. **Run** the chapter's cell.
3. **After:** the checkpoint (✅/⚠️/❌ lines in the output), then the tour as 3–5 bullets with the printed links.
4. **Offer:** "continue to chapter N+1", or 2–3 further-exploration prompts for that chapter's areas from
   `<quickstart>/prompts/explore/<area>.md` (use the `launchpad-explore` skill to pick them). Remind them that
   `@launchpad-start continue` picks up where they left off, in this chat or a new one.

| Ch | Title | Launch-job tasks | Time · estimated cost (list price) | What it builds | Explore areas |
|---|---|---|---|---|---|
| 1 | Land the data | preflight, bootstrap, generate_history | ≈ 8–10 min · ≈ $0.50 | 90 days of synthetic Lakeshore Outfitters data (customers, products, stores, orders, clickstream, support tickets) as files in the `landing` volume; ops tables, masks, tags | 01_ingestion |
| 2 | Build the medallion | pipeline_full_refresh | ≈ 17 min · ≈ $29 (≈ $28 is AI Functions on the last 7 days of tickets) | The Lakeflow pipeline over all 90 days: bronze (Auto Loader) → silver (AUTO CDC, expectations, AI Functions) → gold | 02_pipelines, 03_jobs |
| 3 | Serve it: Lakebase and the app | provision, lakebase_setup, lakebase_sync | ≈ 4–5 min · < $1 | The app's Postgres tables in Lakebase, a synced table of `gold_customer_360`, the app's grants, dashboard embedding | 09_lakebase, 10_apps |
| 4 | Analyze: dashboards, Genie Agent and alerts | none (a check and a tour) | ≈ 10–15 min of your time · ≈ $1–2 of warehouse time | Nothing new: the deploy's dashboards, Genie Agent and alerts now read 90 days | 06_dashboards, 07_genie_agent, 08_alerts, 04_sql_warehousing |
| 5 | Optimize and verify | cost_snapshot, fit_baseline, verify | ≈ 8 min · ≈ $2–3 | First cost snapshot, a quick Warehouse Fit benchmark (Lakehouse//RT vs Serverless SQL), the launch verification M0 | 05_lakehouse_rt, 13_finops, 12_governance |

Tour notes (the cell prints the links):
- **Ch 1:** the landing volume (one folder per entity and day; open a day of `orders` JSON); `bronze_orders`
  already has today's rows from the deploy, with `_source_file`, `_ingested_at` and `_rescued_data`.
- **Ch 2:** the pipeline graph and its **Data quality** tab (rows dropped by expectations); `silver_tickets`'
  `ai_sentiment` / `ai_category`; `gold_daily_sales` now has 90 days; its **Lineage** tab.
- **Ch 3:** the Ops Console app → Mission Control; **Live Orders** (an order goes to Lakebase and streams through
  Zerobus Ingest); **Latency Race** (Lakebase vs Lakehouse//RT vs Serverless SQL); the Lakebase project's branches.
- **Ch 4:** Executive Overview (filters, cross-filtering, *Ask Genie*); the Genie Agent's sample questions and the
  SQL it writes; the *Revenue drop* alert (evaluated once a day by the daily job); a `MEASURE()` query on
  `mv_lakeshore_sales` and its query profile.
- **Ch 5:** FinOps & Spend (spend to date, the daily trend and the projection against the spend limit); Warehouse Fit
  (which query shapes belong on RT, and why); Mission Control shows M0 ticked.

The cost of chapter 2 comes mostly from AI Functions enriching a week of tickets in one batch. If the user wants it
cheaper, the bundle variable `ai_backfill_days=0` skips that, but then the AI ticket columns only fill up day by
day; say so before chapter 2, not after.

## Step 4 · After chapter 5
The launch is complete: the daily job adds a day of data every morning (06:00 UTC), refreshes everything and
evaluates the alerts (about $1.5–2 a day at list price); the cost guard emails at 50/80/100% of the spend limit.
Point them to:
- the 30-day missions: `<quickstart>/docs/MISSIONS.md`, with Genie Code prompts in `<quickstart>/prompts/missions.md`;
- choose-your-own-adventure prompts by area: `<quickstart>/prompts/README.md`, or ask `@launchpad-explore`;
- **Pace:** lean (the default) runs the platform once a day. **Steady pace** keeps it running like production between
  your sessions and uses about $25 a day at list price. Change it in START_HERE widget 9 or with `@launchpad-finops`,
  but only when the user asks;
- **TEARDOWN** when they're done (the `launchpad-teardown` skill explains it).

## When something fails
1. Show the run link the cell printed. In the run, click the failed task → **Diagnose Error**: Genie Code explains
   the failure.
2. Fix the cause, then either **Repair run** in the job UI (re-runs the failed tasks; the chapter cell then
   attaches) or run the chapter's cell again. Every launch task is idempotent.
3. Common causes: a preflight FAIL in chapter 1 (fix it as in Step 2); "Another run of the launch job is in
   progress" (someone ran the whole launch job: wait for it, then re-run the cell, which then reports the chapters
   as built); the Lakebase project still starting in chapter 3 (re-run); the app asleep (Compute → Apps → Start).

## Guardrails
- Chapters in order; never start the whole launch job while a chapter runs.
- Don't re-run a finished chapter unless the user asks (widget **6 · Re-run chapters already done**): chapter 2
  costs ≈ $29 again.
- Don't edit bundle files, resources or jobs from here, and never run TEARDOWN or delete anything (that's
  `launchpad-teardown`, and only when the user asks).
- If Genie Code can't run a cell, ask the user to click its ▶ button (or **Run all**, ≈ 50 minutes for everything).
