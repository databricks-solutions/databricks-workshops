# 🚀 Databricks End-to-End Quickstart

[![Open in Databricks](https://www.databricks.com/open-in-databricks.png)](https://login.databricks.com/signin?destination_url=%2Fopen%3Fp%3DeyJhY3Rpb24iOiJpbXBvcnRkYWIiLCJwYXlsb2FkIjp7ImdpdFVybCI6Imh0dHBzOi8vZ2l0aHViLmNvbS9kYXRhYnJpY2tzLXNvbHV0aW9ucy9kYXRhYnJpY2tzLXdvcmtzaG9wcyIsInN1YmRpciI6ImUyZV9xdWlja3N0YXJ0In19&utm_source=growwithdatabricks&utm_medium=dab&utm_campaign=e2e_quickstart&utm_content=readme)

**A self-guided, 30-day tour of the Databricks Data Intelligence Platform, with Genie Code as your guide.** You open
Genie Code, paste one prompt, and it deploys a complete, working platform for a fictional retailer, *Lakeshore
Outfitters* (web, mobile app and 60 stores), building it with you in five chapters and showing you each layer as it
appears. Then you explore it mission by mission, building parts of it yourself with Genie Code, and go deeper wherever
you like with further-exploration prompts. When you're done, one notebook removes everything.

> **Heads-up on cost:** this is a real platform running in your own workspace, so it uses real Databricks usage. The
> full 30-day experience (the setup, a month of daily data, the app, and the missions and explorations you choose)
> typically comes to **around $1,000 at list price**. You decide how much you explore; the spend alerts and the cost
> guard help you stay under the limit you set (`budget_usd`, default $1,000), and TEARDOWN removes everything when
> you're done.

In the workspace, resources show as **Quickstart …**. The job and pipeline names, the Genie Code skills
(`@launchpad-…`), the schema and the Python package use the technical short name `launchpad`.

Click **Open in Databricks** above, or start from a [Git folder](#run-the-workshop). The button deploys right away
with the bundle's default settings; in an existing workspace, see
[Deploy in an existing workspace](#deploy-in-an-existing-workspace).

| Area | What you'll see working |
|---|---|
| **Ingestion** | Auto Loader on JSON/CSV landing files · Zerobus Ingest (push API) from an app · Lakebase OLTP → lakehouse |
| **Pipelines & jobs** | Lakeflow Spark Declarative Pipelines (bronze → silver → gold, AUTO CDC, data-quality expectations, AI Functions) · Lakeflow Jobs (daily heartbeat, repair, **Diagnose Error**, Genie Code task) |
| **Warehousing** | Serverless SQL · Unity Catalog metric views · **Lakehouse Real-Time (Lakehouse//RT)** for low-latency, high-concurrency queries, and a **Warehouse Fit report** comparing both on demo data or *your own query history* |
| **BI & AI/BI** | AI/BI dashboards (one embedded in an app) · Genie Agent · SQL alerts (optionally with a Genie Code investigation) |
| **Lakebase** | Lakebase Autoscaling: serverless Postgres with scale-to-zero, branching, and a synced table for low-latency lookups |
| **Apps** | *Ops Console*: mission control, embedded dashboard, Lakebase vs RT vs SQL latency race, live orders, AI assistant |
| **AI** | Foundation Model APIs via Unity Gateway · AI Functions · MLflow + Model Serving · coding agents (Genie Code CLI, Claude Code, Codex) on Databricks models |
| **Governance & FinOps** | Unity Catalog lineage, column masks, tags, data classification, data quality monitoring · Delta Sharing · spend dashboard, spend alerts, automatic cost guard |

## What the deploy creates

| Created by the bundle | Name |
|---|---|
| Schema, with volumes `landing`, `reports` and `state` | `e2e_quickstart_launchpad`, in the catalog `workspace` unless you choose another ([Use your own catalog](#use-your-own-catalog)) |
| Two SQL warehouses: Serverless SQL and Lakehouse//RT (Small, 5-minute auto-stop) | `[e2e_quickstart] Quickstart Serverless SQL`, `[e2e_quickstart] Quickstart Lakehouse RT` |
| The medallion pipeline (serverless) | `[e2e_quickstart] launchpad-medallion` |
| Six jobs: setup (run during the deploy), launch, daily heartbeat, Warehouse Fit, evening cost guard, and the hourly pulse (paused unless you choose [steady pace](#pace-lean-or-steady)) | `[e2e_quickstart] launchpad-00-setup` … `-05-pulse` |
| Three AI/BI dashboards and eight alerts (revenue drop, sentiment spike, data quality, spend 50/80/100%; live orders and the Genie morning briefing for steady pace) | `[e2e_quickstart] Quickstart · …` |
| The Ops Console app | `e2e-quickstart-ops` |
| The Lakebase project | `e2e-quickstart-db` |
| The Genie Agent, created after the setup job has built its tables (today's data and one pipeline run, about 10 minutes, because Genie needs its tables to exist) | `[e2e_quickstart] Quickstart · Lakeshore Analyst`, in `/Users/<you>/e2e_quickstart` |

| Added by the launch (the five chapters of START_HERE, or the whole launch job) | Where |
|---|---|
| 90 days of synthetic data before today, a full pipeline refresh, the Lakebase app tables (`app_orders`, `inventory`) and a synced table | the schema and the Lakebase project |
| A baseline Warehouse Fit report | the schema |
| Workspace settings it may change if you're an admin (dashboard embedding for the app; the alert Genie Code analysis preview). Each change is recorded and restored by TEARDOWN | workspace settings |

## Requirements

This workshop needs more than a Databricks Free Edition workspace (also listed in the repository's
[USER_GUIDE.md](../USER_GUIDE.md)):

- A **trial or company workspace** with serverless compute and Unity Catalog. Free Edition allows one SQL warehouse,
  and this workshop creates two, plus an app and a Lakebase project.
- **Lakehouse//RT (Public Preview)**, available in your workspace's region. A workspace admin turns on
  **Lakehouse RT** under **Previews**. The deploy needs it.
- A **catalog on your own cloud storage.** Lakehouse//RT can't read tables in Unity Catalog Default Storage, which is
  what the `workspace` catalog uses in Free Edition and many new workspaces.
- Databricks Apps, Lakebase, Zerobus Ingest and the pay-per-token models `databricks-claude-sonnet-5-5` and
  `databricks-claude-haiku-5-5` (check Serving in your region; preflight checks it); access to the system tables for billing, query history and audit
  (FinOps and the Warehouse Fit report read them).
- A **workspace admin** to turn on the previews below.

### Previews to turn on

Turn on **all** of these before you start, under **Previews** (the workspace's preview settings; a workspace admin
can change them). Most of the workshop works without the optional ones, but a mission or prompt that needs a preview
that's off stops halfway, so turn them all on once rather than one by one.

| Preview (its name on the Previews page) | Phase | Used by |
|---|---|---|
| Lakehouse RT | Public Preview | **Required.** The Lakehouse//RT warehouse. Lakehouse//RT must be available in your workspace's region |
| SQL Alerts V2 | GA | **Required.** The alerts |
| Genie Code | GA | The Genie Code front door, every skill and prompt |
| Lakeflow Connect Zerobus Ingest | GA | The app's live order events (mission M1) |
| Databricks One | GA | The business-user view (mission M16c) |
| Data Classification | GA | Mission M13 |
| Data quality monitoring with anomaly detection (workspace level) | GA | Mission M13 |
| Alertv2 Genie Analysis | Beta | Genie Code investigating a fired alert (mission M7) |
| Lakebase CDF | Public Preview | Explore prompt X-LB-6 |
| Genie Answer Inspection | Public Preview | Explore prompt X-GENIE-6 |
| Genie Agent Subagents | Beta | Explore prompt X-GENIE-7 |
| Predictive AI Functions | Beta | Explore prompt X-AI-7 |

`ai_analyze_sentiment`, used by the pipeline, is an AI Function. It has no switch on the Previews page.

START_HERE's preflight checks all of this, including each preview, and says exactly what to fix.

## Run the workshop

Genie Code is the front door: it runs the cells of the **START_HERE** notebook for you, one chapter at a time,
and explains what each one built. The repo's Genie Code skills (`.agents/skills/launchpad-*`) carry the exact steps,
so the result is the same every time.

1. **Get the files.** Click **Open in Databricks** at the top of this page, or **Workspace → Create → Git folder**
   with `https://github.com/databricks-solutions/databricks-workshops`. The button also deploys, with the settings
   in `databricks.yml`: in an existing workspace, see
   [Deploy in an existing workspace](#deploy-in-an-existing-workspace).
2. **Add the skills to Genie Code (once).** Genie Code → **Customizations** → **Skills** → **New** → **Add from
   workspace folder** → select `<your Git folder>/e2e_quickstart/.agents/skills`. The skills load straight from the
   folder: nothing is installed or copied, and a `git pull` updates them.
3. **Start.** Open **`e2e_quickstart/START_HERE`**, open Genie Code in it (Agent mode) and paste:

   ```
   @launchpad-start Get me started with the Databricks End-to-End Quickstart in this workspace.
   ```

   Genie Code checks your workspace, helps you pick a catalog, deploys (about 10–15 minutes, including a setup job
   that builds today's data and the Genie Agent), then offers the chapters one by one:

   | Chapter | What it builds | Time | Cost (estimate) |
   |---|---|---|---|
   | 1 · Land the data | 90 days of synthetic data as files in the `landing` volume | ≈ 8–10 min | ≈ $0.50 |
   | 2 · Build the medallion | The Lakeflow pipeline over 90 days, with AI Functions on support tickets | ≈ 17 min | ≈ $29 |
   | 3 · Serve it | Lakebase tables and a synced table for the Ops Console app | ≈ 4–5 min | < $1 |
   | 4 · Analyze | A tour of the dashboards, the Genie Agent and the alerts | your time | ≈ $1–2 |
   | 5 · Optimize and verify | A cost snapshot, a quick Lakehouse//RT benchmark and the launch check | ≈ 8 min | ≈ $2–3 |

   Estimates at list price; your prices may differ.

   Resume any time with `@launchpad-start continue`. All the start prompts are in [prompts/start.md](prompts/start.md).
4. **Explore.** Open **Mission Control** (the app) and follow [docs/MISSIONS.md](docs/MISSIONS.md); each mission has
   a Genie Code prompt in [prompts/missions.md](prompts/missions.md).

**Without Genie Code:** open START_HERE, check the widgets at the top (catalog, email, spend limit; the defaults usually
work) and click **Run all**. It runs the same cells in order and takes about **50 minutes**.

START_HERE, TEARDOWN and the terminal CLI use the bundle target whose `workspace.host` matches the workspace (add one to
`databricks.yml` to pin a workspace and its catalog); everywhere else they use the default `dev` target.

## Go further

[prompts/README.md](prompts/README.md) holds further-exploration prompts for every area (ingestion, pipelines, jobs,
warehousing, Lakehouse//RT, dashboards, the Genie Agent, alerts, Lakebase, apps, AI, governance, FinOps, your own
data), at three levels, each with what it creates and what it costs. Or ask Genie Code
`@launchpad-explore What should I try next?` and it suggests a few, based on what you've done so far.

## Deploy in an existing workspace

**Open in Databricks** clones this repository into a Git folder and deploys the bundle right away, with the settings
in `e2e_quickstart/databricks.yml`. Those defaults suit a new trial. In an existing workspace, change the ones below
before you deploy. If you already clicked the button and the deploy stopped at preflight (most often on the catalog)
or used the wrong catalog, change them now and deploy again.

1. **Open the bundle file.** In the Git folder (the button creates `databricks-solutions-databricks-workshops` in your
   home folder), open `e2e_quickstart/databricks.yml`.
2. **Set what you change on the `dev` target.** Add a `variables` block under `targets:` → `dev:`, with only the
   settings you change:

   ```yaml
   targets:
     dev:
       default: true
       variables:
         catalog: <your_catalog>
         notification_email: <you@company.com>
   ```

   Set them here rather than in a variable's `default`: the **Deployments** panel, START_HERE and TEARDOWN all read
   the `dev` target, and START_HERE's widgets start from these values.
3. **Deploy.** Click the **Deployments** icon, then **Deploy**, or run START_HERE. If the quickstart is already
   deployed in that catalog, START_HERE skips the deploy (widget **8** deploys again). If an earlier deploy used
   another catalog, the next deploy moves the quickstart to the new one.

Keep these edits as a local change in your Git folder; don't commit them. Opening the button again reuses the Git
folder without pulling, so it deploys with your settings.

| Variable | Change it when |
|---|---|
| `catalog` | Almost always. It must exist, you need `USE CATALOG` and `CREATE SCHEMA` on it, and for Lakehouse//RT it must be on your own cloud storage, not Default Storage. See [Use your own catalog](#use-your-own-catalog). |
| `notification_email` | Alerts, job failures and cost-guard emails should go to someone other than the person who deploys. |
| `budget_usd` | You want a spend limit other than $1,000. |
| `timezone` | The daily heartbeat (06:00) and the evening cost guard (22:00) should follow your time zone rather than UTC. |
| `schedule_pause_status` | You're only trying it out: `PAUSED` stops the daily heartbeat and the evening cost guard from running on their schedules. The 30-day journey needs them on. |
| `chat_model`, `fast_model` | Your region doesn't serve Claude Sonnet 5.5 and Haiku 5.5: use pay-per-token endpoints listed under **Serving**. |

The workspace also needs what [Requirements](#requirements) lists, including the previews a workspace admin turns
on. Preflight checks all of it. A workspace holds one copy of the quickstart: if someone has already deployed it
there, the deploy fails with `SCHEMA_ALREADY_EXISTS` (see [Names and safety](#names-and-safety)).

## Use your own catalog

The deploy needs an existing Unity Catalog catalog in which you have `USE CATALOG` and `CREATE SCHEMA`. It uses
`workspace` unless you change it. For the Lakehouse//RT parts, the catalog must have its own cloud storage (not Default
Storage).

1. **Choose a catalog.** To find your workspace's default catalog, run `SELECT current_catalog()` in the SQL editor.
   To make a new one, open **Catalog**, click **+**, then **Create a catalog**. Creating a catalog needs the
   `CREATE CATALOG` privilege, and some workspaces also ask for a storage location.
2. **Point the workshop at it.** Set `catalog` on the `dev` target of `e2e_quickstart/databricks.yml`, as in
   [Deploy in an existing workspace](#deploy-in-an-existing-workspace):

   ```yaml
   targets:
     dev:
       default: true
       variables:
         catalog: <your_catalog>
   ```

   START_HERE's widget **1 · Catalog** and TEARDOWN's then start from it. To try a catalog for one START_HERE run
   only, type it in widget **1** and re-run from step 2.

3. **Deploy again.** Re-run START_HERE, or click the **Deployments** icon, then **Deploy**.

From a terminal, pass the catalog instead of editing the file: `databricks bundle deploy --var catalog=<your_catalog>`.
Keep the edit as a local change in your Git folder rather than committing it.

## Deploy from a terminal

```bash
cd e2e_quickstart
databricks bundle deploy --var catalog=<your_catalog>          # the default `dev` target; runs the setup job (~10 min)
databricks bundle run launch                                    # the whole launch job (START_HERE's five chapters in one run)
```

Or `./scripts/launchpad deploy -p <profile> --catalog <catalog> --email <you@company.com>`, which also runs
preflight and the launch (needs the Databricks CLI ≥ 1.30 and [uv](https://docs.astral.sh/uv/)).
`./scripts/launchpad chapter -p <profile> 2` runs one chapter of the guided build, and
`./scripts/launchpad context -p <profile>` prints what the Genie Code skills see (ids, progress, next step).

| Variable | Default | What it does |
|---|---|---|
| `catalog` | `workspace` | Catalog for the schema `e2e_quickstart_launchpad` |
| `notification_email` | the deploying user | Alerts, job failures and cost-guard emails |
| `budget_usd` | `1000` | Spend limit (USD, list price) for the FinOps dashboard, the 50/80/100% alerts and the cost guard |
| `schedule_pause_status` | `UNPAUSED` | `PAUSED` stops the daily heartbeat and the evening cost guard from running on their schedules |
| `ai_backfill_days` | `7` | Days of past support tickets the launch enriches with AI Functions (about $25–30 once); `0` skips it |
| `chat_model`, `fast_model` | Claude Sonnet 5.5, Claude Haiku 5.5 | The app assistant's models |

## What it costs

**Heads-up:** the full 30-day experience typically comes to **around $1,000 at list price**. How much you explore is up
to you. Estimates at list price; your prices may differ. Details: [docs/BUDGET.md](docs/BUDGET.md).

- **Launch (once):** about $35. Most of it is AI Functions on the last week of support tickets; `ai_backfill_days=0`
  skips that part.
- **Automated heartbeat** (daily data, pipeline, sync, alerts, cost guard): about $1.50–2 a day.
- **Setup job at deploy** (today's data and one pipeline run, so the Genie Agent has its tables): about $1–5, once.
- **Your exploration** (warehouses, Genie, Genie Code and the app) is the rest.

### Pace: lean or steady

The **pace** decides what keeps running between your sessions. Pick it after the launch (START_HERE widget 9,
`@launchpad-finops`, or `launchpad pace steady` from a terminal) and change it any time; nothing is redeployed.

| Pace | What runs between your sessions |
|---|---|
| **lean** (default) | the daily heartbeat and the evening guard; the app sleeps when idle |
| **steady** | keeps the platform running like production between your sessions: the app stays on and takes about 30 store orders an hour during store hours, an hourly pulse job runs in store hours and checks a live-orders alert, and the Genie Agent emails a morning briefing |

**Steady pace uses about $25 a day at list price.** Estimates at list price; your prices may differ.

Store hours default to 08:00–18:59 in the time zone you pick. At 90% of your spend limit the cost guard switches back
to lean. Details: [docs/BUDGET.md](docs/BUDGET.md#pace-lean-or-steady).

**What bills while it exists:**
- the app, while it runs (about $0.48/h); with lean pace it sleeps after 30 idle minutes, with steady pace it stays on;
- the Lakebase project's compute, which scales to zero after 5 idle minutes (storage bills while the project exists);
- the two warehouses, while they run; they auto-stop after 5 idle minutes;
- the daily and evening jobs, which run on schedule until you run TEARDOWN or set `schedule_pause_status: PAUSED`;
- with steady pace, the hourly pulse job during store hours.

**Guardrails:** spend is tracked on **Quickstart · FinOps & Spend**, with email alerts at 50/80/100% of your spend limit. At 90%
the **cost guard** enters safe mode (pauses schedules, switches steady pace back to lean, stops the app and
warehouses, deletes optional endpoints).
Optional endpoints from the double-click missions are deleted after 24 hours.

## Exceptions to the repository rules

This workshop runs for 30 days and compares two warehouse types, so it departs from a few rules in
[CONTRIBUTING.md](../CONTRIBUTING.md). `scripts/check_workshops.py` reports the first two as errors.

| Rule | What this workshop does instead, and why |
|---|---|
| Schedules start paused | The daily heartbeat (06:00 UTC) and the evening cost guard (22:00 UTC) run after deploy: the 30-day journey needs fresh data every day, and the cost guard enforces the budget. Set `schedule_pause_status: PAUSED` to turn them off. Alert schedules stay paused; the daily job evaluates the alerts. Until the launch is complete (chapter 5), a gate skips the daily job's data tasks, so only the cost guard runs. The hourly pulse job deploys paused; it runs only if you choose steady pace, which unpauses it. |
| Use the Serverless Starter Warehouse, or create one at 2X-Small with 1-minute auto-stop | Two Small warehouses (Serverless SQL and Lakehouse//RT) with 5-minute auto-stop: the Warehouse Fit report compares the two at the same size, and FinOps tracks spend per warehouse. |
| Free Edition is the base case | Needs a trial or company workspace and Lakehouse//RT (see [Requirements](#requirements)). |
| Only models in `ALLOWED_MODELS` | The app's assistant uses Claude Sonnet 5.5 (chat with tool calls) and Claude Haiku 5.5; this workshop adds both to `ALLOWED_MODELS`. |
| Workspace objects only as bundle resources | The launch creates a few objects through the API (listed under [Tear down](#tear-down)). Each is recorded in the workshop's state file, and TEARDOWN removes them. The Genie Agent is a bundle resource: as in `dbsql_workshop`, the deploy first runs a setup job that builds its tables. The further-exploration prompts in `prompts/` may create a few more objects; their skills name, tag and record each one so TEARDOWN removes it. |

## Tear down

Open **`e2e_quickstart/TEARDOWN`**, run all (the first pass is a dry run that lists everything it will delete), type
`DELETE QUICKSTART` in the confirm widget and re-run the last cells. It deletes every resource the workshop created,
and only those, restores the workspace settings it changed, runs the bundle's Destroy, and verifies that nothing is
left. See [docs/TEARDOWN.md](docs/TEARDOWN.md).

Use TEARDOWN rather than only the bundle's **Destroy**. Destroy removes the bundle's resources (the schema with every
table and volume, the warehouses, pipeline, jobs, dashboards, alerts, Genie Agent, app and Lakebase project), but not
these, which the launch and the missions create through the API:

- the folder `/Users/<you>/e2e_quickstart` (empty once Destroy has removed the dashboards, alerts and Genie Agent);
- Genie Code skills that an older version of this workshop installed in `/Users/<you>/.assistant/skills/launchpad-*`
  (this version installs nothing);
- Lakebase branches made in the missions (they go with the Lakebase project) and the synced table;
- with steady pace, nothing extra: the briefing's Genie conversations go with the Genie Agent, and the pulse job and its
  alerts are bundle resources;
- what the optional M16 missions create (serving endpoint, registered model and MLflow experiment, Delta share and
  recipient);
- workspace settings the launch changed (TEARDOWN restores them).

The previews you turned on stay on; turn them off under **Previews** if nothing else uses them.

If you ran only Destroy, delete those by hand. Neither removes the skills folder you added in Genie Code: remove it
under **Customizations** → **Skills** → **Folders** (that's your own setting, and it deletes no files). Delete the Git
folder by hand when you no longer need it. Query history and billing records stay in the system tables.

## Names and safety

The names are fixed, so a workspace holds **one copy** of this workshop: the schema `e2e_quickstart_launchpad`, the
app `e2e-quickstart-ops`, the Lakebase project `e2e-quickstart-db`, and everything else `[e2e_quickstart] …`. Every
resource is also tagged `workshop: e2e_quickstart`. If the schema already exists, the deploy fails before it creates
anything else. TEARDOWN only deletes resources that carry these names and the workshop's tags, or that its state file
lists.

## Use your own data

Synthetic data is the default. To run the same pipeline, dashboards, Genie Agent and app on your real tables, use
the Genie Code prompt in [docs/BYOD.md](docs/BYOD.md). The Warehouse Fit report can also analyze your
real query history to tell you whether any workload belongs on Lakehouse//RT ([docs/WAREHOUSE_FIT.md](docs/WAREHOUSE_FIT.md)).

## Layout

```
START_HERE.py · TEARDOWN.py            the two notebooks you run (Databricks source format); Genie Code runs START_HERE's cells
databricks.yml · resources/            Declarative Automation Bundle (all infrastructure as code)
src/launchpad/                         shared Python library (config, state, preflight, finops, fit, byod, teardown…)
src/notebooks/                         job notebooks (data generation, Lakebase, provisioning, fit, ops)
src/pipeline/                          Lakeflow pipeline SQL (bronze/silver/gold)
src/dashboards/ · src/genie/           AI/BI dashboards and the Genie Agent definition
apps/ops-console/                      the Databricks App (FastAPI + React; the built UI is committed)
.agents/skills/ · AGENTS.md            Genie Code skills (add this folder in Genie Code) + instructions for coding agents
prompts/                               Genie Code prompts: start (the chapters), missions, further exploration
missions/                              optional double-click notebooks (Model Serving, Delta Sharing)
docs/                                  missions, budget, BYOD, warehouse fit, teardown, contracts
scripts/                               notebook and Genie Agent generators, terminal CLI, spend and cleanup checks
tests/                                 unit tests (no workspace) and an end-to-end integration test
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| START_HERE can't download the Databricks CLI | Your workspace blocks outbound internet from serverless. Set `catalog` on the `dev` target of `databricks.yml` ([Deploy in an existing workspace](#deploy-in-an-existing-workspace)), click the **Deployments** icon and **Deploy**, then run START_HERE again: step 4 sees the deployment and skips to the chapters. |
| Preflight: *catalog uses Default Storage* | Pick (or create) a catalog with its own storage root: see [Use your own catalog](#use-your-own-catalog). |
| Preflight: *Lakehouse RT preview is off* | A workspace admin turns on **Lakehouse RT** under **Previews**. If it isn't on the Previews page, check that Lakehouse//RT is available in your workspace's region. |
| `SCHEMA_ALREADY_EXISTS` at deploy | The workshop is already deployed in this workspace, maybe by someone else. Use that copy, or ask whoever deployed it to run TEARDOWN. Nothing was created. |
| The app says it's stopped | With lean pace it sleeps after 30 idle minutes to save money: Compute → Apps → `e2e-quickstart-ops` → **Start**. With steady pace the next hourly pulse starts it again. |
| The deploy fails at the setup job (`job_runs.setup_run`) | The deploy-time setup job failed, most often its preflight (the run says what to fix). Open the run link in the deploy output, fix it, and deploy again: the setup runs again on the next deploy. After **Open in Databricks** it's usually the default catalog `workspace`: see [Deploy in an existing workspace](#deploy-in-an-existing-workspace). |
| Something failed in a chapter (or the launch job) | Open the job run link the cell printed → the failed task → **Diagnose Error**. Fix it, then click **Repair run**, or run the chapter's cell again. Every task is idempotent. Or ask `@launchpad-start Chapter 2 failed. Find out why, fix it and resume.` |
| *Another run of the launch job is in progress* | Someone ran the whole launch job (or a chapter in another tab). Wait for it to finish, then run the cell again. |
| Genie Code doesn't list the `launchpad-*` skills | Add the folder: Customizations → Skills → New → Add from workspace folder → `<your Git folder>/e2e_quickstart/.agents/skills` (the parent folder of the skill folders, not one skill's folder). |
| The daily job's data tasks show *Excluded* | Expected until the launch is complete: its gate skips them until chapter 5 (or the whole launch job) has passed mission M0. The cost guard and spend alerts still run. |
| Re-deploying from START_HERE (widget 8) warns: *dashboard has been modified remotely* | You edited a Quickstart dashboard in the UI (e.g. mission M6). Nothing was changed and the notebook continues with your existing deployment; the warning explains how to save the edits into the repo, or discard them with widget 7. |
| You improved the Genie Agent (mission M7) and want to keep it | A redeploy keeps Genie Agent edits until its definition in the repo changes; that deploy replaces them. To keep an edit for good, add it to `src/genie/lakeshore_analyst.json` in your Git folder and run `scripts/build_genie_resource.py`. |

## How to get help

Databricks support does not cover this content. For questions or bugs, open a GitHub issue. The team will help on a
best effort basis.

The third-party libraries this workshop includes or uses, and their licenses, are listed under **License** in the
[repository README](../README.md#license).
