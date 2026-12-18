# Genie Code prompts for the Databricks End-to-End Quickstart

The Quickstart is meant to be driven from **Genie Code**. Every prompt in this folder is written to be pasted into Genie
Code as is: it states the goal, and the `launchpad-*` skill it mentions carries the exact steps, SQL and guardrails,
so the result is predictable even though Genie Code's wording varies from run to run.

| Tier | Where | What it's for |
|---|---|---|
| **Start** | [start.md](start.md) | The guided setup: Genie Code builds the Quickstart with you, one chapter at a time (Ch1 Land the data → Ch5 Optimize and verify) |
| **Missions** | [missions.md](missions.md) | The 30-day journey, M0–M17, one prompt per mission and a checkpoint for each ([../docs/MISSIONS.md](../docs/MISSIONS.md)) |
| **Explore** | [explore/](#explore-index) | 98 further-exploration prompts in 14 areas, choose your own adventure: go deeper wherever you like |

Not sure what to do next? Ask Genie Code `@launchpad-explore what next?`, or `@launchpad-explore show me
everything about dashboards`. It offers three paths (an Explore, a Build and a Stretch prompt) that fit what you've
done so far and the budget you have left.

## How to use a prompt

1. **Add the skills once.** In Genie Code, open **Customizations → Skills → New → Add from workspace folder** and pick
   `e2e_quickstart/.agents/skills` in your Git folder. The Start page walks you through it.
2. **Open Genie Code in Agent mode** wherever you are: a notebook, the SQL editor, a dashboard or any page (the side
   panel runs code on serverless compute).
3. **Paste the prompt.** It starts with `@<skill>`, which loads that skill. If `@` opens a picker of tables, press
   **Esc**: the name in the text is enough. A few prompts name a second skill in the
   text. Genie Code loads it when it gets there.
4. **Step 0 runs first.** Every skill begins with a two-line Python cell that finds your deployment (catalog, schema,
   warehouse, job and app ids) so prompts never need you to type ids.
5. **Check the result.** Each skill ends with a verify step. Missions also have a checkpoint
   (`src/notebooks/ops/verify` with `mission=<id>`).

## Levels

| Level | What it means | Typical cost |
|---|---|---|
| **Explore** | Look and learn: read, query, explain. Creates nothing, or only demo rows. | ~$0–2 |
| **Build** | Make something small next to Launchpad: a table, a job, an alert, a dashboard. | ~$1–10 |
| **Stretch** | Bigger or newer: more steps, a preview feature, or a second app or agent. Genie Code confirms the cost first. | varies, always stated |

## Costs

Every cost is an **estimate at list price**, based on the unit prices in [../docs/BUDGET.md](../docs/BUDGET.md),
measured in a test workspace (AWS us-east-1, Dec 2026). Yours may differ with your contract, cloud and region. Most
of it is warehouse time: the Small Serverless SQL warehouse costs about $8.40 an hour while it runs and auto-stops
after 5 idle minutes, so one short question costs about $1. Costs cover the compute a prompt uses. Genie Code's own
usage is billed separately where it applies. Track the real numbers on **Launchpad · FinOps & Spend**, or ask
`@launchpad-finops`.

## Guardrails every prompt follows

- Anything a prompt creates stays in the Launchpad schema `<catalog>.e2e_quickstart_launchpad`, or is named
  `launchpad-…` / `Launchpad · …`, saved in `/Users/<you>/e2e_quickstart`, tagged `launchpad=<demo_id>` and
  registered in the Launchpad state file. **TEARDOWN removes all of it.** The **Undo** line of each prompt says how
  to remove it sooner. Two Stretch prompts change settings outside the workshop, which TEARDOWN can't remove: X-GOV-7
  (a catalog's Data Classification scope) and X-FIN-7 (an account budget). Their Undo lines say how to remove them.
- Explore prompts never change the bundle's own jobs, alerts, warehouses or dashboards (a redeploy would overwrite
  the change). They build next to them instead. The exceptions are deliberate: mission M6 adds a dashboard page,
  and mission M7 and X-ALERT-5 turn on an alert option. Each one explains what a redeploy does to it.
- Prompts never touch resources that aren't Launchpad's, and they ask before anything that costs more than about $5.
- Preview features are labeled with their status (Beta, Public Preview). Turn on all 12 previews in the README's
  [Previews to turn on](../README.md#previews-to-turn-on) list before you start; if one is still off, the prompt stops
  and says which.

## Format of an explore prompt

The files in `explore/` are read by people and by the `launchpad-explore` skill, so every prompt uses exactly this
shape:

````markdown
### X-<AREA>-<n> · <title>
- **Level:** Explore | Build | Stretch
- **Time:** <estimate, e.g. 15 min>
- **Cost:** ~$<estimate> (estimate[; what drives it])
- **Skills:** `launchpad-<skill>`[, `launchpad-<skill>`]
- **Creates:** <what it creates, or "nothing">
- **Undo:** <how to remove it, or "nothing to undo">

```text
@launchpad-<skill> <the prompt>
```
````

Area codes: ING, PIPE, JOBS, SQL, RT, DASH, GENIE, ALERT, LB, APP, AI, GOV, FIN, BYOD. IDs are unique and never
reused. The first skill in **Skills** is the one the prompt mentions.

## Explore index

| # | Area | Prompts | Unlocks after | Main skills |
|---|---|---|---|---|
| 01 | [Ingestion](explore/01_ingestion.md): landing files, Auto Loader, schema drift, Zerobus, Lakebase export | 7 | Ch1 | `launchpad-ingestion` |
| 02 | [Pipelines](explore/02_pipelines.md): the medallion, event log, new gold tables, expectations, SCD type 2, AI on new rows | 7 | Ch2 | `launchpad-pipeline` |
| 03 | [Jobs](explore/03_jobs.md): task graphs, subsets, triggers, for each, if/else, Genie Code tasks | 7 | Ch2 | `launchpad-jobs` |
| 04 | [SQL warehousing](explore/04_sql_warehousing.md): metric views, query profiles, query history, caching | 7 | Ch4 | `launchpad-sql` |
| 05 | [Lakehouse//RT (Beta)](explore/05_lakehouse_rt.md): Warehouse Fit, latency, limits, real-time tiles | 7 | Ch5 | `launchpad-warehouse-fit` |
| 06 | [Dashboards](explore/06_dashboards.md): AI/BI dashboards, Genie Code authoring, schedules, Genie One | 7 | Ch4 | `launchpad-dashboard` |
| 07 | [Genie Agent](explore/07_genie_agent.md): SQL behind answers, benchmarks, instructions, API, Inspect, subagents | 7 | Ch4 | `launchpad-genie-agent` |
| 08 | [Alerts](explore/08_alerts.md): SQL Alerts V2, scenarios, Genie Code analysis, alerts that drive jobs | 7 | Ch4 | `launchpad-alerts` |
| 09 | [Lakebase](explore/09_lakebase.md): branches, point-in-time, indexes, scaling, synced tables, CDF | 7 | Ch3 | `launchpad-lakebase` |
| 10 | [Apps](explore/10_apps.md): the Ops Console's wiring, logs, identity, endpoints, cost, a second app | 7 | Ch3 | `launchpad-app` |
| 11 | [AI](explore/11_ai.md): AI Functions, AI Playground, extraction, forecasting, MLflow tracing | 7 | after the setup | `launchpad-ai` |
| 12 | [Governance](explore/12_governance.md): lineage, masks, audit, row filters, tags, quality monitoring, classification | 7 | Ch5 | `launchpad-governance` |
| 13 | [FinOps](explore/13_finops.md): spend, projection, cost of one action, chargeback, guardrails, budgets, pace | 8 | Ch5 | `launchpad-finops` |
| 14 | [Your own data](explore/14_your_own_data.md): contract fit, mapping, activation, Warehouse Fit on your history | 6 | after the setup | `launchpad-byod` |

By level: 38 Explore, 37 Build, 23 Stretch. `@launchpad-explore` was run in Genie Code on 2026-12-16 and offered
three matching prompts with time and cost. The explore prompts themselves haven't been run end to end. The skills they use
carry the tested steps, and each prompt ends with its skill's verify step.

## Suggested 4-week path

One way to spend the planned **$1,000** at list price ([../docs/BUDGET.md](../docs/BUDGET.md)) over 30 days, mixing the
missions with explore prompts. It assumes about 6–12 hours of hands-on time a week. Most of the cost is warehouse
and app time while you work, not the prompts themselves. These are estimates, and your spend depends on how much
you explore. The cost guard and the 50/80/100% alerts keep the total in check.

| Week | Missions | Explore picks | SQL warehouse | Lakehouse//RT | Lakebase | App | AI and Genie Code | Optional double-clicks | Daily jobs | Extra runs | **Week total** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 · Start | M0 (the chapters in [start.md](start.md)) | — | — | — | — | — | — | — | — | — | **≈ $35** (the launch) |
| 1 · Ingest, transform, orchestrate | M1–M4 | X-ING-2, X-ING-3, X-PIPE-2, X-PIPE-3, X-PIPE-5, X-JOBS-1, X-JOBS-3 | ~6 h · $50 | — | $2 | ~10 h · $5 | $25 | — | $15 | $10 | **≈ $107** |
| 2 · Warehousing and BI | M5–M8 | X-SQL-1, X-SQL-4, X-RT-2, X-RT-5, X-DASH-3, X-DASH-4, X-GENIE-3, X-GENIE-4, X-ALERT-2 | ~12 h · $101 | ~8 h · $52 (incl. a Warehouse Fit run) | $3 | ~20 h · $10 | $40 | — | $15 | $10 | **≈ $231** |
| 3 · Lakebase, apps and AI | M9–M12 | X-LB-3, X-LB-4, X-LB-7, X-APP-1, X-APP-5, X-AI-3, X-AI-5, X-AI-6 | ~8 h · $67 | ~6 h · $35 | $25 | ~60 h · $29 | $60 | M16a model serving · $50 | $15 | $10 | **≈ $291** |
| 4 · Govern, optimize, own it | M13–M17 | X-GOV-1, X-GOV-4, X-GOV-6, X-FIN-1, X-FIN-4, X-FIN-5, X-BYOD-1, X-BYOD-5 | ~7 h · $59 | ~3 h · $23 (incl. a history run) | $10 | ~60 h · $29 | $35 | BYOD activation, Delta Sharing · $50 | $15 | $10 | **≈ $231** |
| **Total** (incl. the launch) | | | **$277** | **$110** | **$40** | **$73** | **$160** | **$100** | **$60** | **$40** | **≈ $895** |

That leaves about **$100 of the $140 reserve** in BUDGET.md for whatever you want to explore more. The plan's
buckets are: warehousing $280, Lakehouse//RT $110, Lakebase $40, apps $75, AI $160, double-clicks $100, heartbeat $60,
launch $35 and reserve $140. Ask `@launchpad-finops` at any time for spend to date and the projection.

**Only an hour or two a week?** Switch to **steady pace** after the launch (START_HERE widget 9, or X-FIN-8). The app
then stays on and takes store orders during store hours, an hourly pulse moves them through the pipeline and checks
a live-orders alert, and the Genie Agent emails a morning briefing: about $790 of the $1,000 runs by itself (measured), so
the missions alone (1–2 hours a week) land near the plan. See [../docs/BUDGET.md](../docs/BUDGET.md), "Pace".
