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
done so far.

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
| **Explore** | Look and learn: read, query, explain. Creates nothing, or only sample rows. | ~$0–2 |
| **Build** | Make something small next to the Quickstart: a table, a job, an alert, a dashboard. | ~$1–10 |
| **Stretch** | Bigger or newer: more steps, a preview feature, or a second app or agent. Genie Code confirms the cost first. | varies, always stated |

## Costs

Estimates at list price; your prices may differ. The unit prices are in [../docs/BUDGET.md](../docs/BUDGET.md).
List prices for AWS us-east-1, Enterprise tier. Most of the cost is warehouse time: the Small Serverless SQL
warehouse costs about $8.40 an hour while it runs and auto-stops after 5 idle minutes. Costs cover the compute a
prompt uses. Genie Code's own usage is billed separately where it applies. Track the real numbers on
**Quickstart · FinOps & Spend**, or ask `@launchpad-finops`.

## Guardrails every prompt follows

- Anything a prompt creates stays in the Quickstart schema `<catalog>.e2e_quickstart_launchpad`, or is named
  `launchpad-…` / `Quickstart · …`, saved in `/Users/<you>/e2e_quickstart`, tagged `launchpad=<demo_id>` and
  registered in the Quickstart's state file. **TEARDOWN removes all of it.** The **Undo** line of each prompt says how
  to remove it sooner. Two Stretch prompts change settings outside the workshop, which TEARDOWN can't remove: X-GOV-7
  (a catalog's Data Classification scope) and X-FIN-7 (an account budget). Their Undo lines say how to remove them.
- Explore prompts never change the bundle's own jobs, alerts, warehouses or dashboards (a redeploy would overwrite
  the change). They build next to them instead. The exceptions are deliberate: mission M6 adds a dashboard page,
  and mission M7 and X-ALERT-5 turn on an alert option. Each one explains what a redeploy does to it.
- Prompts never touch resources that aren't the Quickstart's, and they ask before anything over about $5.
- Preview features need to be turned on first. Turn on all 12 previews in the README's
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
| 05 | [Lakehouse//RT](explore/05_lakehouse_rt.md): Warehouse Fit, latency, limits, real-time tiles | 7 | Ch5 | `launchpad-warehouse-fit` |
| 06 | [Dashboards](explore/06_dashboards.md): AI/BI dashboards, Genie Code authoring, schedules, Databricks One | 7 | Ch4 | `launchpad-dashboard` |
| 07 | [Genie Agent](explore/07_genie_agent.md): SQL behind answers, benchmarks, instructions, API, Inspect, subagents | 7 | Ch4 | `launchpad-genie-agent` |
| 08 | [Alerts](explore/08_alerts.md): SQL Alerts V2, scenarios, Genie Code analysis, alerts that drive jobs | 7 | Ch4 | `launchpad-alerts` |
| 09 | [Lakebase](explore/09_lakebase.md): branches, point-in-time, indexes, scaling, synced tables, CDF | 7 | Ch3 | `launchpad-lakebase` |
| 10 | [Apps](explore/10_apps.md): the Ops Console's wiring, logs, identity, endpoints, cost, a second app | 7 | Ch3 | `launchpad-app` |
| 11 | [AI](explore/11_ai.md): AI Functions, AI Playground, extraction, forecasting, MLflow tracing | 7 | after the setup | `launchpad-ai` |
| 12 | [Governance](explore/12_governance.md): lineage, masks, audit, row filters, tags, quality monitoring, classification | 7 | Ch5 | `launchpad-governance` |
| 13 | [FinOps](explore/13_finops.md): spend, projection, cost of one action, chargeback, guardrails, budgets, pace | 8 | Ch5 | `launchpad-finops` |
| 14 | [Your own data](explore/14_your_own_data.md): contract fit, mapping, activation, Warehouse Fit on your history | 6 | after the setup | `launchpad-byod` |

By level: 39 Explore, 36 Build, 23 Stretch.

**Steady pace** keeps the platform running like production between your sessions. The app stays on and takes store
orders during store hours, an hourly pulse moves them through the pipeline and checks a live-orders alert, and the Genie
Agent emails a morning briefing. Lean is the default. Steady pace uses about $25 a day at list price. Switch in
START_HERE widget 9, or see [../docs/BUDGET.md](../docs/BUDGET.md), "Pace".
