# Databricks End-to-End Quickstart missions — your 30-day journey

Each mission takes 15–60 minutes. ★ = you build something with **Genie Code** using a validated prompt from
[prompts/missions.md](../prompts/missions.md) and the `launchpad-*` skills. Every mission has a **checkpoint**. The daily job
re-checks them every morning and ticks off the ones that pass in **Mission Control** (the app); to check one right
away, run the notebook `src/notebooks/ops/verify` with `mission=<id>`. Once ticked, a mission stays done.
Costs are list-price estimates for doing the mission once (list prices measured in a test workspace on AWS us-east-1,
Dec 2026; yours may differ). Heads-up: the whole journey typically uses around $1,000 of usage at list price, with room to explore (see
[BUDGET.md](BUDGET.md)); that's the cost of an immersive month, not a target. Bundle resources are named `[e2e_quickstart] <name>`, for example
`[e2e_quickstart] launchpad-02-daily`; this page uses the short names.

> **Before you start:** turn on all 12 previews in the README's [Previews to turn on](../README.md#previews-to-turn-on)
> list (a workspace admin, under **Previews**). Then add the skills once: Genie Code → **Customizations** → **Skills** →
> **New** → **Add from workspace folder** → `<your Git folder>/e2e_quickstart/.agents/skills` (they load straight
> from the folder; nothing is installed). Use **Agent mode**. Start each prompt with the skill mention shown, e.g.
> `@launchpad-pipeline`; every skill first runs its Step 0, which finds this deployment and prints its ids.

## Week 0 — Launch
| | Mission | What you do | Checkpoint | ~Cost |
|---|---|---|---|---|
| M0 | **Launch & tour** | In START_HERE, ask Genie Code `@launchpad-start Get me started …` ([prompts/start.md](../prompts/start.md)) and build the five chapters, or click Run all. Open every link on the Launch card. Read `DEMO.md` §4 for the architecture. | everything deployed and healthy | $35–40 |

## Week 1 — Ingest, transform, orchestrate
**M1 · Ingestion (Auto Loader, Lakebase, Zerobus).**
1. Catalog Explorer → `<catalog>.e2e_quickstart_launchpad` → Volumes → `landing`: browse a day of raw JSON/CSV.
2. Open `bronze_orders`: note `_source_file`, `_ingested_at`, `_rescued_data` (schema drift lands here, not in errors).
3. In the app → **Live Orders**, place a few orders (they go to **Lakebase Autoscaling** Postgres) and click *Simulate traffic*.
   Each order also streams an event through **Zerobus Ingest** into `bronze_app_events` (seconds, no Kafka).
4. Tomorrow's daily run exports Lakebase orders to `lb_app_orders` → pipeline → gold.
*Checkpoint:* app orders/events present. *~$1.*

**M2 · Medallion pipeline & data quality.** Open `launchpad-medallion` in the Lakeflow Pipelines editor: graph,
lineage, **Data quality** tab (rows dropped by `EXPECT … ON VIOLATION DROP ROW`), event log. Note
`silver_tickets` uses **AI Functions** (`ai_analyze_sentiment`, which is in Public Preview, and `ai_classify`) on each new ticket exactly once.
Run `launchpad-02-daily` with **Run now**. *Checkpoint:* a pipeline update completed in the last 24 h. *~$1.*

**★ M3 · Extend the pipeline with Genie Code.** Prompt **P3** adds a cohort-retention gold table and runs just
that table. *Checkpoint:* `gold_customer_cohorts` exists with rows. *~$1 + Genie Code.*

**M4 · Orchestrate & recover.** Run `launchpad-02-daily` → *Run now with different parameters* →
`scenario = outage`. The job fails at `generate_increment`. Open the failed run and click **Diagnose Error**
(Genie Code diagnoses the failure); then **Repair run** with `scenario = normal`. Look at task dependencies, retries,
email notifications. *Checkpoint:* a failed daily run that was repaired. *~$1.*

## Week 2 — Warehousing & BI
**M5 · Serverless SQL + metric views.** SQL editor on **Launchpad Serverless SQL**:
`SELECT `Order Month`, `Channel`, MEASURE(`Revenue`), MEASURE(`AOV`) FROM mv_lakeshore_sales GROUP BY ALL`.
Open the query profile; look at the warehouse monitoring page (auto-stop after 5 idle minutes).
*Checkpoint:* you ran a MEASURE() query on the metric view. *~$2–5.*

**★ M6 · AI/BI dashboards.** Explore **Launchpad · Executive Overview** (filters, cross-filtering, *Ask Genie*).
Then prompt **P6** in the dashboard editor to add a widget. *Checkpoint:* the dashboard was extended (or a new
`Launchpad ·` dashboard exists). *~$3.* (Your edits stay. If you re-run START_HERE later, its deploy step leaves your
deployment as it is and explains how to keep or discard the edits — see the `launchpad-dashboard` skill.)

**★ M7 · Genie Agent + alerts that investigate themselves.**
1. Open **Launchpad · Lakeshore Analyst** and ask its sample questions.
2. Open the alert **Launchpad · Revenue drop** → *Advanced* → enable **Run Genie Code analysis on alert fire**
   (Beta). It needs the **Alertv2 Genie Analysis** preview under **Previews**; START_HERE turned it on if you're an admin.
3. Run `launchpad-02-daily` with `scenario = revenue_dip`. Today's data already exists, so the generator writes the
   dip into the next day (revenue ≈ 45% of the 7-day average); the daily job then evaluates the alerts on that
   newest day: the `alert_revenue_drop` task shows **TRIGGERED** and emails you. With the Genie analysis preview on,
   open the alert to have Genie Code explain *why* revenue dropped. (`dq_spike` and `sentiment_spike` work the
   same way.)
4. Prompt **P7**: Genie Code improves the Genie Agent for a question it got wrong.
*Checkpoint:* the revenue alert triggered and the Genie Agent has conversations. *~$5.*

**★ M8 · Lakehouse Real-Time (Lakehouse//RT, Beta) vs Serverless SQL (Warehouse Fit).** Read the baseline report from launch (app →
*Warehouse Fit*, or the **Launchpad · Warehouse Fit** dashboard). Prompt **P8a** runs the full synthetic
benchmark; prompt **P8b** analyzes **your own query history** (read-only replay, capped at $10) and tells you
whether any workload should move to RT — or that your warehouse choice is already optimal.
See [WAREHOUSE_FIT.md](WAREHOUSE_FIT.md). *Checkpoint:* one full synthetic + one history run. *~$5–15.*

## Week 3 — Lakebase, Apps & AI
**★ M9 · Lakebase.** Open the Lakebase Autoscaling project `e2e-quickstart-db`: branches, compute (0.5–2 CU, scale-to-zero), monitoring.
Query `app_orders` in the Lakebase SQL editor. Prompt **P9** creates a `dev` branch, tests a schema change
there and shows production is untouched. *Checkpoint:* a dev branch was created. *~$1–2.*

**M10 · The Ops Console app.** In the app: **Latency Race** (same customer lookup on Lakebase vs Lakehouse//RT vs
Serverless SQL — run 25 lookups), **Live Orders**, **Ask AI** (FMAPI + tools on RT), **Ask Genie**, embedded
dashboard. Check the app's logs and resources. The app sleeps after 30 idle minutes (start it from
Compute → Apps). *Checkpoint:* app used this week. *~$1–5.*

**★ M11 · Genie Code as a job task.** Open job `launchpad-02-daily` → **Tasks → Add task → Genie Code**, name
`ops_brief`, depends on `cost_guard`, prompt **P11**. Save → **Run now**. Open the task output to see the
Genie Code conversation. *Checkpoint:* `ops_daily_brief` has a row from the job task. *~$1 + Genie Code.*
(Note: Genie Code tasks are UI-only; a future `bundle deploy` removes it — re-add it if you redeploy. If the task's
output says it can't find the skill, start the prompt with "Read the skill at `<your Git folder>/e2e_quickstart/
.agents/skills/launchpad-ops-brief/SKILL.md` and follow it.")

**M12 · AI everywhere.** (a) `gold_ticket_insights.label_category_match_rate` = how often AI Functions agree with
the ground-truth labels. (b) **AI Playground**: compare `databricks-claude-sonnet-5-5` vs `databricks-claude-haiku-5-5`
on a ticket. (c) **Coding agents on Databricks models**: on your laptop run `databricks aitools install` (official
Databricks skills for Claude Code/Cursor/Codex), then `ug claude` or **Genie Code CLI** in this repo — the
same `AGENTS.md` + `.agents/skills` work there, billed through Unity Gateway. *Checkpoint:* AI usage visible
in system tables. *~$5.*

## Week 4 — Govern, optimize, own it
**M13 · Governance.** Lineage from the landing volume to the dashboard; masked emails in `silver_customers`
(create account group `launchpad_pii_readers`, add yourself → unmasked); tags; **Data Classification** scan of the
schema; **Data Quality Monitoring** (anomaly detection) on the schema; who-did-what in `system.access.audit`.
*Checkpoint:* classification or quality monitoring enabled on the schema. *~$2–5.*

**★ M14 · FinOps.** **Launchpad · FinOps & Spend**: spend vs the typical curve, by module/product, projection to day 30,
guard events. Prompt **P14** asks Genie Code for a cost forecast and the top cost driver. Account admins: create an
account budget filtered on tag `launchpad`, and a Unity Gateway budget for Genie with *Block usage* (approximate: it enforces on estimated cost, so small overages are possible).
*Checkpoint:* ≥ 7 days of cost data. *~$0.*

**★ M15 · Bring your own data (optional).** Prompt **P15** maps your tables to the Launchpad contract, validates
the mapping and switches the demo to your data. See [BYOD.md](BYOD.md). *Checkpoint:* BYOD active. *~$5–20.*

**M16 · Double-clicks (optional, time-boxed — auto-deleted after 24 h).** Notebooks in `missions/`:
(a) `M16a_model_serving` — churn model with MLflow, UC registry, scale-to-zero serving endpoint (~$5);
(b) `M16b_delta_sharing` — share gold tables with an open-sharing recipient (~$0; needs CREATE SHARE and
CREATE RECIPIENT on the metastore — the notebook tells you the exact GRANT if you don't have them);
(c) Genie One — the business-user view of the dashboard and the Genie Agent (~$0). *Checkpoint:* (a) or (b) done.

**M17 · Teardown.** Run **TEARDOWN**. *Checkpoint:* 0 resources remaining.
