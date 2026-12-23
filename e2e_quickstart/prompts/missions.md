# Mission prompts (Genie Code)

Copy a prompt into **Genie Code (Agent mode)** exactly as written. Each prompt names a `launchpad-*` skill, which
carries the deterministic steps, exact SQL and guardrails; the prompt only states the goal. After the agent
finishes, run the mission checkpoint (`src/notebooks/ops/verify`, `mission=<id>`) — it must pass.

The prompts use the Lakehouse Real-Time (Lakehouse//RT) warehouse, which [WAREHOUSE_FIT.md](../docs/WAREHOUSE_FIT.md)
explains. Dollar figures are estimates at list price; yours may differ. If Genie Code stalls, every skill step is short
enough to run by hand. For further exploration beyond the missions, see [explore/](explore/) or ask
`@launchpad-explore what next?`.

---

### P1 · Ingestion: files, Zerobus and Lakebase (mission M1)
```
@launchpad-ingestion Show me the three ways data reaches the Quickstart: browse one day of landing files and the
metadata columns of bronze_orders, then guide me through placing 3 orders in the Ops Console's Live Orders page and
show me their events in bronze_app_events. Finish by running only the daily job's lakebase_export task and showing
the same orders in lb_app_orders.
```
Checkpoint M1: run `src/notebooks/ops/verify` with `mission=M1`.

### P2 · Medallion pipeline and data quality (mission M2)
```
@launchpad-pipeline Explain the launchpad-medallion pipeline layer by layer from its source files, show how many rows
each expectation dropped in the last 7 days from the event log, and explain how AI Functions enrich silver_tickets
once per ticket. Then run launchpad-02-daily now and confirm a pipeline update completed.
```
Checkpoint M2: run `src/notebooks/ops/verify` with `mission=M2`.

### P3 · Extend the pipeline (mission M3)
```
@launchpad-pipeline Add a gold materialized view called gold_customer_cohorts to the Quickstart pipeline: one row
per signup month with customers, buyers (customers with at least one non-cancelled order within 90 days of
signup) and repeat_rate_90d (share of buyers with 2 or more orders in that window). Follow the skill: prototype
the query on the Serverless SQL warehouse, add it as a new pipeline file, run an update of only that table, and
verify it has rows.
```
Checkpoint M3: run `src/notebooks/ops/verify` with `mission=M3`.

### P4 · Orchestrate and recover (mission M4)
```
@launchpad-jobs Run launchpad-02-daily with scenario = outage and wait for it to fail at generate_increment. Tell me to
open the failed task and click Diagnose Error, and explain what it found. Then repair the run with scenario = normal
and confirm every task succeeded.
```
Checkpoint M4: run `src/notebooks/ops/verify` with `mission=M4`.

### P5 · Serverless SQL and metric views (mission M5)
```
@launchpad-sql On the Quickstart Serverless SQL warehouse, query mv_lakeshore_sales for Revenue and AOV by Order Month
and Channel with MEASURE(), explain why the metric view keeps AOV correct at any grain, and show me how to open the
query profile and the warehouse's monitoring page.
```
Checkpoint M5: run `src/notebooks/ops/verify` with `mission=M5`.

### P6 · Add a dashboard page (mission M6 — run inside the dashboard editor's Genie Code)
```
Add a page called "Customer health" to this dashboard with three widgets: a counter of customers with
churn_risk = 'high' from gold_customer_360, a bar chart of high churn-risk customers by region, and a line chart
of weekly revenue by channel using MEASURE(`Revenue`) from mv_lakeshore_sales. Use the Quickstart Serverless SQL
warehouse and keep the existing pages unchanged.
```
Checkpoint M6: run `src/notebooks/ops/verify` with `mission=M6`.

### P7 · Genie Agent (mission M7)
```
@launchpad-genie-agent In the Quickstart · Lakeshore Analyst Genie Agent, make sure the question "Which product
categories have the highest return rate over the last 90 days?" is answered correctly: write and test the SQL,
add it as an example SQL and as a benchmark question, and apply the change to the Genie Agent.
```
Checkpoint M7: run `src/notebooks/ops/verify` with `mission=M7`.

### P8a · Warehouse Fit on sample data (mission M8)
```
@launchpad-warehouse-fit Run the Warehouse Fit benchmark in synthetic mode (full run, not quick), wait for it to
finish, and summarize which query archetypes are faster on Lakehouse//RT, which are better on Serverless SQL,
and why.
```
### P8b · Warehouse Fit on your real query history (mission M8)
```
@launchpad-warehouse-fit Analyze my last 14 days of query history: replay at most 20 eligible query patterns with
a $10 replay budget, then tell me whether any of my workloads should move to Lakehouse//RT, or whether my
warehouse selection is already optimized.
```
Checkpoint M8: run `src/notebooks/ops/verify` with `mission=M8`.

### P9 · Lakebase branch (mission M9)
```
@launchpad-lakebase Create a dev branch of the Quickstart Lakebase project with a 1-day TTL, add a nullable
promo_code column to app_orders on the dev branch only, insert one test order there, and show me that
app_orders on production is unchanged. Register the branch in the Quickstart's state.
```
Checkpoint M9: run `src/notebooks/ops/verify` with `mission=M9`.

### P10 · The Ops Console app (mission M10)
```
@launchpad-app Start the Ops Console if it's stopped and give me a guided tour: run 25 lookups in the Latency Race and
explain the ranking, place one order in Live Orders, ask Ask AI one question, and open the embedded Executive
dashboard. Then show me the app's logs and the resources it uses.
```
Checkpoint M10: run `src/notebooks/ops/verify` with `mission=M10`.

### P11 · Genie Code job task: daily ops brief (mission M11 — paste into the job task's Prompt field)
```
Use the launchpad-ops-brief skill to write yesterday's Lakeshore Outfitters ops brief and save it to the
ops_daily_brief table with source genie_code_job_task. Finish with the brief in markdown.
```
Checkpoint M11: run `src/notebooks/ops/verify` with `mission=M11`. Optional: add a Genie Code task with this prompt to
`launchpad-02-daily` in the job editor. The brief then records source `genie_code_job_task`.

### P12 · AI everywhere (mission M12)
```
@launchpad-ai Show me how often the pipeline's AI labels agree with the ground truth in gold_ticket_insights, then use
ai_query with databricks-claude-haiku-5-5 to draft replies to 5 negative tickets, and tell me how to compare it with
databricks-claude-sonnet-5-5 in AI Playground.
```
Checkpoint M12: run `src/notebooks/ops/verify` with `mission=M12`.

### P13 · Governance (mission M13)
```
@launchpad-governance Show me the lineage from the landing files to the Executive Overview, show the masked PII in
silver_customers and who can see real values, then walk me through enabling data quality monitoring on the Quickstart
schema only. Finish with who accessed the schema this week, from the audit system table.
```
Checkpoint M13: run `src/notebooks/ops/verify` with `mission=M13`.

### P14 · FinOps forecast (mission M14)
```
@launchpad-finops How much has the Quickstart spent so far, what is driving it, and what will the 30-day total
be at the current daily spend rate? Is anything running right now that I should stop?
```
Checkpoint M14: run `src/notebooks/ops/verify` with `mission=M14`. The M14 checkpoint needs 7 days of data.

### P15 · Bring your own data (mission M15)
```
@launchpad-byod My data is in <catalog>.<schema>. Map my tables onto the Quickstart data contract, save the mapping,
validate it and fix any failures. Do not activate until I confirm.
```
Checkpoint M15: run `src/notebooks/ops/verify` with `mission=M15`. See [BYOD.md](../docs/BYOD.md).

### P16a · Model serving (mission M16, option a)
```
@launchpad-ai Run the M16a model serving mission: open missions/M16a_model_serving, explain each step as it runs
(features, the MLflow run, Unity Catalog registration, the scale-to-zero endpoint), test the endpoint with two
customers, and remind me that it's deleted after 24 hours.
```
Checkpoint M16: run `src/notebooks/ops/verify` with `mission=M16`.

### P16b · Delta Sharing (mission M16, option b)
```
@launchpad-governance Run the M16b Delta Sharing mission: open missions/M16b_delta_sharing, check I have CREATE SHARE
and CREATE RECIPIENT first, explain the share and the open-sharing recipient it creates, and show me how a partner
would read the data with the activation link.
```
Checkpoint M16: run `src/notebooks/ops/verify` with `mission=M16`.

### P17 · Tear everything down (mission M17)
```
@launchpad-teardown Remove everything the Quickstart created in this workspace: run the dry run first and show me the full
list, wait for my confirmation, then delete it, restore the settings it changed, run Destroy and verify nothing is
left.
```
Checkpoint M17: TEARDOWN itself reports 0 resources remaining (the state file is gone afterwards).

### PCLI · Coding agent on your laptop (mission M12)
Open a terminal in your clone of this repo and start **Genie Code CLI** (`genie`) or `ug claude`:
```
Read AGENTS.md. Using the launchpad-finops skill, tell me what the Quickstart has spent so far and what is
running right now. My catalog is <catalog>.
```
