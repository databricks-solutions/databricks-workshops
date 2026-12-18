---
name: launchpad-ai
description: AI in the Databricks End-to-End Quickstart — AI Functions (ai_classify, ai_analyze_sentiment, ai_extract, ai_query, ai_forecast) on Lakeshore tickets and sales, Foundation Model APIs through Unity Gateway, AI Playground, MLflow tracking and tracing, and the M16a model serving mission. Use for "AI Functions", "LLM", "ai_query", "classify tickets", "forecast", "MLflow", "model serving", "Foundation Model APIs", "compare models".
---

# AI on Launchpad

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## What already uses AI
- `silver_tickets`: `ai_analyze_sentiment` (Public Preview) and `ai_classify` run **once per new ticket** in the
  pipeline (last `ai_backfill_days` days at launch). `gold_ticket_insights.label_category_match_rate` = how often
  `ai_category` agrees with the ground-truth `label_category`.
- The app's Ask AI: chat model `ctx["chat_model"]` (default `databricks-claude-sonnet-5-5`) with SQL tools, fast model `ctx["fast_model"]` (default `databricks-claude-haiku-5-5`)
  (pay-per-token Foundation Model APIs, governed and metered by Unity Gateway).

## Recipes (Serverless SQL warehouse `ctx["sql_warehouse_id"]`; ALWAYS on a small sample first)
```sql
-- quality of the pipeline's AI labels
SELECT ai_category, round(avg(label_category_match_rate), 3) AS match_rate, sum(tickets) AS tickets
FROM <catalog>.<schema>.gold_ticket_insights WHERE ai_category IS NOT NULL GROUP BY ALL ORDER BY tickets DESC;
-- structured extraction (ai_extract, version 2.1)
SELECT ticket_id, ai_extract(body, '["product_mentioned", "issue", "requested_action"]', map('version', '2.1')) AS x
FROM <catalog>.<schema>.silver_tickets WHERE created_date = (SELECT max(created_date) FROM <catalog>.<schema>.silver_tickets)
LIMIT 25;
-- any model via ai_query (fast model, short output)
SELECT ticket_id, ai_query('{ctx["fast_model"]}', concat('Reply to this customer in two sentences: ', body)) AS draft
FROM <catalog>.<schema>.silver_tickets WHERE ai_sentiment = 'negative' LIMIT 10;
-- 14-day revenue forecast (ai_forecast version 2, generally available)
SELECT * FROM ai_forecast(TABLE(SELECT order_date AS ds, sum(net_revenue) AS revenue
  FROM <catalog>.<schema>.gold_daily_sales GROUP BY ALL), horizon => date_add(current_date(), 14),
  time_col => 'ds', value_col => 'revenue', version => '2');
```
To keep a result, write it to a new table in the schema: `CREATE OR REPLACE TABLE <catalog>.<schema>.x_<name> AS …`
(TEARDOWN drops the schema). Never put AI Functions in a materialized view over the full history.

## MLflow
- **Tracking and tracing:** set the experiment to `/Users/<you>/e2e_quickstart/launchpad-<name>`, wrap the call in
  `@mlflow.trace`, and call the fast model with `w.serving_endpoints.get_open_ai_client()`
  (`from launchpad import api; w = api.client()`). Register the experiment:
  `state.register(w, ctx["catalog"], ctx["schema"], "experiment", exp.experiment_id, exp_path, "genie-code")`.
- **Model serving (mission M16a):** run `<quickstart>/missions/M16a_model_serving` (repeat-buyer model, UC
  registry, scale-to-zero endpoint `launchpad-repeat-buyer`, registered and deleted after 24 h). Don't build a
  second endpoint.

## AI Playground and coding agents
Point the user to **AI Playground** to compare the chat and fast models side by side on one ticket. On a laptop,
Genie Code CLI or `ug claude` in their clone use the same `AGENTS.md` and `.agents/skills`, billed through Unity
Gateway (mission M12).

## Verify
Quote rows and the call count. Mission M12's check (`mission=M12`) needs AI-enriched tickets and Foundation Model
API calls by you or the app.

## Rules and cost
Estimates at list price: ai_query or ai_extract on ≤ 100 short tickets costs cents to ~$1; the launch's one-time
batch over 7 days of tickets was ≈ $28. Always `LIMIT` first, report the row count, and ask before running AI
Functions on more than ~1,000 rows. Only create `launchpad-…` endpoints, experiments and models, and register them.
