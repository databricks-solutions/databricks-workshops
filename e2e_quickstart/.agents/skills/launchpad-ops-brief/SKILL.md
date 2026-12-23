---
name: launchpad-ops-brief
description: Produce the Lakeshore Outfitters daily ops brief — pipeline health, data-quality drops, revenue vs 7-day average, support sentiment, spend vs limit — and save it to the ops_daily_brief table. Use for "daily brief", "ops summary", "what happened yesterday", and in the Genie Code job task of launchpad-02-daily.
---

# Quickstart daily ops brief

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Writes ONE row per day into `<catalog>.<schema>.ops_daily_brief`. Run the SQL below on the
Serverless SQL warehouse `{ctx["sql_warehouse_id"]}` (NOT the Lakehouse Real-Time (Lakehouse//RT) warehouse — RT can't read the event log
or system tables). The brief date `D` is **yesterday (UTC)** unless the user gives a date.

## Step 1 — collect the numbers (run exactly these queries)
```sql
-- 1. Sales for D vs trailing 7 days
WITH d AS (SELECT order_date, sum(net_revenue) AS revenue, sum(orders) AS orders
           FROM <catalog>.<schema>.gold_daily_sales
           WHERE order_date BETWEEN date_sub(current_date(), 8) AND date_sub(current_date(), 1)
           GROUP BY order_date)
SELECT max_by(revenue, order_date) AS revenue, max_by(orders, order_date) AS orders,
       avg(CASE WHEN order_date < date_sub(current_date(), 1) THEN revenue END) AS revenue_7d_avg
FROM d;
```
```sql
-- 2. Pipeline health + data-quality drops in the silver tables in the last 24h (same basis as the Data quality alert)
SELECT max_by(details:update_progress.state::string, timestamp) FILTER (WHERE event_type = 'update_progress') AS pipeline_status,
       coalesce(sum(details:flow_progress.data_quality.dropped_records::bigint)
                FILTER (WHERE origin.flow_name LIKE '%.silver_%'), 0) AS dq_dropped_rows,
       coalesce(sum(details:flow_progress.metrics.num_output_rows::bigint)
                FILTER (WHERE origin.flow_name LIKE '%.silver_%'), 0) AS silver_rows_written
FROM event_log(TABLE(<catalog>.<schema>.silver_orders))
WHERE timestamp >= current_timestamp() - INTERVAL 24 HOURS;
```
```sql
-- 3. Negative support tickets on D, top category
SELECT sum(tickets) FILTER (WHERE ai_sentiment = 'negative') AS negative_tickets,
       max_by(ai_category, tickets) FILTER (WHERE ai_sentiment = 'negative') AS top_negative_category
FROM <catalog>.<schema>.gold_ticket_insights
WHERE created_date = date_sub(current_date(), 1);
```
```sql
-- 4. Quickstart spend to date (written daily by the cost guard)
SELECT round(sum(usd), 2) AS spend_to_date_usd FROM <catalog>.<schema>.fin_usage_daily
WHERE attributed_by <> 'none';
```

## Step 2 — decide what is anomalous (rules, apply literally)
- Revenue change = (revenue − revenue_7d_avg) / revenue_7d_avg. Flag if ≤ −20% or ≥ +30%.
- Flag pipeline_status other than `COMPLETED`.
- Flag dq_dropped_rows > 1% of (dq_dropped_rows + silver_rows_written) — the Data quality alert's rule. (On launch
  day the window includes the 90-day backfill, so compare rates, never raw counts.)
- Flag negative_tickets > 2× its usual level (compare with the 7 previous days in gold_ticket_insights).
- Flag if spend_to_date_usd ÷ (day of the 30-day run) × 30 > {ctx["budget_usd"]} (the 30-day projection is above the
  spend limit).
If something is flagged, run ONE follow-up query to explain it (e.g. revenue by channel/region for D vs the
prior 7 days) and mention the result in one sentence.

## Step 3 — write the brief (exactly one INSERT)
```sql
INSERT INTO <catalog>.<schema>.ops_daily_brief
SELECT date_sub(current_date(), 1), current_timestamp(), '<source>', '<one-line headline>',
       '<pipeline_status>', <revenue>, <revenue_7d_avg>, <revenue_change_pct>, <orders>,
       <dq_dropped_rows>, <negative_tickets>, <spend_to_date_usd>, {ctx["budget_usd"]},
       '<comma-separated anomalies or none>', '<markdown brief, ≤ 12 lines, escape single quotes>';
```
`<source>` = `genie_code_job_task` when running inside a job, otherwise `genie_code_chat`.
If a row for that date already exists, DELETE it first (`DELETE FROM … WHERE brief_date = date_sub(current_date(), 1)`).

## Step 4 — final answer
Reply with the markdown brief (headline first, then bullets: revenue, pipeline/DQ, support, spend, anomalies).

## Guardrails
Read-only except the single DELETE/INSERT on `ops_daily_brief`. Don't start other jobs, don't change resources.
