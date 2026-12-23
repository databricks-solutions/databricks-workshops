---
name: launchpad-sql
description: SQL analytics and warehousing in the Databricks End-to-End Quickstart — the Serverless SQL warehouse, the Unity Catalog metric view mv_lakeshore_sales with MEASURE(), query profiles, query history in system tables, result caching, parameterized queries, and building a new metric view or SQL materialized view in the Quickstart schema. Use for "SQL", "metric view", "MEASURE", "query profile", "query history", "warehouse", "slow query", "semantic layer".
---

# SQL and warehousing in the Quickstart

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## The warehouses (bundle resources, size Small, 5-minute auto-stop, one cluster)
- **Quickstart Serverless SQL** `ctx["sql_warehouse_id"]`: BI, Genie Agent, alerts, exploration (~$8.40/h while
  running, estimate at list price).
- **Quickstart Lakehouse RT** `ctx["rt_warehouse_id"]` (Lakehouse//RT): low-latency reads of gold tables; no
  writes, no system tables, no AI Functions. See `launchpad-warehouse-fit` for when to use which.

## The metric view `<catalog>.<schema>.mv_lakeshore_sales`
Source `gold_sales_lines` (non-cancelled order lines). Dimensions: `Order Date`, `Order Month`, `Channel`, `Region`,
`Segment`, `Loyalty Tier`, `Category`, `Brand`, `Store`. Measures: `Revenue`, `Units`, `Orders`, `AOV`, `Margin`,
`Margin %`. Names with spaces need backticks:
```sql
SELECT `Order Month`, `Channel`, MEASURE(`Revenue`) AS revenue, MEASURE(`AOV`) AS aov
FROM <catalog>.<schema>.mv_lakeshore_sales GROUP BY ALL ORDER BY 1, 2;
```
Measures re-aggregate correctly at any grain (AOV is never an average of averages); that's the point of the metric
view, so prefer it over hand-written SUM/COUNT for revenue, orders, AOV and margin.

## Recipes
- **Query profile:** run a query, open **Query history**, select it, then **See query profile**. Explain the
  biggest operators (scan, shuffle, join) and bytes read.
- **Your queries as data:**
  ```sql
  SELECT start_time, total_duration_ms, read_bytes, produced_rows, from_result_cache, left(statement_text, 80) AS sql
  FROM system.query.history
  WHERE workspace_id = '<workspace id>' AND executed_by = '<ctx["user"]>' AND compute.warehouse_id = '<sql_warehouse_id>'
    AND start_time > current_timestamp() - INTERVAL 1 DAY ORDER BY start_time DESC LIMIT 20;
  ```
- **Result cache:** run the same query twice; the second is served from cache (`from_result_cache = true`). For a
  fair timing, run `SET use_cached_result = false;` first.
- **Parameters:** in the SQL editor, `WHERE region = :region` adds a widget; the same works in dashboards.
- **New metric view (Build):** in this schema only, e.g. over `gold_customer_360`:
  `CREATE OR REPLACE VIEW <catalog>.<schema>.mv_lakeshore_customers WITH METRICS LANGUAGE YAML AS $$ version: 1.1
  source: <catalog>.<schema>.gold_customer_360 dimensions: [...] measures: [...] $$`. Test it with MEASURE().
  Never replace `mv_lakeshore_sales`, which the setup job owns.
- **SQL materialized view (Stretch):** `CREATE MATERIALIZED VIEW <catalog>.<schema>.x_<name> AS …` runs a serverless
  pipeline behind the scenes. Refresh it manually (`REFRESH MATERIALIZED VIEW …`); don't add a schedule.

## Verify
Show the result rows and, for performance work, before and after timings from `system.query.history`. Mission M5's
check (`mission=M5`) looks for a MEASURE() query on `mv_lakeshore_sales` in your query history.

## Rules
Don't resize, edit or create warehouses (the bundle owns them, and a redeploy reverts UI edits). No polling loops
against a warehouse. Write new objects only in `<catalog>.<schema>`, named `x_<name>` or `mv_<name>`. Each idle
warehouse wake-up costs ~$0.70–1.40 (5 minutes of auto-stop plus the query; estimate), so batch your questions.
