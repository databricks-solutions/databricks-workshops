# 04 · SQL warehousing: Serverless SQL and metric views

The **Quickstart Serverless SQL** warehouse serves BI, the Genie Agent and alerts, and the Unity Catalog metric view
`mv_lakeshore_sales` defines revenue, orders, AOV and margin once for everyone. These prompts query it, profile it,
read your own query history as data, and add semantic objects of your own.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-SQL-1 · Metric view basics
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-sql`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-sql Show me AOV and Margin % by channel and order month from mv_lakeshore_sales for the last 3 months,
then show why the same AOV computed as an average of daily averages from gold_daily_sales gives a different (wrong)
answer.
```

### X-SQL-2 · Read a query profile
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-sql`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-sql Write a query for the top 20 customers by 90-day net revenue with their rank within their region
(window function over silver_orders joined to gold_customer_360), run it, and tell me how to open its query
profile. Then explain the three most expensive operators and the bytes read.
```

### X-SQL-3 · Your query history as data
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-sql`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-sql From system.query.history, show my 10 slowest queries on the Quickstart Serverless SQL warehouse in
the last day, how many were served from the result cache, and the total bytes read. Suggest one fix for the slowest.
```

### X-SQL-4 · A customer metric view
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-sql`
- **Creates:** metric view `mv_lakeshore_customers` in the Quickstart schema
- **Undo:** `DROP VIEW` it; TEARDOWN drops the schema

```text
@launchpad-sql Create a metric view mv_lakeshore_customers over gold_customer_360 with dimensions Region, Segment,
Loyalty Tier, Churn Risk and Favorite Category, and measures Customers, Lifetime Value, Average Order Value and High
Churn Share. Test every measure with MEASURE() and compare one number with a hand-written query.
```

### X-SQL-5 · A parameterized query for business users
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-sql`
- **Creates:** a saved query `Quickstart · Regional revenue` in `/Users/<you>/e2e_quickstart`
- **Undo:** delete the query; TEARDOWN deletes the folder

```text
@launchpad-sql Write a query on mv_lakeshore_sales with :region and :start_date parameters that returns weekly
Revenue, Orders and AOV, test it for two regions, and save it as "Quickstart · Regional revenue" in my
e2e_quickstart folder on the Quickstart Serverless SQL warehouse.
```

### X-SQL-6 · A SQL materialized view
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$2–4 (estimate; a serverless pipeline runs behind it)
- **Skills:** `launchpad-sql`
- **Creates:** materialized view `x_daily_channel_mv` in the Quickstart schema
- **Undo:** `DROP MATERIALIZED VIEW` it; TEARDOWN drops the schema

```text
@launchpad-sql Create a SQL materialized view x_daily_channel_mv with daily revenue and orders by channel from
gold_sales_lines, without a schedule. Refresh it once, compare query time against the same aggregate on
gold_sales_lines with the result cache off, and explain what a refresh costs and when an MV is worth it.
```

### X-SQL-7 · Cold start, warm start and the cache
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$2 (estimate)
- **Skills:** `launchpad-sql`, `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-sql Measure the Quickstart Serverless SQL warehouse three ways for the same 5 dashboard-style queries on
mv_lakeshore_sales: after it auto-stopped (cold), right after (warm, cache off) and with the result cache on. Show
the timings from system.query.history and explain what the 5-minute auto-stop costs and saves.
```
