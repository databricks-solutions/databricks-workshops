# 02 · Pipelines: the medallion in Lakeflow Spark Declarative Pipelines

`launchpad-medallion` turns raw files into `bronze_*` streaming tables, `silver_*` tables with AUTO CDC and
data-quality expectations, and `gold_*` materialized views. These prompts read it, measure it and extend it with new
tables, expectations, history and AI, always refreshing only what you add.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-PIPE-1 · Read the pipeline like an engineer
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-pipeline Explain the Quickstart pipeline to me from its source files: which bronze, silver and gold
tables exist, which silver tables use AUTO CDC and why, every expectation and what it drops, and which gold tables
feed the dashboards, the Genie Agent and the app. Then tell me what to look at in the pipeline editor's graph and
Data quality tab.
```

### X-PIPE-2 · Query the pipeline's event log
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-pipeline Use the event log of the Quickstart pipeline (event_log(TABLE(...silver_orders))) to show me the
last 5 updates with their duration, rows written per flow in the latest update, and rows dropped per expectation
over the last 7 days.
```

### X-PIPE-3 · Add a channel-mix gold table
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** pipeline file `gold_channel_mix.sql` and table `gold_channel_mix`
- **Undo:** delete the file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-pipeline Add a gold materialized view gold_channel_mix to the pipeline: one row per week and channel with
net revenue, orders and the channel's share of that week's revenue, from gold_sales_lines. Prototype the query
first, add it as a new pipeline file, refresh only that table and show me the last 8 weeks.
```

### X-PIPE-4 · Expectations on a new table
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** pipeline file `gold_large_orders.sql` and table `gold_large_orders`
- **Undo:** delete the file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-pipeline Add gold_large_orders: orders from silver_orders with net_amount above 500, with two
expectations: one that drops rows with a null customer_id and one that only warns when the discount is more than
half the order value. Refresh only that table, then show me the expectation metrics from the event log.
```

### X-PIPE-5 · Keep customer history with SCD type 2
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** pipeline file `silver_customers_history.sql` and streaming table `silver_customers_history`
- **Undo:** delete the file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-pipeline Add silver_customers_history: an AUTO CDC flow from bronze_customers stored as SCD type 2, keyed
on customer_id, sequenced by updated_at, deleting when op = 'DELETE', with ONLY these columns: customer_id, region,
segment, loyalty_tier, marketing_opt_in, updated_at (no PII), tracking history on loyalty_tier and segment. Refresh
only that table and show me customers whose loyalty tier changed, with __START_AT and __END_AT.
```

### X-PIPE-6 · Basket analysis in Python
- **Level:** Stretch
- **Time:** 40 min
- **Cost:** ~$2–3 (estimate)
- **Skills:** `launchpad-pipeline`
- **Creates:** pipeline file `gold_basket_pairs.py` and table `gold_basket_pairs`
- **Undo:** delete the file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-pipeline Add a Python file to the pipeline that defines a materialized view gold_basket_pairs: pairs of
categories bought in the same order over the last 30 days, with the number of orders and lift. Keep the SQL files
untouched, refresh only the new table, and show the top 10 pairs. Explain when Python beats SQL in a pipeline.
```

### X-PIPE-7 · AI on new rows only
- **Level:** Stretch
- **Time:** 40 min
- **Cost:** ~$2–5 (estimate; AI Functions on about one day of tickets)
- **Skills:** `launchpad-pipeline`, `launchpad-ai`
- **Creates:** pipeline file `silver_ticket_entities.sql` and streaming table `silver_ticket_entities`
- **Undo:** delete the file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-pipeline Add a streaming table silver_ticket_entities that reads STREAM(silver_tickets), keeps only
tickets from the last day, and calls ai_extract once per ticket for product_mentioned, issue and requested_action.
Tell me the estimated cost first, then refresh only that table and show 10 rows. Explain why this must be a streaming
table and not a materialized view.
```
