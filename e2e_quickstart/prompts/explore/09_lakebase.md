# 09 · Lakebase: serverless Postgres next to the lakehouse

The Lakebase Autoscaling project behind the Ops Console holds the app's operational tables (`app_orders`,
`inventory`) and a synced copy of `gold_customer_360` for millisecond lookups. It scales to zero when idle and
branches like Git. These prompts explore it, branch it, travel back in time and serve more lakehouse data from it.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-LB-1 · Tour the Lakebase project
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0.50 (estimate)
- **Skills:** `launchpad-lakebase`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-lakebase Give me a tour of the Launchpad Lakebase project: its branches, the production endpoint's
autoscaling range and scale-to-zero setting, the tables in the default database, and today's orders in app_orders by
status. Tell me where to see the same in the Lakebase App.
```

### X-LB-2 · How fresh is the synced table?
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-lakebase`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-lakebase Compare gold_customer_360 in the lakehouse with its synced table in Lakebase: row counts, the
latest refreshed_at on each side, and one customer looked up in both. Explain when the daily job refreshes it and why
Lakehouse//RT reads the Delta table instead.
```

### X-LB-3 · Query the past with a point-in-time branch
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$0.50–1 (estimate)
- **Skills:** `launchpad-lakebase`
- **Creates:** Lakebase branch `asof` with a 1-day expiry (registered)
- **Undo:** delete the branch or let it expire; TEARDOWN deletes the project

```text
@launchpad-lakebase Create a branch "asof" of the Launchpad Lakebase project from production as it was one hour ago,
with a 1-day expiry, and register it. Compare the app_orders row count on the branch and on production, and explain
how the same feature restores lost data.
```

### X-LB-4 · Test an index on a branch
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-lakebase`
- **Creates:** Lakebase branch `perf` with a 1-day expiry (registered)
- **Undo:** delete the branch or let it expire; TEARDOWN deletes the project

```text
@launchpad-lakebase On a new branch "perf" (1-day expiry, registered), show EXPLAIN ANALYZE for "recent orders of one
customer" on app_orders, add an index on (customer_id, created_at), and show the plan again. Confirm production has
no new index and tell me how I'd roll this out for real.
```

### X-LB-5 · Watch it scale
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 plus app time (~$0.48/h) (estimate)
- **Skills:** `launchpad-lakebase`, `launchpad-app`
- **Creates:** simulated orders in `app_orders`
- **Undo:** nothing to undo

```text
@launchpad-lakebase I'll click Simulate traffic in the Ops Console's Live Orders page. Tell me what to watch in the
Lakebase monitoring page (compute units, connections), then show how many orders arrived per minute, and tell me
when the endpoint is back at zero.
```

### X-LB-6 · Change data feed to Delta (Public Preview)
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$1–3 (estimate)
- **Skills:** `launchpad-lakebase`, `launchpad-ingestion`
- **Creates:** a change data feed from `app_orders` into a Delta table in the Launchpad schema
- **Undo:** stop the feed; TEARDOWN drops the schema and deletes the project

```text
@launchpad-lakebase If the Lakebase CDF preview (Public Preview) is on, follow the Lakebase change data feed
documentation to export app_orders changes into a Delta table x_app_orders_cdf in the Launchpad schema. Place two
orders in the app, show the change rows, and compare this with the daily lakebase_export task. If the preview is
off, stop and tell me who can turn it on.
```

### X-LB-7 · Serve another gold table from Postgres
- **Level:** Stretch
- **Time:** 40 min
- **Cost:** ~$1–3 (estimate)
- **Skills:** `launchpad-lakebase`
- **Creates:** a synced table from `gold_product_performance` into Lakebase (registered)
- **Undo:** delete the synced table; TEARDOWN deletes it and the project

```text
@launchpad-lakebase Create a snapshot synced table from gold_product_performance into the Launchpad Lakebase database,
keyed on product_id, using the launchpad.lakebase helpers. Register it, wait until it's online, then query the top 5
products by 30-day revenue from Postgres and time it against the same lookup on Lakehouse//RT.
```
