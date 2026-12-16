# 05 · Lakehouse Real-Time (Lakehouse//RT, Beta)

The **Launchpad Lakehouse RT** warehouse (Lakehouse//RT, Beta) answers selective, high-concurrency reads in
milliseconds; Serverless SQL wins on big scans and writes. The Warehouse Fit report measures both on the same
queries. These prompts read the evidence, test the boundary, and run the benchmark on demo data or your own history.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-RT-1 · Read the baseline Warehouse Fit report
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-warehouse-fit`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-warehouse-fit Read the latest Warehouse Fit run and explain, archetype by archetype, which queries were
faster on Lakehouse//RT, which stayed on Serverless SQL, by how much, and why.
```

### X-RT-2 · Same lookup, two warehouses
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-sql`, `launchpad-warehouse-fit`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-sql Run the same point lookup (one customer from gold_customer_360 by customer_id) 10 times on the
Launchpad Lakehouse RT warehouse and 10 times on Serverless SQL, with the result cache off, in one batch (no polling
loop). Show p50 and p95 for each from system.query.history and explain the difference.
```

### X-RT-3 · Run the Latency Race
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$0.50 plus app time (~$0.48/h) (estimate)
- **Skills:** `launchpad-app`, `launchpad-warehouse-fit`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-app I'll run 25 lookups in the Ops Console's Latency Race. Tell me where to click, then explain the result:
why Lakebase, Lakehouse//RT and Serverless SQL rank the way they do for this lookup, and which one I'd pick for an
app, a dashboard tile and an ad-hoc analysis.
```

### X-RT-4 · What RT says no to
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-warehouse-fit`, `launchpad-sql`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-warehouse-fit Show me Lakehouse//RT's limits on purpose: on the RT warehouse, try a system table query, an
AI Function call and a CREATE TABLE in the Launchpad schema, capture each error, then run the same three on Serverless
SQL. Turn the results into a one-paragraph routing rule for my team.
```

### X-RT-5 · Full benchmark with concurrency
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$3 (estimate)
- **Skills:** `launchpad-warehouse-fit`
- **Creates:** one Warehouse Fit run (rows in `fit_*`, a report in the reports volume)
- **Undo:** nothing to undo (TEARDOWN drops the schema)

```text
@launchpad-warehouse-fit Run the Warehouse Fit benchmark in synthetic mode (full, not quick), wait for it, and
explain the concurrency and cold-start results: how each warehouse behaved with 8 parallel clients and what that
means for an app with many users.
```

### X-RT-6 · Would any of my workloads fit RT? (no replay)
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-warehouse-fit`
- **Creates:** one static Warehouse Fit history run (rows in `fit_*`)
- **Undo:** nothing to undo

```text
@launchpad-warehouse-fit Analyze my last 14 days of query history statically, without replaying any queries, and tell
me which query patterns look like Lakehouse//RT candidates, what share of my SELECT volume they are, and what you'd
need to replay to be sure.
```

### X-RT-7 · A real-time tiles dashboard
- **Level:** Stretch
- **Time:** 40 min
- **Cost:** ~$2–3 (estimate)
- **Skills:** `launchpad-dashboard`, `launchpad-warehouse-fit`
- **Creates:** dashboard `Launchpad · Real-time tiles` in `/Users/<you>/e2e_quickstart` (registered)
- **Undo:** delete the dashboard; TEARDOWN deletes it

```text
@launchpad-dashboard Build a small dashboard "Launchpad · Real-time tiles" on the Launchpad Lakehouse RT warehouse
with three counters from gold tables (today's orders, today's revenue, high churn-risk customers). Publish it, then
make a copy of one tile on Serverless SQL and compare load times. Register the dashboard.
```
