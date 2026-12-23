# 12 · Governance with Unity Catalog

The Quickstart is governed by Unity Catalog: lineage from the landing files to the dashboard, masked PII
in `silver_customers`, tags, audit logs in system tables, and sharing with partners. These prompts show what's
already in place and add controls of your own, scoped to the Quickstart schema.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-GOV-1 · Lineage from file to dashboard
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-governance`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-governance Trace the lineage of the Executive Overview's revenue numbers back to the landing files: show
it from system.access.table_lineage, then tell me where to see the same graph in Catalog Explorer and which
downstream assets would break if gold_sales_lines changed.
```

### X-GOV-2 · See PII masking at work
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-governance`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-governance Show me five customers from silver_customers as I see them, explain the three mask functions
and who sees real values, and show how gold_customer_360 avoids raw PII altogether.
```

### X-GOV-3 · Who touched my data?
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-governance`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-governance From system.access.audit for this workspace, show who read or changed objects in the Quickstart
schema in the last 7 days, grouped by user and action, including the app's service principal and the jobs.
```

### X-GOV-4 · A row filter on your own copy
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-governance`
- **Creates:** table `x_store_daily` and function `rf_region` in the Quickstart schema
- **Undo:** drop them; TEARDOWN drops the schema

```text
@launchpad-governance Follow the skill's row filter recipe: copy gold_store_daily to x_store_daily, add a row filter
that shows only online sales unless you're in launchpad_pii_readers, and show the row counts before and after.
Explain how the same pattern scales with ABAC policies.
```

### X-GOV-5 · Tag and find
- **Level:** Build
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-governance`
- **Creates:** tags on the Quickstart schema and two of its regular tables
- **Undo:** unset the tags; TEARDOWN drops the schema

```text
@launchpad-governance Tag the Quickstart schema with launchpad_domain = retail and tag ops_daily_brief and
lb_app_orders with a data_owner, then find them again through information_schema tag views and Catalog Explorer
search.
```

### X-GOV-6 · Turn on data quality monitoring
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1–3 (estimate; monitoring runs on serverless)
- **Skills:** `launchpad-governance`
- **Creates:** data quality monitoring (anomaly detection) on the Quickstart schema
- **Undo:** disable it on the schema; TEARDOWN drops the schema

```text
@launchpad-governance Walk me through enabling data quality monitoring (anomaly detection) on the Quickstart schema
only, then explain what it checks for each table (freshness and completeness), when the first results appear and how
they relate to the pipeline's own expectations.
```

### X-GOV-7 · Data Classification for this schema only
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$1–3 (estimate; the scan runs on serverless)
- **Skills:** `launchpad-governance`
- **Creates:** a Data Classification configuration on the catalog, scoped to the Quickstart schema
- **Undo:** disable classification for the schema; it isn't a Quickstart object, so TEARDOWN won't remove it

```text
@launchpad-governance Check whether I have MANAGE on the Quickstart catalog. If I do, walk me through enabling Data
Classification with the schema scope set to the Quickstart schema only, then review what it detected in
silver_customers and gold_customer_360. If I don't, explain what I'd need and stop.
```
