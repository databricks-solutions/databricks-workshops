---
name: launchpad-governance
description: Unity Catalog governance in the Databricks End-to-End Quickstart — lineage from landing files to the dashboard, the PII column masks on silver_customers, tags, row filters, Data Classification, data quality monitoring (anomaly detection), audit logs in system tables, and the M16b Delta Sharing mission. Use for "governance", "lineage", "PII", "mask", "row filter", "tags", "classification", "data quality monitoring", "audit", "who accessed", "Delta Sharing".
---

# Quickstart governance

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## What's in place
- **Column masks** on `silver_customers` (`mask_email`, `mask_phone`, `mask_street` in `<catalog>.<schema>`): values
  are unmasked only for members of the account group `launchpad_pii_readers`. `gold_customer_360` exposes only
  `email_masked`.
- **Lineage** is captured automatically: landing volume → `bronze_*` → `silver_*` → `gold_*` → `mv_lakeshore_sales`
  → dashboards, the Genie Agent and the app.
- **Tags** `launchpad=<demo_id>` on jobs, pipelines and warehouses (bundle presets add `workshop: e2e_quickstart`).

## Recipes (Serverless SQL warehouse)
```sql
-- lineage, as data
SELECT source_table_full_name, target_table_full_name, max(event_time) AS last_seen
FROM system.access.table_lineage
WHERE target_table_catalog = '<catalog>' AND target_table_schema = '<schema>'
  AND event_time > current_timestamp() - INTERVAL 7 DAYS GROUP BY ALL ORDER BY 2;
-- masks in place
SELECT table_name, column_name, mask_name FROM system.information_schema.column_masks
WHERE table_catalog = '<catalog>' AND table_schema = '<schema>';
-- who did what on the schema (last 7 days, this workspace only)
SELECT event_time, user_identity.email, action_name, request_params.full_name_arg
FROM system.access.audit
WHERE workspace_id = '<workspace id>' AND service_name = 'unityCatalog'
  AND request_params.full_name_arg LIKE '<catalog>.<schema>.%' AND event_date >= current_date() - 7
ORDER BY event_time DESC LIMIT 50;
```
- **See masking work:** `SELECT email, phone FROM <catalog>.<schema>.silver_customers LIMIT 5` (masked), then an
  account admin adds the user to `launchpad_pii_readers` and the same query shows real values.
- **Tags:** tag the schema and regular tables, not pipeline-owned ones: `ALTER SCHEMA <catalog>.<schema> SET TAGS
  ('launchpad_domain' = 'retail')`; `ALTER TABLE <catalog>.<schema>.ops_daily_brief SET TAGS ('data_owner' = 'ops')`.
- **Row filter (Build):** on a copy you own, never on pipeline tables:
  `CREATE OR REPLACE TABLE <catalog>.<schema>.x_store_daily AS SELECT * FROM <catalog>.<schema>.gold_store_daily;`
  `CREATE OR REPLACE FUNCTION <catalog>.<schema>.rf_region(region STRING) RETURN is_account_group_member('launchpad_pii_readers') OR region = 'Online';`
  `ALTER TABLE <catalog>.<schema>.x_store_daily SET ROW FILTER <catalog>.<schema>.rf_region ON (region);`
  then compare row counts.
- **Data quality monitoring (anomaly detection):** Catalog Explorer → `<catalog>.<schema>` → **Details** →
  **Data Quality Monitoring** → **Enable**, for this schema only. It checks freshness and completeness of every
  table in the background. This is what mission M13 checks.
- **Data Classification:** needs `MANAGE` on the catalog, and it's configured per catalog. In the catalog's
  **Details** → **Data Classification** → **Enable**, set **Schema scope** to this schema only, never all schemas of
  a shared catalog. If the user doesn't manage the catalog, skip it and explain.
- **Delta Sharing (mission M16b):** run `<quickstart>/missions/M16b_delta_sharing` (a share with two gold
  datasets and an open-sharing recipient; it needs CREATE SHARE and CREATE RECIPIENT and registers both).

## Verify
Quote the rows that prove it (mask rows, a lineage edge, the filtered row count). Mission M13's check (`mission=M13`)
needs the masks and data quality monitoring on the schema.

## Rules
Never change grants, masks or tags outside `<catalog>.<schema>`, and never drop the mask functions (the pipeline
attaches them). Don't create account groups yourself; ask an account admin. The system-table queries cost one
warehouse wake-up (~$1, estimate at list price); a monitoring or classification scan runs on serverless compute
(cents to a few dollars for this schema, estimate).
