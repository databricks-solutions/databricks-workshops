---
name: launchpad-pipeline
description: Extend the Launchpad Lakeflow Spark Declarative Pipeline (launchpad-medallion) — add a gold materialized view or silver table, data-quality expectations, or AI enrichment, then run and verify an update. Use for "add a table to the pipeline", "new gold table", "cohorts", "expectation", "medallion".
---

# Extend the Launchpad pipeline

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

The pipeline `launchpad-medallion` (id `{ctx["pipeline_id"]}`) is serverless and triggered. Its SQL sources are in
`{ctx["files_root"]}/src/pipeline/` (bundle copy). It reads raw files from
`/Volumes/<catalog>/<schema>/landing` and writes to `<catalog>.<schema>`.

## Steps (follow in order)
1. **Inspect** the existing sources: list `{ctx["files_root"]}/src/pipeline/` and read the gold file(s) to copy the
   style (one `CREATE OR REFRESH MATERIALIZED VIEW` per object, comments, `CLUSTER BY` on lookup keys).
2. **Check inputs**: `DESCRIBE TABLE <catalog>.<schema>.<input>` for every column you will use.
   Prototype the SELECT on the Serverless SQL warehouse with a `LIMIT 20` until results look right.
3. **Write a NEW file** `{ctx["files_root"]}/src/pipeline/gold_<name>.sql` (don't edit existing files) with:
   ```sql
   CREATE OR REFRESH MATERIALIZED VIEW gold_<name>
   COMMENT "<what it is, grain, owner: genie-code>"
   AS SELECT ... FROM silver_orders ...;
   ```
   Use unqualified table names (the pipeline sets catalog/schema). Add expectations if relevant:
   `CONSTRAINT valid_x EXPECT (x IS NOT NULL) ON VIOLATION DROP ROW`.
4. **Run an update** of just your table (cheap):
   `POST /api/2.0/pipelines/{ctx["pipeline_id"]}/updates` with `{"refresh_selection": ["gold_<name>"]}`
   (or the pipeline UI → *Run selected*). Wait until state is `COMPLETED`; if it fails, read the error in
   the update details, fix the file and re-run.
5. **Verify**: `SELECT count(*) FROM <catalog>.<schema>.gold_<name>` > 0 and spot-check 10 rows.
6. **Tell the user** what you built, the row count, and that the file lives in the bundle copy: to keep it
   after a future `bundle deploy`, copy it into their Git folder `src/pipeline/` and commit.

## Example (mission M3)
Monthly signup cohorts with 90-day repeat-purchase rate:
```sql
CREATE OR REFRESH MATERIALIZED VIEW gold_customer_cohorts
COMMENT "Monthly signup cohorts: customers, buyers, 90-day repeat rate. Built by Genie Code (mission M3)."
AS
WITH firsts AS (
  SELECT c.customer_id, date_trunc('MONTH', c.signup_date) AS cohort_month,
         min(o.order_date) AS first_order_date,
         count(DISTINCT o.order_id) AS orders_90d
  FROM silver_customers c
  LEFT JOIN silver_orders o
    ON o.customer_id = c.customer_id AND o.status <> 'cancelled'
   AND o.order_date BETWEEN c.signup_date AND date_add(c.signup_date, 90)
  GROUP BY ALL
)
SELECT cohort_month, count(*) AS customers,
       count_if(first_order_date IS NOT NULL) AS buyers,
       round(count_if(orders_90d >= 2) / nullif(count_if(first_order_date IS NOT NULL), 0), 4) AS repeat_rate_90d
FROM firsts GROUP BY cohort_month;
```

## Guardrails
- Never `full_refresh` the whole pipeline unless the user asks: it reprocesses 90 days and re-runs AI Functions
  on the last 7 days of tickets in one batch — ≈ $30 (list price measured in a test workspace, AWS us-east-1, Dec 2026;
  yours may differ). Refresh only your table (`refresh_selection`).
- Don't drop or rename existing tables; dashboards, the Genie Agent and the app depend on them.
- AI Functions (`ai_classify`, `ai_analyze_sentiment`, `ai_query`) cost money per row — only on new rows
  (streaming tables), never in a materialized view over the full history.
