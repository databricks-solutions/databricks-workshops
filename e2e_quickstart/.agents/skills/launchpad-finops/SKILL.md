---
name: launchpad-finops
description: Answer cost and budget questions for Launchpad — spend to date by module/product, projection to day 30, what's running, guardrail status — and adjust guardrails safely. Use for "how much have I spent", "budget", "cost", "DBUs", "what is running", "safe mode".
---

# Launchpad FinOps (mission M14)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Budget: **{ctx["budget_usd"]} USD** at list price. The daily cost guard writes demo-attributed spend to
`<catalog>.<schema>.fin_usage_daily` (`usage_date, module, billing_origin_product, sku_name, dbus, usd,
attributed_by`), the plan to `fin_budget_plan`, and actions to `fin_guard_events`. `fin_usage_daily` holds ALL
usage in the workspace; **demo spend is `attributed_by <> 'none'`** — always apply that filter unless the user
asks about the whole workspace. Dashboard:
**Launchpad · FinOps & Spend**.

## Answering spend questions (cheap — fin_* tables, Serverless SQL warehouse)
```sql
SELECT round(sum(usd), 2) AS spend_to_date FROM <catalog>.<schema>.fin_usage_daily WHERE attributed_by <> 'none';
SELECT module, round(sum(usd), 2) AS usd FROM <catalog>.<schema>.fin_usage_daily
WHERE attributed_by <> 'none' GROUP BY ALL ORDER BY usd DESC;
SELECT usage_date, round(sum(usd), 2) AS usd FROM <catalog>.<schema>.fin_usage_daily
WHERE attributed_by <> 'none' GROUP BY ALL ORDER BY 1;
-- whole workspace (context): drop the filter
SELECT billing_origin_product, round(sum(usd), 2) AS usd FROM <catalog>.<schema>.fin_usage_daily GROUP BY ALL ORDER BY usd DESC;
SELECT * FROM <catalog>.<schema>.fin_guard_events ORDER BY event_ts DESC LIMIT 20;
```

## Projection to day 30 (same math as the cost guard)
The guard's own projection is in its latest summary row — quote it first:
```sql
SELECT event_ts, spend_usd, projected_usd, level FROM <catalog>.<schema>.fin_guard_events
WHERE action LIKE 'evaluate:%' ORDER BY event_ts DESC LIMIT 1;
```
To recompute it: spend to date + (average USD/day over the 7 calendar days ending today, launch day included)
× (30 − demo day), where demo day 1 is the launch day (`created_at` in the state file):
```sql
WITH d AS (SELECT usage_date, sum(usd) AS usd FROM <catalog>.<schema>.fin_usage_daily
           WHERE attributed_by <> 'none' GROUP BY ALL),
     s AS (SELECT min(usage_date) AS first_day, sum(usd) AS spent,
                  sum(CASE WHEN usage_date > date_sub(current_date(), 7) THEN usd ELSE 0 END) / 7 AS burn_7d
           FROM d)
SELECT round(spent, 2) AS spend_to_date, round(burn_7d, 2) AS usd_per_day,
       datediff(current_date(), first_day) + 1 AS demo_day,
       round(spent + burn_7d * greatest(0, 30 - (datediff(current_date(), first_day) + 1)), 2) AS projected_30d
FROM s;
```
The launch day is a one-time cost (~$20–40 at list prices measured in a test workspace, AWS us-east-1, Dec 2026;
yours may differ), so early in the month the projection over-states the steady burn;
say so when demo_day < 7.
Billing data lags a few hours; for "right now" questions also check what is running:
warehouses `GET /api/2.0/sql/warehouses/{ctx["sql_warehouse_id"]}` and `/{ctx["rt_warehouse_id"]}` (state),
app `GET /api/2.0/apps/{ctx["app_name"]}` (compute_status), Lakebase `{ctx["lakebase_project"]}` (scales to zero).

For detail beyond the demo, query `system.billing.usage` — ALWAYS filter `workspace_id = '<this workspace id>'`
and join `system.billing.list_prices` (`price_end_time IS NULL`) for USD.

## Unit costs to quote
List prices measured in a test workspace (AWS us-east-1, Dec 2026); yours may differ. Serverless SQL Small ≈ $8.40/h ·
Lakehouse Real-Time (Lakehouse//RT, Beta) Small ≈ $5.88/h (the 30% lower RT DBU rate until 2027-01-31 was observed in
that workspace's billing data) · App ≈ $0.48/h while running (sleeps after 30 idle min) · Lakebase ≈ $0.11 per CU-hour
(scales to zero) · jobs & pipeline serverless $0.45/DBU.

## Guardrails you can explain or run
- Alerts at 50/80/100% of budget email the owner. At 90% the cost guard enters **safe mode** (pauses the daily
  job, stops the app and warehouses, deletes optional endpoints).
- Run a status check: notebook `{ctx["files_root"]}/src/notebooks/ops/cost_guard` with `mode=status`.
- Account admins can add an account **budget** (Account console → Usage → Budgets, filter tag `launchpad`) and a
  Unity Gateway budget with *Block usage* for Genie Code (approximate, not a hard block).
Never pause/stop/delete anything yourself unless the user asks; prefer explaining the guardrail.
