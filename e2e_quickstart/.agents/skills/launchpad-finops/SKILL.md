---
name: launchpad-finops
description: Answer cost and budget questions for Quickstart — spend to date by module/product, projection to day 30, what's running, guardrail status — and adjust guardrails safely, including the pace setting (lean or steady). Use for "how much have I spent", "budget", "spend limit", "cost", "DBUs", "what is running", "safe mode", "pace".
---

# Quickstart FinOps (mission M14)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Spend limit: **{ctx["budget_usd"]} USD** at list price. The daily cost guard writes Quickstart-attributed spend to
`<catalog>.<schema>.fin_usage_daily` (`usage_date, module, billing_origin_product, sku_name, dbus, usd,
attributed_by`), the spend limit to `fin_spend_limit`, and actions to `fin_guard_events`. `fin_usage_daily` holds ALL
usage in the workspace; **Quickstart spend is `attributed_by <> 'none'`** — always apply that filter unless the user
asks about the whole workspace. Dashboard:
**Quickstart · FinOps & Spend**.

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
× (30 − demo_day), where demo_day 1 is the launch day (`created_at` in the state file):
```sql
WITH d AS (SELECT usage_date, sum(usd) AS usd FROM <catalog>.<schema>.fin_usage_daily
           WHERE attributed_by <> 'none' GROUP BY ALL),
     s AS (SELECT min(usage_date) AS first_day, sum(usd) AS spent,
                  sum(CASE WHEN usage_date > date_sub(current_date(), 7) THEN usd ELSE 0 END) / 7 AS spend_rate_7d
           FROM d)
SELECT round(spent, 2) AS spend_to_date, round(spend_rate_7d, 2) AS usd_per_day,
       datediff(current_date(), first_day) + 1 AS demo_day,
       round(spent + spend_rate_7d * greatest(0, 30 - (datediff(current_date(), first_day) + 1)), 2) AS projected_30d
FROM s;
```
The launch day is a one-time cost (about $20–40 at list price, an estimate), so early in the month the projection
over-states the daily spend rate; say so when demo_day < 7.
Billing data lags a few hours; for "right now" questions also check what is running:
warehouses `GET /api/2.0/sql/warehouses/{ctx["sql_warehouse_id"]}` and `/{ctx["rt_warehouse_id"]}` (state),
app `GET /api/2.0/apps/{ctx["app_name"]}` (compute_status), Lakebase `{ctx["lakebase_project"]}` (scales to zero).

For detail beyond the Quickstart, query `system.billing.usage` — ALWAYS filter `workspace_id = '<this workspace id>'`
and join `system.billing.list_prices` (`price_end_time IS NULL`) for USD.

## Unit costs to quote
Estimates at list price; your prices may differ. List prices for AWS us-east-1, Enterprise tier.
- Serverless SQL Small ≈ $8.40/h.
- Lakehouse Real-Time (Lakehouse//RT) Small ≈ $8.40/h. RT is priced per DBU like Serverless SQL, at the same DBU/h
  for the same size (Small = 12 DBU/h). It costs less only when a workload needs less compute.
- App ≈ $0.48/h while running (sleeps after 30 idle min with lean pace; stays on with steady pace).
- Lakebase ≈ $0.11 per CU-hour while awake (scales to zero).
- Jobs and pipeline serverless ≈ $0.45/DBU.

## Guardrails you can explain or run
- Alerts at 50/80/100% of the spend limit email the owner. At 90% the cost guard enters **safe mode** (pauses the daily
  job, switches steady pace back to lean, stops the app and warehouses, deletes optional endpoints).
- Run a status check: notebook `{ctx["files_root"]}/src/notebooks/ops/cost_guard` with `mode=status`.
- Account admins can add an account **budget** (Account console → Usage → Budgets, filter tag `launchpad`) and a
  Unity Gateway budget with *Block usage* for Genie Code (approximate, not a hard block).
Never pause/stop/delete anything yourself unless the user asks; prefer explaining the guardrail.

## Pace: lean or steady
`from launchpad import pace; pace.status()` shows the pace, the pulse job's schedule and the 30-day estimate.
- **lean** (the default): the app sleeps when idle, and the platform runs once a day.
- **steady**: keeps the platform running like production between your sessions. The app stays on and takes store
  orders in store hours, the hourly pulse job (`launchpad-05-pulse`) moves them through the pipeline and checks the
  live-orders alert, and the Genie Agent emails a morning briefing (questions in `src/genie/briefing.json`).
  Steady pace uses about $25 a day at list price.

Change the pace only when the user asks, after showing the estimate:
`pace.set_pace(new_mode="steady", timezone="America/New_York", start_hour=8, end_hour=18)` or
`pace.set_pace(new_mode="lean")`. Steady needs the launch complete. A redeploy pauses the pulse; the daily job's
gate turns it back on. Details: `{ctx["quickstart_root"]}/docs/BUDGET.md`, "Pace".
