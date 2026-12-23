---
name: launchpad-dashboard
description: Build or extend Quickstart AI/BI dashboards — add a page or widget to the Executive Overview, or create a new dashboard on the gold tables / metric view following Quickstart conventions. Use for "dashboard", "chart", "visualize", "add a widget".
---

# Quickstart dashboards (mission M6)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Bundle-managed dashboards (in `/Workspace/Users/<you>/e2e_quickstart`): **Quickstart · Executive Overview** (embedded in
the app), **Quickstart · FinOps & Spend**, **Quickstart · Warehouse Fit**. Data: `<catalog>.<schema>` gold
tables and the metric view `mv_lakeshore_sales` (prefer it for revenue/orders/AOV/margin).

## Steps
1. Write and TEST each dataset query on the Serverless SQL warehouse `{ctx["sql_warehouse_id"]}` first.
2. For a NEW dashboard: name it `Quickstart · <topic>`, save it in `/Workspace/Users/<you>/e2e_quickstart`, use the
   Serverless SQL warehouse. Use Genie Code in the dashboard editor ("Add a line chart of weekly revenue by
   channel from mv_lakeshore_sales") — then review every widget's query.
3. Pick the right visual: trends → line; category comparison → bar; KPI → counter; share → stacked bar
   (avoid pies with > 5 slices); funnel → funnel chart from `gold_funnel_daily`.
4. Publish with embedded credentials if others (or the app) will view it.
5. Editing a bundle-managed dashboard (the three above) in the UI works, and the edits stay. The next `bundle deploy`
   (e.g. re-running START_HERE) then stops with *dashboard has been modified remotely* instead of overwriting them.
   To keep the edits in the repo: `BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_notification_email=<email> databricks
   bundle generate dashboard --resource executive_dashboard --force`, commit `src/dashboards/`, then deploy with
   `--force` (START_HERE widget 7 = yes) — lossless, because the repo now holds the edited version. To avoid this
   entirely, build new pages in a new `Quickstart · <topic>` dashboard (that also completes mission M6).

## Guardrails
Dashboards run on Serverless SQL, or on Lakehouse Real-Time (Lakehouse//RT) for low-latency tiles on gold
tables (RT can't query system tables). Check Warehouse Fit for your query shapes. Don't schedule refreshes more often than daily (each refresh wakes the warehouse).
