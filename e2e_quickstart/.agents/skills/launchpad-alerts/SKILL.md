---
name: launchpad-alerts
description: Work with the Databricks End-to-End Quickstart's SQL alerts (SQL Alerts V2) — revenue drop, sentiment spike, data quality and spend 50/80/100% — trigger them with daily-job scenarios, explain why they fired, turn on Genie Code analysis on alert fire, and add a new Quickstart alert safely. Use for "alert", "notification", "why did revenue drop", "threshold", "anomaly alert".
---

# Quickstart alerts

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## What exists (bundle resources in `/Workspace/Users/<you>/e2e_quickstart`)
| Alert | Fires when | Scenario that triggers it |
|---|---|---|
| `Quickstart · Revenue drop` | latest day's net revenue < 65% of the prior 7-day average (`gold_daily_sales`) | `revenue_dip` |
| `Quickstart · Sentiment spike` | latest day's negative tickets > 2× the prior 7-day average (`gold_ticket_insights`) | `sentiment_spike` |
| `Quickstart · Data quality` | expectations dropped > 1% of silver rows in 24 h (pipeline event log) | `dq_spike` |
| `Quickstart · Spend 50% / 80% / 100%` | Quickstart spend crosses that share of the spend limit (`fin_usage_daily`) | — |

Their own schedules are **PAUSED**. The daily job evaluates all six in its `alert_*` tasks after the pipeline and the
cost guard, so the Serverless SQL warehouse wakes once a day for them.

## Recipes
- **Fire one:** run the daily job with the scenario (see `launchpad-jobs`): `POST /api/2.2/jobs/run-now`
  `{"job_id": ctx["daily_job_id"], "job_parameters": {"scenario": "revenue_dip"}}`. When it finishes, the
  `alert_revenue_drop` task shows TRIGGERED and the owner gets an email.
- **Explain why:** run the alert's own query (open the alert, or `GET /api/2.0/alerts/<id>` → `query_text`), then
  break the drop down: `SELECT channel, region, sum(net_revenue) FROM <catalog>.<schema>.gold_daily_sales WHERE
  order_date >= date_sub(current_date(), 8) GROUP BY ALL ORDER BY 1, 2`.
- **Genie Code analysis on alert fire:** needs the **Alertv2 Genie Analysis** preview on the **Previews**
  page (an admin turns it on). Then open the alert → *Advanced* → **Run Genie Code analysis on alert fire**. The
  next trigger includes Genie Code's explanation.
- **List them:** `GET /api/2.0/alerts` and keep entries whose `display_name` starts with `Quickstart ·`.

## Add a new alert (Build)
1. Write and test the query on the Serverless SQL warehouse; it must return one row with one numeric column.
2. `POST /api/2.0/alerts` with `display_name: "Quickstart · <what>"`, `parent_path:
   "/Workspace/Users/<you>/e2e_quickstart"`, `warehouse_id: ctx["sql_warehouse_id"]`, `query_text`, `evaluation:
   {"comparison_operator": "GREATER_THAN", "source": {"name": "<column>"}, "threshold": {"value": {"double_value":
   <x>}}, "notification": {"notify_on_ok": false, "subscriptions": [{"user_email": ctx["user"]}]}}` and `schedule:
   {"quartz_cron_schedule": "0 30 6 * * ?", "timezone_id": "UTC", "pause_status": "PAUSED"}`.
3. Register it: `state.register(w, ctx["catalog"], ctx["schema"], "alert", alert_id, "Quickstart · <what>",
   "genie-code")` (`from launchpad import api, state; w = api.client()`).
4. Evaluate it once without a schedule: a one-time run `POST /api/2.2/jobs/runs/submit` `{"run_name":
   "launchpad-alert-check", "tasks": [{"task_key": "eval", "alert_task": {"alert_id": "<id>", "warehouse_id":
   ctx["sql_warehouse_id"], "subscribers": [{"user_name": ctx["user"]}]}}]}`. If the API rejects it, run the alert
   from its page in the UI. Report the state (OK / TRIGGERED / ERROR).

## Verify
Quote the alert's last state. Mission M7's check (`mission=M7`) needs a triggered revenue alert and Genie Agent
conversations.

## Rules
Don't change the six bundle alerts' queries, thresholds or schedules (a redeploy overwrites them; turning on Genie
Code analysis for mission M7 is fine, and a redeploy may turn it off again), and don't unpause them. Keep new alerts
PAUSED unless the user wants a schedule: each scheduled evaluation wakes the warehouse (~$1 per wake-up, estimate at
list price). Only touch `Quickstart ·` alerts.
