---
name: launchpad-jobs
description: Run, troubleshoot and extend the Databricks End-to-End Quickstart's Lakeflow Jobs — run the daily job with a scenario (outage, revenue_dip, dq_spike, sentiment_spike), Diagnose Error and Repair run, run a subset of tasks, add a task or a new job safely (triggers, Genie Code task). Use for "job", "run now", "repair", "Diagnose Error", "orchestration", "trigger", "scenario", "schedule".
---

# Launchpad jobs

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## The jobs (bundle resources, deployed as `[e2e_quickstart] <name>`)
| Job | id | Runs |
|---|---|---|
| `launchpad-00-setup` | `ctx["setup_job_id"]` | during deploy: preflight, today's data, one pipeline update |
| `launchpad-01-launch` | `ctx["launch_job_id"]` | once (or chapter by chapter): history, full refresh, Lakebase, provisioning, baseline |
| `launchpad-02-daily` | `ctx["daily_job_id"]` | 06:00 UTC: new day of data, pipeline, Lakebase sync, cost guard, 6 alerts, mission tracker |
| `launchpad-03-warehouse-fit` | `ctx["fit_job_id"]` | on demand (see `launchpad-warehouse-fit`) |
| `launchpad-04-evening-guard` | find by name | 22:00 UTC: evening cost guard |

## Recipes (REST through `launchpad.api.call(w, method, path, body)`; `w = launchpad.api.client()`)
- **Run with a scenario:** `POST /api/2.2/jobs/run-now` `{"job_id": <daily>, "job_parameters": {"scenario":
  "<normal|outage|revenue_dip|dq_spike|sentiment_spike>"}}`. The generator writes the scenario into the next day
  without data, so today's real data is never overwritten. Give the user the run link
  (`<workspace_host>/jobs/<job_id>/runs/<run_id>`).
- **Failure and repair (mission M4):** `scenario=outage` fails at `generate_increment` by design. Ask the user to open
  the failed task and click **Diagnose Error**; explain its finding. Then repair:
  `POST /api/2.2/jobs/runs/repair` `{"run_id": <run_id>, "rerun_all_failed_tasks": true, "job_parameters":
  {"scenario": "normal"}}`. Every task is idempotent.
- **Run a subset of tasks:** add `"only": ["alert_revenue_drop", "alert_sentiment_spike"]` to run-now (prefix a key
  with `+` to include its upstream tasks, suffix `+` for downstream).
- **Inspect runs:** `GET /api/2.2/jobs/runs/list?job_id=<id>&limit=5`, then `GET /api/2.2/jobs/runs/get?run_id=<id>`
  for task states and durations. Compare STANDARD (daily) and PERFORMANCE_OPTIMIZED (launch) start-up times.

## Add work safely
- **Never edit the bundle's jobs in the UI or API**: the next `bundle deploy` overwrites them. Exception: the Genie
  Code task of mission M11 (prompt P11), which a redeploy removes; say so.
- **A new job:** name `launchpad-<purpose>`, tags `{"launchpad": ctx["demo_id"], "launchpad_module": "jobs"}`,
  `performance_target: "STANDARD"`, serverless tasks (omit compute), schedules or triggers `PAUSED` unless the user
  asks otherwise, `email_notifications.on_failure: [ctx["user"]]`. Notebooks it runs go in
  `/Workspace/Users/<you>/e2e_quickstart/`. After `POST /api/2.2/jobs/create`, register it:
  ```python
  from launchpad import api, state; w = api.client()
  state.register(w, ctx["catalog"], ctx["schema"], "job", str(job_id), "launchpad-<purpose>", "genie-code")
  ```
- **Table update trigger:** `trigger: {"table_update": {"table_names": ["<catalog>.<schema>.gold_daily_sales"],
  "condition": "ANY_UPDATED"}, "pause_status": "PAUSED"}`. It fires after each pipeline update, so a dependent
  report runs only when data changed.
- **Control flow:** `condition_task` (if/else on a task value or parameter) and `for_each_task` (one iteration per
  region or channel) work in a new job; keep `concurrency` ≤ 2.

## Verify
Quote the run's final state and duration. M4's check: `src/notebooks/ops/verify` with `mission=M4`.

## Rules
Only touch Launchpad jobs (`launchpad-…`). Don't delete or pause the bundle's jobs unless the user asks (the cost
guard pauses them in safe mode). A daily run costs ~$1 (estimate at list price); a short new serverless job ~$0.25–1
per run; check spend with `launchpad-finops` before scheduling anything.
