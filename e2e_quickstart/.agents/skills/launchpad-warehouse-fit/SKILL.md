---
name: launchpad-warehouse-fit
description: Compare Lakehouse Real-Time (Lakehouse//RT, Beta) with Serverless SQL — run the Warehouse Fit benchmark on the demo data or analyze the user's real query history (read-only replay with a budget cap), then explain which query types belong on RT and whether their warehouse choice is already optimal. Use for "Lakehouse RT", "real-time warehouse", "which warehouse", "query latency", "warehouse fit".
---

# Warehouse Fit: Lakehouse//RT vs Serverless SQL (mission M8)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Job `launchpad-03-warehouse-fit` (id `{ctx["fit_job_id"]}`) benchmarks the same queries on
Serverless SQL `{ctx["sql_warehouse_id"]}` and Lakehouse//RT `{ctx["rt_warehouse_id"]}` (both size Small) and writes
`fit_runs`, `fit_results`, `fit_recommendations`, `fit_history_patterns` in `<catalog>.<schema>` plus an
HTML report under `/Volumes/<catalog>/<schema>/reports/warehouse_fit/`.

## Choose the mode
| User wants | job_parameters |
|---|---|
| See the difference on demo data (default, ~$1–3 at list prices measured in a test workspace; yours may differ) | `{"mode": "synthetic"}` |
| Analyze *their* workloads (last 14 days of `system.query.history`) | `{"mode": "history", "lookback_days": "14", "max_patterns": "20", "max_replay_usd": "10"}` |
| Static analysis only, no replay (free besides one query) | `{"mode": "history", "replay": "false"}` |
| Quick look on demo data (~5 min, what the launch ran) | `{"mode": "synthetic", "quick": "true"}` |

Other knobs: `max_patterns` (query patterns analyzed, default 25), `replays_per_pattern` (5), `concurrency` (8 parallel
clients for the concurrency test), `source_warehouse_ids` (comma-separated; default = every warehouse in the history).

## Steps
1. Confirm the mode and (for history) the replay budget with the user. Replays are read-only SELECTs, run as the
   user, skip anything > 60 s or > 5 GB, and stop at `max_replay_usd`.
2. Start the job: `POST /api/2.2/jobs/run-now` `{"job_id": {ctx["fit_job_id"]}, "job_parameters": {...}}` and give
   the user the run link. Wait for it to finish (synthetic ≈ 10 min, history depends on patterns).
3. Read the latest results:
   ```sql
   SELECT * FROM <catalog>.<schema>.fit_runs ORDER BY started_at DESC LIMIT 1;
   SELECT archetype, category, sql_p50_ms, rt_p50_ms, speedup_p50, recommendation, reason
   FROM <catalog>.<schema>.fit_recommendations
   WHERE run_id = (SELECT max_by(run_id, started_at) FROM <catalog>.<schema>.fit_runs)
   ORDER BY speedup_p50 DESC;
   ```
4. Explain the verdict in plain language:
   - **RT recommended**: selective, high-concurrency reads (point lookups, dashboard tiles, app/agent queries).
   - **Serverless SQL recommended**: big scans, wide shuffles/joins, heavy windows, writes/ETL, anything RT
     rejects (system tables, AI functions, external/default-storage tables, Genie Agent, SQL job tasks).
   - History mode with no RT-recommended pattern → "your warehouse selection is already optimized".
   - Lakehouse//RT is priced the same per DBU as Serverless SQL; savings come only from needing less compute.
     Talk about "spend that could move", never promise savings.
5. Point them to the dashboard **Launchpad · Warehouse Fit** and the HTML report.

## Guardrails
Never point the replay at warehouses or tables the user didn't approve. Don't change warehouse sizes. Both
warehouses are stopped by the job at the end; don't start them again without a reason.
