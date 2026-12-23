---
name: launchpad-app
description: Use, explain and safely extend the Databricks End-to-End Quickstart's Ops Console (a Databricks App, FastAPI + React) — Mission Control, embedded dashboard, Latency Race (Lakebase vs Lakehouse//RT vs Serverless SQL), Live Orders, Ask AI, Warehouse Fit — plus its logs, resources, permissions, sleep/start and cost. Use for "app", "Ops Console", "Databricks Apps", "latency race", "live orders", "app logs", "start the app".
---

# Quickstart Ops Console (Databricks App)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## What it is
App `ctx["app_name"]` at `ctx["app_url"]` (bundle resource, MEDIUM compute, ≈ $0.48/h while running, sleeps after
30 idle minutes). Source: `<quickstart>/apps/ops-console/` (`app.py`, `server/*.py`; the React UI is pre-built in
`frontend/dist`). It runs as its own service principal, with these app resources: the Serverless SQL and
Lakehouse//RT warehouses, the Lakebase database, the two model endpoints (chat and fast), the Warehouse Fit job and
the state volume.

| Page | Shows | Under the hood |
|---|---|---|
| Mission Control | missions, spend, links | state file + `fin_usage_daily` |
| Executive dashboard | the embedded **Quickstart · Executive Overview** | AI/BI dashboard embedding |
| Latency Race | the same customer lookup on Lakebase, Lakehouse//RT and Serverless SQL | `gold_customer_360` (Delta) vs its Lakebase synced table |
| Live Orders | place or simulate orders | Lakebase `app_orders`/`inventory` + one Zerobus Ingest event per order → `bronze_app_events` |
| Ask AI | chat with tool calls | Foundation Model APIs + SQL tools on Lakehouse//RT |
| Warehouse Fit | the latest benchmark, a Run button | `fit_*` tables + the Warehouse Fit job |

## Recipes
- **Status, start, stop:** `GET /api/2.0/apps/<app_name>` (`compute_status.state`, `app_status`);
  `POST /api/2.0/apps/<app_name>/start` or `/stop`. Start it only when the user is about to use it.
- **Logs:** the app's **Logs** page, `<app_url>/logz` in the browser, or `databricks apps logs <app_name>`.
  Logs aren't kept after the compute stops.
- **Prove a page worked** with data, not screenshots: Live Orders → `SELECT count(*) FROM
  <catalog>.<schema>.bronze_app_events WHERE event_ts > current_timestamp() - INTERVAL 1 HOUR`; Latency Race → p50
  per engine as the page reports it. Compare the three as the page shows them; the ranking depends on the lookup and
  warm-up.
- **Who can use it:** `GET /api/2.0/permissions/apps/<app_name>`; share with **CAN_USE** only when the user asks.

## Change it safely
- The app is a bundle resource: change code in the user's Git folder (`apps/ops-console/server/…`) and redeploy
  (START_HERE deploy step, or **Deploy** in the bundle editor). Backend-only changes need no frontend build; UI
  changes need `npm run build` in `frontend/` and committing `frontend/dist`.
- Don't add app resources with broader permissions than needed, and never put tokens in `app.yaml` or code.
- **A second, small app (Stretch):** name `launchpad-<name>`, source in `/Workspace/Users/<you>/e2e_quickstart/<name>/`
  (`app.py` + `requirements.txt`), `POST /api/2.0/apps` `{"name": "launchpad-<name>", "description": "Quickstart ·
  …"}` then `POST /api/2.0/apps/launchpad-<name>/deployments` `{"source_code_path": "<that folder>"}`. Register it:
  `state.register(w, ctx["catalog"], ctx["schema"], "app", "launchpad-<name>", "launchpad-<name>", "genie-code")`,
  and stop it when the user is done (it bills ≈ $0.48/h while running).

## Verify
Mission M10's check (`src/notebooks/ops/verify` with `mission=M10`) passes when the app wrote its heartbeat in the
last 7 days.

## Rules
Only touch `ctx["app_name"]` and `launchpad-…` apps. Never delete the bundle's app (TEARDOWN does). Stop any extra
app you started.
