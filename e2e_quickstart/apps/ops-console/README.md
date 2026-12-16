# Launchpad Ops Console (`e2e-quickstart-ops`)

FastAPI backend + React (Vite, TypeScript, Tailwind) UI for **Lakeshore Outfitters · Launchpad Ops Console**.
The UI is prebuilt into `frontend/dist/` and committed, so Databricks Apps only runs Python
(`app.yaml` → `uvicorn app:app --port 8000`; there is deliberately no `package.json` at the app root).

| Page | What it shows | Engines it touches (only when the page is opened or a button is pressed) |
|---|---|---|
| Mission Control | launch status + mission checklist (state file), resource links, spend vs budget | Files API; Serverless SQL for `fin_usage_daily` (cached 30 min) |
| Executive dashboard | published AI/BI dashboards embedded (`/embed/dashboardsv3/<id>?o=<ws>`) + "Open in Databricks" | viewer's own identity |
| Latency Race | the same `gold_customer_360` point lookup on Lakebase Autoscaling (synced copy), Lakehouse Real-Time (Lakehouse//RT, Beta) and Serverless SQL (`/* launchpad:nocache <uuid> */`), 25-lookup p50/p95 | Lakebase, RT, Serverless SQL |
| Live Orders | one Postgres transaction per order (`app_orders` insert + `inventory` move), bounded traffic simulation, optional Zerobus event per order | Lakebase; RT for the product/store catalog (cached 60 min); Zerobus |
| Ask AI | FMAPI assistant with one guarded `run_sql` tool (read-only SELECT/WITH on `<c>.<s>`, ≤ 200 rows, 30 s) on RT; Genie Conversation API | AI Gateway / serving endpoint, RT, Genie |
| Warehouse Fit | latest `fit_runs` / `fit_recommendations`; "Run benchmark" → `jobs/run-now` | Serverless SQL (cached 10 min), Jobs API |

**Cost guardrails.** No background loop ever queries a warehouse or Lakebase. The app tracks the last real user
request (proxied requests carrying `X-Forwarded-Email`; never health checks or static assets) and stops itself
after `LP_IDLE_STOP_MINUTES` (default 30) with `POST /api/2.0/apps/<name>/stop` as its own service principal.
It writes `/Volumes/<c>/<s>/state/app_heartbeat.json` at startup and on activity (≤ 1/min) for the evening guard.

## Configuration (docs/CONTRACTS.md §7)

Injected by `resources/app.yml` (`config.env`). Every piece is optional at runtime; missing pieces degrade to a
clear message in the UI.

| Variable | Source |
|---|---|
| `LP_CATALOG`, `LP_SCHEMA`, `LP_DEMO_ID`, `LP_BUDGET_USD`, `LP_IDLE_STOP_MINUTES`, `LP_LAKEBASE_PROJECT`, `LP_LAKEBASE_DATABASE`, `LP_STATE_PATH` | bundle variables |
| `LP_SQL_WAREHOUSE_ID`, `LP_RT_WAREHOUSE_ID`, `LP_FIT_JOB_ID`, `LP_CHAT_MODEL`, `LP_FAST_MODEL`, `ENDPOINT_NAME` | `value_from` app resources |
| `LP_EXEC_DASHBOARD_ID`, `LP_FINOPS_DASHBOARD_ID`, `LP_FIT_DASHBOARD_ID`, `LP_DAILY_JOB_ID`, `LP_PIPELINE_ID` | bundle resource ids |
| `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGSSLMODE` | injected by the `postgres` app resource |
| Genie Agent id, synced table name | state file (`resources.genie_space_id`, registry entry `type: synced_table` → `pg_table`) |

Optional overrides: `LP_SYNCED_TABLE` (`schema.table` in Postgres), `LP_GENIE_SPACE_ID`, `LP_ZEROBUS=off`,
`LP_ZEROBUS_ENDPOINT`, `LP_LLM_ROUTE=auto|gateway|serving`, `LP_SELF_STOP=0`, `LP_HEARTBEAT=0`, `LP_MOCK=1`.

## Run locally

```bash
cd apps/ops-console
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# UI only, no workspace needed:
LP_MOCK=1 .venv/bin/uvicorn app:app --port 8000
# against a real deployment (your user identity; self-stop and heartbeat are off locally):
DATABRICKS_CONFIG_PROFILE=<profile> LP_CATALOG=<c> LP_SCHEMA=<s> LP_SQL_WAREHOUSE_ID=<id> LP_RT_WAREHOUSE_ID=<id> \
  LP_LAKEBASE_PROJECT=<project> .venv/bin/uvicorn app:app --port 8000
# frontend dev server with hot reload (proxies /api to :8000):
cd frontend && npm install && npm run dev
```

Rebuild the committed UI after any frontend change: `cd frontend && npm run build` (commits `frontend/dist`).

## Deploying with the bundle

* `resources/app.yml` sets `lifecycle.started: true`, so `databricks bundle deploy` uploads the code, creates a new app
  deployment with `config.env` and starts the app (verified with CLI 1.18; ~30 s for a redeploy, ~2.5 min from a
  stopped app). Without it the app stays STOPPED until `databricks bundle run ops`.
* **`frontend/dist` must be uploaded.** The CLI applies the repo-root `.gitignore` (`dist/`) and ignores the nested
  negation in this folder's `.gitignore`, so `databricks.yml` needs
  `sync: {include: ["apps/ops-console/frontend/dist/**"]}` (verified: with it `dist` uploads and `node_modules`
  stays excluded). Without it the app answers `/` with "Frontend not built" (the API still works).
* Starting a stopped app re-runs its last deployment automatically; a new `apps deploy` is rejected until that
  finishes ("active deployment in progress").

## Permissions the app service principal needs

`<sp>` = the app's `service_principal_client_id` (`databricks apps get <app> -o json`). Verified on the dev
deployment in a test workspace (2026-12-10).

**Granted automatically by the app resources in `resources/app.yml`:** `CAN_USE` on both warehouses, `CAN_QUERY` on
both serving endpoints, `CAN_MANAGE_RUN` on the Warehouse Fit job, a Postgres role `<sp>` with `CONNECT` + `CREATE`
on database `databricks_postgres` (no other Postgres privileges), and `READ_VOLUME` + `WRITE_VOLUME` on
`<c>.<s>.state` plus `USE_SCHEMA` on `<c>.<s>`. The AI Gateway (`system.ai.<model>`) needs no extra grant.

**Must be granted by the launch job** (after the app exists, and again if the app is re-created):

```sql
-- Unity Catalog (any SQL warehouse, as the deployer)
GRANT USE CATALOG ON CATALOG <c> TO `<sp>`;                          -- may already come from `account users`
GRANT USE SCHEMA, SELECT ON SCHEMA <c>.<s> TO `<sp>`;                 -- gold_*, fin_*, fit_* reads
GRANT MODIFY ON TABLE <c>.<s>.bronze_app_events TO `<sp>`;           -- Zerobus (SELECT comes from the schema grant)
```

```sql
-- Lakebase, database databricks_postgres, connected as the project owner (tables created by the launch job in schema public)
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE app_orders, inventory TO "<sp>";
GRANT USAGE ON SCHEMA <synced_pg_schema> TO "<sp>";
GRANT SELECT ON ALL TABLES IN SCHEMA <synced_pg_schema> TO "<sp>";
-- keep SELECT if a refresh re-creates the synced table:
ALTER DEFAULT PRIVILEGES FOR ROLE "<owner>" IN SCHEMA <synced_pg_schema> GRANT SELECT ON TABLES TO "<sp>";
```
The app does not create `app_orders` or `inventory`: the launch job creates them as the project owner, and the grant
above gives the app's role DML on just those two tables.

```text
Workspace permissions (REST):
PATCH /api/2.0/permissions/apps/<app>        {"access_control_list":[{"service_principal_name":"<sp>","permission_level":"CAN_MANAGE"}]}   # idle self-stop
PATCH /api/2.0/permissions/genie/<space_id>  {"access_control_list":[{"service_principal_name":"<sp>","permission_level":"CAN_RUN"}]}      # Ask Genie
```

What the app shows when a grant is missing: spend/Fit/race show the `INSUFFICIENT_PERMISSIONS` message, Live Orders
shows the exact Postgres `GRANT` to run, Zerobus shows `unavailable` with the token error
(`invalid_authorization_details`), and self-stop logs `self-stop forbidden ... CAN_MANAGE` and retries every 10 minutes.
