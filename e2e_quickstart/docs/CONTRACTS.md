# Databricks End-to-End Quickstart: developer reference

This is the developer reference for the Quickstart's names, tags, bundle variables, job parameters, state file, data
contract and conventions. If you change one of these, change it here first.

## 1. Names

| Thing | Name / pattern |
|---|---|
| Bundle | `e2e_quickstart` (equals the folder name) |
| Bundle resource names | `[e2e_quickstart] <name>` (`presets.name_prefix`). Apps, volumes and Lakebase projects get no prefix. The sections below use the short names. |
| UC schema | `${var.catalog}.e2e_quickstart_launchpad` (fixed name, not a variable) |
| Volumes | `landing` (raw files), `reports` (generated reports), `state` (state file, app heartbeat) |
| Serverless SQL warehouse | `Quickstart Serverless SQL` (resource key `sql`) |
| Lakehouse Real-Time (Lakehouse//RT) warehouse | `Quickstart Lakehouse RT` (resource key `rt`) |
| Pipeline | `launchpad-medallion` (resource key `medallion`) |
| Jobs | `launchpad-00-setup` (`setup`, run by the deploy), `launchpad-01-launch` (`launch`), `launchpad-02-daily` (`daily`), `launchpad-03-warehouse-fit` (`warehouse_fit`), `launchpad-04-evening-guard` (`evening_guard`), `launchpad-05-pulse` (`pulse`; hourly in store hours, steady pace only) |
| Lakebase Autoscaling project | `e2e-quickstart-db` (`${var.lakebase_project}`), branch `production`, endpoint `primary`, Postgres database `databricks_postgres` (the project's built-in default DB; resource path `projects/<p>/branches/production/databases/databricks-postgres`) |
| App | `e2e-quickstart-ops` (`${var.app_name}`) |
| Dashboards | `Quickstart · Executive Overview` (bundle key `executive_dashboard`), `Quickstart · FinOps & Spend` (`finops_dashboard`), `Quickstart · Warehouse Fit` (`warehouse_fit_dashboard`) — bundle resource keys must be unique across ALL resource types |
| Genie Agent | `Quickstart · Lakeshore Analyst`: bundle resource `genie_spaces.lakeshore_analyst` (`resources/genie.yml`, generated from `src/genie/lakeshore_analyst.json` by `scripts/build_genie_resource.py`), created by the deploy after the setup run, because Genie needs its tables to exist |
| Alerts | `Quickstart · <what>` e.g. `Quickstart · Revenue drop`, `Quickstart · Spend 80%` |
| Workspace folder for UI objects | `/Workspace/Users/<me>/e2e_quickstart` (dashboards, alerts, Genie Agent parent) |
| Genie Code skills | `launchpad-*` in `.agents/skills/`, loaded by Genie Code straight from the Git folder (nothing installed; §11) |
| Anything a mission/Genie Code creates | MUST start with `launchpad` or `Quickstart` and carry the tags below |
| One copy per workspace | The names are fixed, with no `instance` or `schema` variable. A second deploy into the same workspace fails on the existing schema. Discovery uses ids from the state file / bundle references, never names alone. |

## 2. Tags

Every taggable resource carries:
- `launchpad` = `${var.demo_id}` (default `e2e_quickstart`)
- `launchpad_module` = one of `foundation, ingest, pipeline, jobs, warehousing, realtime, lakebase, app, ai, genie, finops, fit, optional`

Formats: jobs/pipelines `tags: {launchpad: ..., launchpad_module: ...}`; SQL warehouses
`tags: {custom_tags: [{key, value}]}`; Lakebase projects `custom_tags: [{key, value}]`; serving / vector search
endpoints `tags`/`custom_tags`. Apps and dashboards have no tags → attributed via `usage_metadata` + state registry.

## 3. Bundle variables

| Variable | Default | Notes |
|---|---|---|
| `catalog` | `workspace` | existing UC catalog with a real storage root (NOT Default Storage — Lakehouse//RT can't read it) |
| `demo_id` | `e2e_quickstart` | tag value; keep ≤ 20 chars, `[a-z0-9_-]` |
| `notification_email` | the deploying user (`${workspace.current_user.userName}`) | alerts + cost guard notifications |
| `budget_usd` | `1000` | |
| `sql_warehouse_size` | `Small` | |
| `rt_warehouse_size` | `Small` | |
| `sql_auto_stop_mins` | `5` | |
| `rt_auto_stop_mins` | `5` | |
| `daily_cron` | `0 0 6 * * ?` | Quartz |
| `timezone` | `UTC` | |
| `history_days` | `90` | synthetic backfill |
| `scale` | `1.0` | multiplies synthetic volumes |
| `data_mode` | `synthetic` | `synthetic` or `byod` |
| `chat_model` | `databricks-claude-sonnet-5-5` | app assistant |
| `fast_model` | `databricks-claude-haiku-5-5` | cheap/fast tasks |
| `app_name` | `e2e-quickstart-ops` | |
| `lakebase_project` | `e2e-quickstart-db` | |
| `app_idle_stop_minutes` | `30` | app self-sleep |
| `ai_backfill_days` | `7` | days of existing tickets the launch enriches with AI Functions (one batch, about $25–30 at list price; estimates at list price, your prices may differ); 0 skips |

## 4. Job parameters (every job declares these job-level parameters)

`catalog, schema, demo_id, files_root, sql_warehouse_id, rt_warehouse_id, pipeline_id, lakebase_project,
app_name, budget_usd, notification_email, data_mode, history_days, scale, chat_model, fast_model`

- `files_root` = `${workspace.file_path}` (bundle-synced repo root). Notebooks do
  `sys.path.insert(0, f"{files_root}/src")` then `from launchpad.config import LaunchpadConfig`.
- Notebooks read them with `dbutils.widgets.get(name)` (declare widgets with defaults so notebooks also run interactively).
- Jobs run on serverless with `performance_target: STANDARD` unless latency matters, and an environment spec
  `environment_version: "4"` with dependencies `databricks-sdk==0.174.0` (+ `psycopg[binary]==3.2.*` where needed).

## 5. State file

Path: `/Volumes/<catalog>/<schema>/state/launchpad_state.json`, read/written ONLY through `launchpad.state`.

```json
{
  "version": 1,
  "demo_id": "e2e_quickstart",
  "catalog": "c", "schema": "e2e_quickstart_launchpad",
  "workspace_host": "https://...", "workspace_id": "123",
  "owner": "user@example.com",
  "created_at": "ISO-8601", "updated_at": "ISO-8601",
  "config": {"budget_usd": 1000, "notification_email": "...", "data_mode": "synthetic", "history_days": 90,
             "scale": 1.0, "chat_model": "...", "fast_model": "..."},
  "resources": {
    "sql_warehouse_id": "...", "rt_warehouse_id": "...", "pipeline_id": "...",
    "jobs": {"launch": 0, "daily": 0, "warehouse_fit": 0, "evening_guard": 0, "pulse": 0},
    "dashboards": {"executive": "...", "finops": "...", "warehouse_fit": "..."},
    "genie_space_id": "...",
    "app": {"name": "...", "url": "...", "sp_client_id": "..."},
    "lakebase": {"project": "...", "branch": "production", "endpoint": "primary", "database": "databricks_postgres", "host": "..."}
  },
  "registry": [{"type": "genie_space|synced_table|metric_view|vector_search_endpoint|...", "id": "...", "name": "...",
                "created_by": "launch|mission:M16|genie-code", "created_at": "ISO-8601"}],
  "settings_changes": [{"setting": "name", "before": {}, "after": {}, "changed_at": "ISO-8601"}],
  "missions": {"M0": {"status": "done|pending|failed", "verified_at": "ISO-8601", "detail": "..."}},
  "chapters": {"1": {"status": "running|done|failed", "run_id": 0, "tasks": ["..."], "started_at": "ISO-8601",
                     "finished_at": "ISO-8601", "done_at": "ISO-8601", "checks": [], "failed_tasks": []}},
  "launch_complete_at": "ISO-8601 | null",
  "pace": {"mode": "lean|steady", "timezone": "UTC", "start_hour": 8, "end_hour": 18, "briefing_hour": 8,
           "set_at": "ISO-8601", "set_by": "user@example.com | cost guard", "reason": "..."}
}
```
Rules: anything created outside the bundle MUST be appended to `registry`; any workspace setting changed MUST be
recorded in `settings_changes` (teardown restores `before`). `launch_complete_at` is set the first time M0 passes and
never unset; `state.launch_complete()` (it, or M0 `done` on older deployments) opens the daily job's gate (§12).
`pace` is absent until someone picks one (absent = lean); only `src/launchpad/pace.py` (`set_pace`) and the cost
guard's safe mode write it (§13). `populate_state` never touches it, so re-running chapter 1 keeps the pace.

## 6. Data contract

### 6.1 Landing files — `/Volumes/<c>/<s>/landing/<entity>/<YYYY-MM-DD>/part-*.{json|csv}`
A `_SUCCESS` marker per entity/day makes generation idempotent. JSON = JSON Lines. Timestamps ISO-8601 UTC strings.

**customers** (json): `customer_id STRING ("C0000001")`, `first_name`, `last_name`, `email` (PII, ~0.3% invalid),
`phone` (PII), `street` (PII), `city`, `state` (US 2-letter), `postal_code`, `region` (`West|Mountain|Midwest|South|Northeast`),
`segment` (`Outdoor Enthusiast|Weekend Explorer|Urban Commuter|Bargain Hunter|Premium Adventurer`),
`loyalty_tier` (`none|silver|gold|platinum`), `signup_ts`, `marketing_opt_in BOOLEAN`, `updated_at`, `op` (`UPSERT|DELETE`).

**products** (csv, header): `product_id ("P00001")`, `sku`, `product_name`, `category`
(`Camping|Hiking|Climbing|Water Sports|Winter Sports|Cycling|Apparel|Footwear|Accessories`), `subcategory`, `brand`,
`unit_price`, `unit_cost`, `launch_date`, `is_active`, `updated_at`.

**stores** (csv, header): `store_id ("S001"; "S000" = online)`, `store_name`, `store_type` (`flagship|standard|outlet|online`),
`city`, `state`, `region`, `latitude`, `longitude`, `open_date`, `updated_at`.

**orders** (json): `order_id ("O0000000001")`, `customer_id` (~0.2% null), `store_id`, `channel` (`web|app|store`),
`order_ts`, `status` (`placed|shipped|delivered|returned|cancelled`), `payment_method` (`card|paypal|apple_pay|gift_card`),
`currency` ("USD"), `shipping_amount`, `discount_amount`,
`items ARRAY<STRUCT<line_no INT, product_id STRING, quantity INT, unit_price DOUBLE, discount_pct DOUBLE>>` (~0.2% quantity ≤ 0),
`updated_at`. Status changes re-emit the full order with a later `updated_at` (CDC style).

**clickstream** (json): `event_id`, `session_id`, `customer_id` (nullable), `event_ts`,
`event_type` (`page_view|search|product_view|add_to_cart|checkout_start|purchase`), `page`, `product_id` (nullable),
`search_term` (nullable), `device` (`mobile|desktop|tablet`), `channel` (`web|app`),
`referrer` (`direct|search|social|email|ads`), `order_id` (nullable).

**tickets** (json): `ticket_id ("T00000001")`, `customer_id`, `order_id` (nullable), `created_ts`, `channel` (`email|chat|phone`),
`priority` (`low|medium|high|urgent`), `subject`, `body`, `label_category`
(`shipping|returns|product_quality|sizing|billing|account|other`), `label_sentiment` (`positive|neutral|negative`).
`label_*` are ground truth used to evaluate AI Functions.

### 6.2 Tables in `<c>.<s>` (pipeline-owned unless noted)

Bronze (streaming tables, raw columns + `_source_file`, `_ingested_at`, `_rescued_data`):
`bronze_customers, bronze_products, bronze_stores, bronze_orders, bronze_clickstream, bronze_tickets`.
`bronze_app_events` is a **regular managed Delta table owned by the launch job** (Zerobus target):
`event_id STRING, event_ts TIMESTAMP, event_type STRING, customer_id STRING, product_id STRING, quantity INT, amount DOUBLE, source STRING`.
`lb_app_orders` is a **regular managed Delta table owned by the daily job** (snapshot of Lakebase `app_orders`).

Silver:
- `silver_customers` (SCD1 AUTO CDC on `customer_id` by `updated_at`, deletes when `op='DELETE'`): customer columns +
  `full_name`, `signup_date DATE`, `is_valid_email BOOLEAN`.
- `silver_products`, `silver_stores` (SCD1).
- `silver_orders` (SCD1 on `order_id` by `updated_at`): `order_id, customer_id, store_id, channel, order_ts, order_date,
  status, payment_method, shipping_amount, discount_amount, item_count, units, gross_amount, net_amount, updated_at`.
- `silver_order_items` (SCD1 on `order_id, line_no`): `order_id, line_no, product_id, quantity, unit_price, discount_pct,
  line_amount, order_ts, order_date, channel, store_id, customer_id, status, updated_at`.
- `silver_clickstream`: typed clickstream + `event_date DATE`.
- `silver_tickets`: typed tickets + `created_date DATE`, `ai_sentiment STRING`, `ai_category STRING` (AI Functions, each ticket enriched once).
- `silver_app_orders`: from `lb_app_orders`.

Gold (materialized views):
- `gold_sales_lines` — denormalized line grain: `order_id, line_no, order_date, order_month, channel, region, segment,
  loyalty_tier, category, subcategory, brand, product_id, product_name, store_id, store_name, quantity, net_amount, cost_amount, status`.
- `gold_daily_sales` — `order_date, channel, region, category, orders, units, net_revenue, cogs, gross_margin`.
- `gold_customer_360` — `customer_id (PK), full_name, email_masked (e.g. `jo***@example.com`, computed in the MV — no raw PII so it stays syncable to Lakebase and RT-readable), city, state, region, segment, loyalty_tier, signup_date,
  orders_count, lifetime_value, avg_order_value, first_order_date, last_order_date, days_since_last_order, returns_count,
  tickets_count, negative_tickets_90d, last_ticket_sentiment, sessions_30d, favorite_category, churn_risk (low|medium|high), refreshed_at`.
- `gold_product_performance` — `product_id, product_name, category, brand, unit_price, units_30d, revenue_30d, views_30d,
  add_to_cart_30d, purchases_30d, view_to_purchase_rate, return_rate_90d`.
- `gold_funnel_daily` — `event_date, channel, device, sessions, product_views, add_to_carts, checkouts, purchases,
  cart_rate, checkout_rate, purchase_rate`.
- `gold_ticket_insights` — `created_date, ai_category, ai_sentiment, channel, priority, tickets, label_category_match_rate`.
- `gold_store_daily` — `order_date, store_id, store_name, store_type, region, orders, net_revenue`.

Created by the deploy-time setup job and again by the launch job (not the pipeline): metric view `mv_lakeshore_sales` (source `gold_sales_lines`; measures
Revenue, Units, Orders, AOV, Margin, Margin %), UC column masks on raw PII in `silver_customers` (email, phone, street;
unmasked only for members of account group `launchpad_pii_readers`), grants.

Ops/FinOps/Fit tables (regular Delta, owned by their jobs): `ops_daily_brief`, `genie_briefings` (steady pace's morning
briefing: `briefing_date, briefed_at, position, question, answer, status, generated_sql, conversation_id, message_id`),
`fin_usage_daily`, `fin_spend_limit`,
`fin_guard_events`, `fit_runs`, `fit_results`, `fit_recommendations`, `fit_history_patterns`,
`fit_engine_stats(run_id, engine, metric, value, unit, detail)` (QPS, p50/p95/p99 under concurrency, cold start).
`fit_results.query_id` = archetype name (synthetic) or `h_<fingerprint8>` (history); warm-up runs are excluded.

`fin_spend_limit` holds the spend limit: exactly one row, columns `budget_usd DOUBLE` (the spend limit, the
`budget_usd` variable), `demo_days INT` (30) and `updated_at TIMESTAMP`. The FinOps refresh in
`src/launchpad/finops/writers.py` rewrites it with INSERT OVERWRITE, wherever the cost guard and launch refresh FinOps.
The FinOps dashboard's `kpi` reads `SELECT max(budget_usd) AS budget_usd FROM fin_spend_limit`.

### 6.3 Lakebase (`e2e-quickstart-db`, database `databricks_postgres`)
- Postgres default schema `public` (app-owned OLTP, unqualified names): `app_orders(order_id UUID PK, customer_id TEXT, product_id TEXT, store_id TEXT,
  quantity INT, amount NUMERIC(12,2), status TEXT, created_at TIMESTAMPTZ)`, `inventory(store_id TEXT, product_id TEXT,
  on_hand INT, reserved INT, updated_at TIMESTAMPTZ, PK(store_id, product_id))`. There is no `CREATE SCHEMA` for them.
  The launch job's lakebase_setup creates them as the project owner, and the app role gets DML grants on these two tables only.
- Synced table (snapshot mode, refreshed by the daily job): `gold_customer_360` → Postgres. The exact Postgres
  schema/table name is recorded in state (`registry` entry of type `synced_table`).

## 7. App environment (`e2e-quickstart-ops`)

`LP_CATALOG, LP_SCHEMA, LP_DEMO_ID, LP_SQL_WAREHOUSE_ID, LP_RT_WAREHOUSE_ID, LP_EXEC_DASHBOARD_ID, LP_FINOPS_DASHBOARD_ID,
LP_FIT_DASHBOARD_ID, LP_FIT_JOB_ID, LP_DAILY_JOB_ID, LP_PIPELINE_ID, LP_LAKEBASE_PROJECT, LP_LAKEBASE_DATABASE,
LP_CHAT_MODEL, LP_FAST_MODEL, LP_BUDGET_USD, LP_IDLE_STOP_MINUTES, LP_STATE_PATH` + Lakebase vars injected by the
`postgres` app resource (`PGHOST, PGPORT, PGDATABASE, PGUSER`) + `ENDPOINT_NAME`.
Runtime-only values (Genie Agent id, synced table name) are read from the state file.

## 8. Python conventions
- Python 3.12, `uv`. Package code in `src/launchpad` must import without Spark; Spark code lives in notebooks or
  `launchpad/datagen/spark_*.py`.
- Job tasks pin their serverless environment (§4), but START_HERE and TEARDOWN are source-format notebooks, which can't:
  they run on the workspace's default serverless environment. So the package stays Python 3.10-compatible.
- Preview/unstable APIs go through `launchpad.api.call(w, method, path, body)` (REST via `w.api_client.do`).
- SQL from Python goes through `launchpad.api.run_sql(w, warehouse_id, sql, ...)` (Statement Execution API).
- Logging: `launchpad.log.step/ok/warn/fail`.
- Destructive operations: dry-run by default, require tag/prefix match AND (state registry OR bundle ownership).

## 9. Bundle files and shared snippets

| File | Contains |
|---|---|
| `databricks.yml` | bundle, variables, targets, include `resources/*.yml` |
| `resources/foundation.yml` | schema, volumes |
| `resources/warehouses.yml` | `sql`, `rt` warehouses |
| `resources/lakebase.yml` | postgres project/branch/endpoint/database |
| `resources/jobs.yml` | `setup`, `launch`, `daily`, `evening_guard`, `pulse` jobs |
| `resources/pulse.yml` | steady pace's alerts: `live_orders`, `genie_briefing` (evaluated by the `pulse` job) |
| `resources/pipeline.yml` | `medallion` pipeline |
| `resources/app.yml` | `ops` app |
| `resources/fit.yml` | `warehouse_fit` job + `warehouse_fit` dashboard |
| `resources/finops.yml` | `finops` dashboard + spend alerts |
| `resources/bi.yml` | `executive` dashboard + business alerts |

Resource references available everywhere: `${resources.sql_warehouses.sql.id}`, `${resources.sql_warehouses.rt.id}`,
`${resources.pipelines.medallion.id}`, `${resources.jobs.<key>.id}`, `${resources.dashboards.<key>_dashboard.id}` (dashboard keys: executive_dashboard, finops_dashboard, warehouse_fit_dashboard),
`${workspace.file_path}` (synced repo root), `${workspace.current_user.userName}`.
UI objects (dashboards, alerts) use `parent_path: /Workspace/Users/${workspace.current_user.userName}/e2e_quickstart`.

Every job MUST declare this parameter block and environment (copy verbatim):
```yaml
      parameters:
        - {name: catalog, default: "${var.catalog}"}
        - {name: schema, default: "${resources.schemas.launchpad.name}"}
        - {name: demo_id, default: "${var.demo_id}"}
        - {name: files_root, default: "${workspace.file_path}"}
        - {name: sql_warehouse_id, default: "${resources.sql_warehouses.sql.id}"}
        - {name: rt_warehouse_id, default: "${resources.sql_warehouses.rt.id}"}
        - {name: pipeline_id, default: "${resources.pipelines.medallion.id}"}
        - {name: lakebase_project, default: "${var.lakebase_project}"}
        - {name: app_name, default: "${var.app_name}"}
        - {name: budget_usd, default: "${var.budget_usd}"}
        - {name: notification_email, default: "${var.notification_email}"}
        - {name: data_mode, default: "${var.data_mode}"}
        - {name: history_days, default: "${var.history_days}"}
        - {name: scale, default: "${var.scale}"}
        - {name: chat_model, default: "${var.chat_model}"}
        - {name: fast_model, default: "${var.fast_model}"}
      environments:
        - environment_key: lp
          spec:
            environment_version: "4"
            dependencies: ["databricks-sdk==0.174.0", "psycopg[binary]>=3.2,<3.3"]
      tags: {launchpad: "${var.demo_id}", launchpad_module: <module>}
```
Notebook tasks use `environment_key: lp`.
Notebook boilerplate (first code cell of EVERY notebook under `src/notebooks/`, copy verbatim):
```python
# Databricks notebook source
import sys

def _lp_files_root():
    try:
        v = dbutils.widgets.get("files_root")
        if v:
            return v
    except Exception:
        pass
    p = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    root = p.split("/src/notebooks/")[0]
    return root if root.startswith("/Workspace") else "/Workspace" + root

sys.path.insert(0, f"{_lp_files_root()}/src")
from launchpad.config import LaunchpadConfig
from launchpad import api, state, log
cfg = LaunchpadConfig.from_widgets(dbutils)
w = api.client()
```
Notebooks are Databricks "source" format `.py` files (`# Databricks notebook source` header, cells separated by
`# COMMAND ----------`, markdown cells as `# MAGIC %md`). Extra widgets beyond JOB_PARAMETERS are read with
`dbutils.widgets.get` after `dbutils.widgets.text(name, default)`.

## 10. Known platform issues (keep in mind when adding resources)
- Alerts v2: a `display` label on `evaluation.source` makes job `alert_task` evaluation fail with "Incompatible type in
  alert evaluation" — use `name` (optionally `aggregation`) only.
- Alerts v2 `parent_path` must exist at create time → reference a dashboard's `parent_path` to order creation.
- Lakebase project `history_retention_duration` must be ≥ 172800s (2 days).
- Bundle resource keys must be unique across ALL resource types.
- A repo-root `.gitignore` `dist/` rule hides the app's prebuilt UI from bundle sync → root rules are anchored (`/dist/`)
  and `sync.include` lists `apps/ops-console/frontend/dist/**`.
- Lakebase branches get their own `primary` read-write endpoint automatically (project default settings).
- AI Functions on thousands of rows have a large fixed startup (~15 min); launch only enriches the last
  `ai_backfill_days` (7) of tickets; daily increments (~350 tickets) take a few minutes.
- The app must not create the `app_orders` and `inventory` Postgres tables (its service principal would own them); the
  launch job's lakebase_setup creates them as the project owner and lakebase_sync grants the app DML on those two.
- Dashboards edited in the UI block the next `bundle deploy` ("has been modified remotely"; the check compares
  versions, not content). Keep the edits: `bundle generate dashboard --resource <key> --force`, then deploy with
  `--force` (lossless). `deployer.deploy` turns this into `DashboardEditsError` and START_HERE explains the choices.
- `bundle generate` ignores `--var`; pass variables as `BUNDLE_VAR_<name>` environment variables.
- Serverless job tasks retry once automatically when no retry policy is set.
- With `run_if: ALL_DONE` leaf tasks (cost guard, spend alerts, mission tracker), a run whose data load failed ends
  `SUCCESS_WITH_FAILURES`; the data tasks therefore carry task-level `on_failure` emails.
- Genie only queries tables that are in the Genie Agent: an example SQL over any other table is silently ignored.
  `test_genie_example_sql_only_uses_tables_in_the_space` enforces it for the definition in the repo.
- Lakehouse//RT usage is billed under `billing_origin_product = LAKEHOUSE_REAL_TIME` (not `SQL`); attribution is by
  warehouse id, so both land in the right module.
- Apps: after `apps start`, compute is ACTIVE ~30 s before the app process serves requests (502 until then).
- Delta Sharing needs CREATE SHARE / CREATE RECIPIENT on the metastore (not granted on some shared metastores).

## 11. Genie Code skills and the deployment context
Genie Code loads the skills from a registered workspace folder (Customizations → Skills → Add from workspace folder →
`<git folder>/e2e_quickstart/.agents/skills`), so they can't carry values rendered at install time. Every skill
starts with this section, verbatim (`tests/unit/test_repo_consistency.py` checks it):

````
## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.
````

`context.find(w)` / `show(w)` return exactly these keys: `catalog, schema, demo_id, state_path, files_root,
quickstart_root, workspace_host, user, sql_warehouse_id, rt_warehouse_id, pipeline_id, setup_job_id, launch_job_id,
daily_job_id, fit_job_id, app_name, app_url, lakebase_project, genie_space_id, budget_usd, chat_model, fast_model, deployed, launch_complete,
chapters, missions`. Lookup order: the deployed launch job `[e2e_quickstart] launchpad-01-launch` (its parameter
defaults and its bootstrap task's base parameters), then the state file where it has a value. `quickstart_root` is the
folder the module was imported from (the Git folder); `files_root` is the bundle's deployed copy (what jobs and the
pipeline run). The module needs only the standard library and a databricks-sdk preinstalled on serverless (REST via
`api_client.do`). In skill text: `<catalog>`, `<schema>`, `ctx["key"]` in Python, `{ctx["key"]}` in SQL, paths and
prose; `launchpad.skills.render` fills them the same way for `tests/integration/validate_skills.py`.

## 12. The guided build (chapters)
`src/launchpad/chapters.py` splits the launch job into five chapters, each a task subset of
`launchpad-01-launch` (run-now `only`): 1 Land the data (`preflight`, `bootstrap`, `generate_history`) · 2 Build the
medallion (`pipeline_full_refresh`) · 3 Serve it (`provision`, `lakebase_setup`, `lakebase_sync`) · 4 Analyze (no
tasks: checks and a tour) · 5 Optimize and verify (`cost_snapshot`, `fit_baseline`, `verify`). Every launch task is in
exactly one chapter, and a chapter's upstream tasks are in it or an earlier one (unit-tested).
- `chapters.run(w, n, wait=True, rerun=False)` is what START_HERE's chapter cells, `launchpad chapter -p <profile> n`
  and the `launchpad-start` skill use. It refuses to run out of order, attaches to its own run if it's still going,
  evaluates a recorded run that finished unwatched, refuses while another launch run is active, then runs the
  chapter's checkpoint (chapter 5: all of M0, which sets `launch_complete_at`) and records `chapters.<n>`.
- After the whole launch job (Open in Databricks, `bundle run launch`), every chapter reports "already built".
- **Daily gate:** `launchpad-02-daily` starts with `launch_gate` (notebook `ops/gate.py`, never fails, task value
  `launched`) and the If/else task `launched`. Its data tasks hang off the `true` branch, so until the launch is
  complete they're Excluded (no failure emails, no daily data). `cost_guard` also depends on `launch_gate`, so it
  always runs; a second If/else, `alerts_ready` (after the cost guard), gates the three data alerts; the spend alerts
  always run; `track_missions` is excluded with the data tasks.

## 13. Pace (lean or steady)
`src/launchpad/pace.py`; user docs in docs/BUDGET.md "Pace". The state file's `pace` record is the only switch:
- **lean** (default, or no record): nothing below runs.
- **steady**: the app's watchdog never self-stops and `server/traffic.py` places ≈ 30 orders an hour in Lakebase
  during store hours (`start_hour`–`end_hour` inclusive, in `timezone`); the evening guard doesn't stop the app for
  being idle.
- **Pulse job** `launchpad-05-pulse`: deployed with schedule `0 30 8-18 * * ?` PAUSED. `set_pace` rewrites the
  schedule (cron from the store hours, the pace's time zone, UNPAUSED for steady / PAUSED for lean); the daily gate
  and the lean pulse gate re-apply it (`pace.reconcile`), because a redeploy restores the bundle's PAUSED schedule.
  Tasks: `pulse_gate` (`ops/gate.py` with `job=pulse`, never fails; task values `steady`, `pipeline_idle`,
  `briefing_due`; starts the app if it's stopped) → `steady` → `lakebase_export` → `pipeline_refresh` (skipped while
  another update runs) and `alert_live_orders`; `briefing_due` → `genie_briefing` (`ops/genie_briefing.py`, questions
  in `src/genie/briefing.json`, one Genie conversation, rows in `genie_briefings`) → `alert_genie_briefing` (emails
  `{{QUERY_RESULT_TABLE}}`). The job references no Genie Agent id (the briefing reads it from the state file):
  a reference would make a cycle with the deploy-time setup run.
- **Safe mode** (≥ 90%) adds `set_pace_lean`: the record becomes lean (`set_by: cost guard`) and the pulse pauses.

## 14. Architecture and components

```mermaid
flowchart LR
  subgraph Sources
    GEN[Synthetic generator job] -->|JSON/CSV files| VOL[(UC Volume landing/)]
    APP[Ops Console App] -->|OLTP writes| LB[(Lakebase Postgres<br/>app_orders, inventory)]
    APP -->|Zerobus Ingest| ZB[(bronze_app_events)]
  end
  subgraph Lakeflow
    VOL --> SDP[SDP pipeline<br/>bronze→silver→gold<br/>expectations + AI Functions]
    ZB --> SDP
    LB -->|UC-registered catalog / snapshot| SDP
  end
  SDP --> GOLD[(gold_* MVs + metric view)]
  GOLD -->|synced table| LB
  GOLD --> SQL[Serverless SQL warehouse]
  GOLD --> RT[Lakehouse//RT warehouse]
  SQL --> DASH[AI/BI dashboards] --> APP
  SQL --> GENIE[Genie Agent] --> APP
  SQL --> ALERTS[SQL alerts → Genie Code analysis]
  RT --> APP
  FM[FMAPI via Unity Gateway] --> APP
  FM --> SDP
  SYS[(system.billing / query.history)] --> FIN[FinOps dashboard + cost guard]
  SYS --> FIT[Warehouse Fit report]
  SQL --> FIT
  RT --> FIT
```

Components. Every one is tagged `launchpad=e2e_quickstart`. Bundle resources are named `[e2e_quickstart] …`; the table
shows them without the prefix.

| Component | Resource | Created by |
|---|---|---|
| Schema `<catalog>.e2e_quickstart_launchpad` + volumes `landing`, `reports`, `state` | UC | bundle |
| Serverless SQL warehouse `Quickstart Serverless SQL` (Small, auto-stop 5m, 1 cluster) | SQL | bundle |
| Lakehouse Real-Time warehouse `Quickstart Lakehouse RT` (Small, auto-stop 5m) | SQL | bundle |
| SDP pipeline `launchpad-medallion` (serverless, triggered) | Lakeflow | bundle |
| Jobs `launchpad-00-setup` (run during the deploy), `launchpad-01-launch`, `launchpad-02-daily`, `launchpad-03-warehouse-fit`, `launchpad-04-evening-guard`, `launchpad-05-pulse` (steady pace only) | Lakeflow Jobs | bundle |
| Lakebase Autoscaling project `e2e-quickstart-db` (0.5–2 CU, scale-to-zero 5m, purge on destroy) | Lakebase | bundle |
| Dashboards: Executive, FinOps, Warehouse Fit | AI/BI | bundle |
| SQL alerts: revenue drop, sentiment spike, data quality, spend 50/80/100%; live orders and Genie morning briefing (steady pace) | DBSQL | bundle |
| App `e2e-quickstart-ops` (FastAPI + React, MEDIUM, self-sleeps when idle; stays on with steady pace) | Apps | bundle |
| Genie Agent `Quickstart · Lakeshore Analyst`, in `/Users/<me>/e2e_quickstart` | Genie | bundle, after the deploy-time setup job built its tables |
| Synced table `gold_customer_360` → Lakebase | Lakebase | launch job (needs source) |
| Metric view `mv_lakeshore_sales`, column masks, grants | UC | setup job (metric view) and launch job |
| Genie Code skills | the Git folder's `.agents/skills` | nothing created: Genie Code loads the folder the user registers |
| Optional (M16): serving endpoint, registered model and MLflow experiment, Delta share and recipient | various | mission notebooks (time-boxed) |

Scale: the default data set has 100K customers, 2.5K products, 60 stores, about 1.2M orders (about 3M order lines), about
18M clickstream events and about 30K support tickets over 90 days of history, plus one new day of data per daily run.
`scale` (§3) multiplies these volumes.
