---
name: launchpad-guide
description: Orientation for the Databricks End-to-End Quickstart (Lakeshore Outfitters sample retailer) — where every asset lives, naming/tag conventions, cost rules and how to verify missions. Use first whenever the user mentions Quickstart, Lakeshore, missions, or asks what was deployed.
---

# Quickstart guide

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

The Databricks End-to-End Quickstart is a 30-day tour of the platform (heads-up: it typically uses around $1,000 at
list price) on a fictional omni-channel retailer, **Lakeshore Outfitters** (web, app, 60 stores). Everything lives in schema `<catalog>.<schema>`.

## Where things are (this deployment)
| What | Where |
|---|---|
| State file (every resource id, missions, registry) | `{ctx["state_path"]}` |
| Deployed code (bundle files, read-only copy) | `{ctx["files_root"]}` |
| Serverless SQL warehouse (BI, Genie Agent, alerts) | id `{ctx["sql_warehouse_id"]}` |
| Lakehouse Real-Time (Lakehouse//RT) warehouse (low-latency reads; no writes, no Genie Agent) | id `{ctx["rt_warehouse_id"]}` |
| Pipeline `launchpad-medallion` | id `{ctx["pipeline_id"]}` |
| Daily job `launchpad-02-daily` | id `{ctx["daily_job_id"]}` |
| Warehouse Fit job `launchpad-03-warehouse-fit` | id `{ctx["fit_job_id"]}` |
| Genie Agent `Quickstart · Lakeshore Analyst` | id `{ctx["genie_space_id"]}`, a bundle resource (`resources/genie.yml`) in `/Users/<you>/e2e_quickstart` |
| App (Mission Control / Ops Console) | `{ctx["app_name"]}` |
| Lakebase project (Postgres) | `{ctx["lakebase_project"]}`, database `databricks_postgres` |
| Raw files | `/Volumes/<catalog>/<schema>/landing/<entity>/<YYYY-MM-DD>/` |

Tables: `bronze_*` (raw, Auto Loader) → `silver_*` (clean, AUTO CDC, expectations, AI Functions on tickets) →
`gold_*` (materialized views) + metric view `mv_lakeshore_sales`. Ops tables: `fin_*` (spend), `fit_*`
(Warehouse Fit), `ops_daily_brief`, `lb_app_orders` (app orders exported from Lakebase).

## Conventions you must follow
- Bundle resources deploy with the prefix `[e2e_quickstart] `. Jobs and pipelines are named `launchpad-…`; dashboards,
  alerts and the Genie Agent are named `Quickstart · …`. The app is `e2e-quickstart-ops`.
- Tags `launchpad={ctx["demo_id"]}` and `launchpad_module=<module>` on anything taggable.
- New tables go in `<catalog>.<schema>` (TEARDOWN drops the whole schema).
- Anything created outside the bundle must be registered:
  `from launchpad import state; state.register(w, ctx["catalog"], ctx["schema"], "<type>", "<id>", "<name>", "genie-code")`
  (Step 0 already put the library on the path; `w = api.client()` from `launchpad.api`).

## Cost rules (spend limit {ctx["budget_usd"]} USD)
- Prefer the Serverless SQL warehouse for exploration; it auto-stops after 5 idle minutes.
- Never create warehouses, clusters, serving or vector search endpoints unless a mission asks for it;
  if you do, use the smallest size, scale-to-zero/auto-stop, tag it, register it.
- Don't write loops that query a warehouse repeatedly; batch the work.
- Check spend with the `launchpad-finops` skill before anything that could cost more than ~$5.

## Not set up yet, or mid-setup?
Use the `launchpad-start` skill: it deploys and builds the five chapters from START_HERE (`ctx["chapters"]` shows
which are done; `ctx["launch_complete"]` is true after chapter 5). Further-exploration prompts by area are in
`<quickstart>/prompts/explore/` (skill `launchpad-explore`).

## Verify a mission
Run the notebook `{ctx["files_root"]}/src/notebooks/ops/verify` with widget `mission` = `M0`…`M17`; it records
the result in the state file and the app's Mission Control shows it.
