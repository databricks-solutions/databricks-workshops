---
name: launchpad-lakebase
description: Work with the Launchpad Lakebase Autoscaling Postgres project — query operational tables (app_orders, inventory), inspect or refresh the gold_customer_360 synced table, and create a dev branch to try a schema change safely. Use for "Lakebase", "Postgres", "OLTP", "synced table", "database branch".
---

# Lakebase (mission M9)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Project `{ctx["lakebase_project"]}` · branch `production` · endpoint `primary` · database `databricks_postgres`.
Scales 0.5–2 CU and suspends after 5 idle minutes (~$0.11 per CU-hour while awake; list price measured in a test
workspace, AWS us-east-1, Dec 2026; yours may differ).
Operational tables (written by the app): `app_orders`, `inventory`. They used to live in the Postgres schema `ops`;
they now live in the default `public` schema, so use the unqualified names (no `ops.` prefix). The app's role has
GRANTs on these two tables; there is no USAGE grant on the `public` schema itself.
Serving table (synced from the lakehouse, refreshed daily): see the state registry entry of type `synced_table`.

## Connect from a notebook (OAuth, no passwords)
```python
# needs psycopg: if the import fails, run  %pip install "psycopg[binary]>=3.2,<3.3"  and Step 0 again
from launchpad import api, lakebase
w = api.client()
conn = lakebase.connect(w, ctx["lakebase_project"])            # production branch, database databricks_postgres
with conn, conn.cursor() as cur:
    cur.execute("SELECT status, count(*), sum(amount) FROM app_orders GROUP BY status")
    print(cur.fetchall())
# another branch: lakebase.connect(w, ctx["lakebase_project"], branch="dev")   (every branch gets its own `primary` endpoint)
```
(`lakebase.connect` resolves the endpoint host and generates a short-lived OAuth credential; open a new
connection per task — tokens last about an hour.)

## Try a schema change on a branch (zero-copy, instant)
1. Create branch `dev` from `production`:
   `databricks postgres create-branch projects/{ctx["lakebase_project"]} dev --json '{"spec": {"source_branch": "projects/{ctx["lakebase_project"]}/branches/production", "ttl": "86400s"}}'`
   (TTL 1 day so it cleans itself up). The new branch **automatically gets its own read-write endpoint named
   `primary`** (scale-to-zero) — do NOT create another endpoint (the API rejects a second read-write endpoint).
   Wait until `databricks postgres get-endpoint projects/{ctx["lakebase_project"]}/branches/dev/endpoints/primary`
   reports a host before connecting.
2. Connect with `lakebase.connect(w, ctx["lakebase_project"], branch="dev")`, apply the DDL there
   (e.g. `ALTER TABLE app_orders ADD COLUMN promo_code TEXT`) and test queries.
3. Show the user `production` is untouched. Delete the branch when done (or let the TTL expire).
Register anything you create: `state.register(w, ctx["catalog"], ctx["schema"], "lakebase_branch", f'projects/{ctx["lakebase_project"]}/branches/dev', "dev", "genie-code")`.

## Guardrails
Never drop `app_orders`, `inventory` or the synced table. Never disable scale-to-zero. Lakehouse Real-Time (Lakehouse//RT,
Beta) can't read synced tables (they're foreign tables) — RT reads the Delta source `gold_customer_360` instead.
