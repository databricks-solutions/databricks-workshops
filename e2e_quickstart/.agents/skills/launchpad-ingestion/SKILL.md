---
name: launchpad-ingestion
description: Explore and extend how data gets into the Databricks End-to-End Quickstart (Lakeshore Outfitters) — the landing volume, Auto Loader into bronze_* tables, _rescued_data and schema drift, Zerobus Ingest events from the Ops Console app, and the Lakebase → lakehouse export. Use for "ingestion", "landing files", "Auto Loader", "bronze", "schema drift", "rescued data", "Zerobus", "file arrival".
---

# Quickstart ingestion

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## How data arrives (read before changing anything)
| Path | What lands | Where it goes |
|---|---|---|
| `/Volumes/<catalog>/<schema>/landing/<entity>/<YYYY-MM-DD>/` | customers, orders, clickstream, tickets (JSON); products, stores (CSV) | Auto Loader (`read_files` with an explicit contract schema) → `bronze_<entity>` |
| Ops Console → Live Orders | one Zerobus Ingest event per order (the app's service principal) | `bronze_app_events` (regular Delta table) |
| Ops Console → Lakebase `app_orders` | OLTP orders | daily job task `lakebase_export` → `lb_app_orders` → `silver_app_orders` |

Every bronze row carries `_source_file`, `_ingested_at` and `_rescued_data` (off-contract fields land there instead of
failing the load). The daily job writes one new day per morning; the pipeline only reads new files.

## Recipes (Serverless SQL warehouse `ctx["sql_warehouse_id"]`)
```sql
LIST '/Volumes/<catalog>/<schema>/landing/orders/';
SELECT * FROM read_files('/Volumes/<catalog>/<schema>/landing/orders/<YYYY-MM-DD>/', format => 'json') LIMIT 10;
SELECT _source_file, count(*) AS rows FROM <catalog>.<schema>.bronze_orders GROUP BY ALL ORDER BY 1 DESC LIMIT 10;
SELECT count(*) AS rescued FROM <catalog>.<schema>.bronze_orders WHERE _rescued_data IS NOT NULL;
SELECT event_type, count(*), max(event_ts) FROM <catalog>.<schema>.bronze_app_events GROUP BY ALL;
SELECT status, count(*), sum(amount) FROM <catalog>.<schema>.lb_app_orders GROUP BY ALL;
```

## Show schema drift safely (sandbox, never the real landing folders)
1. Write a test file into `/Volumes/<catalog>/<schema>/landing/_sandbox/drift/` (the pipeline never reads `_sandbox`):
   ```python
   import json, os
   d = f"/Volumes/{ctx['catalog']}/{ctx['schema']}/landing/_sandbox/drift"; os.makedirs(d, exist_ok=True)
   rows = [{"order_id": "DRIFT-1", "customer_id": "C-1", "status": "placed", "gift_wrap": True}]
   open(f"{d}/drift.json", "w").write("\n".join(json.dumps(r) for r in rows))
   ```
2. Read it with the same contract style as bronze, so the extra field shows up in `_rescued_data`:
   ```sql
   SELECT order_id, status, _rescued_data FROM read_files('/Volumes/<catalog>/<schema>/landing/_sandbox/drift/',
     format => 'json', schema => 'order_id STRING, customer_id STRING, status STRING',
     rescuedDataColumn => '_rescued_data');
   ```
3. Explain: `gift_wrap` was not in the contract, so it was rescued, not lost and not an error.

## File arrival trigger (Build)
Create a separate job — never edit the bundle's jobs — named `launchpad-file-arrival-demo`, tagged
`{"launchpad": ctx["demo_id"], "launchpad_module": "ingestion"}`, `trigger: {"file_arrival": {"url":
"/Volumes/<catalog>/<schema>/landing/_sandbox/"}, "pause_status": "UNPAUSED"}`, one serverless notebook task (a
notebook you save in `/Workspace/Users/<you>/e2e_quickstart/`) that counts the files. `POST /api/2.2/jobs/create`,
then register it:
```python
from launchpad import api, state; w = api.client()
state.register(w, ctx["catalog"], ctx["schema"], "job", str(job_id), "launchpad-file-arrival-demo", "genie-code")
```
Drop a file in `_sandbox/`, show the triggered run, then pause the trigger (`pause_status: PAUSED`) when done.

## Verify
Every recipe ends with a query that shows the result (rows, file count, run id). Mission M1's check passes once
`bronze_app_events` or `lb_app_orders` has rows: `src/notebooks/ops/verify` with `mission=M1`.

## Rules
- Never write into `landing/<entity>/` folders, delete landing files, or edit `src/pipeline/bronze.sql` in the bundle
  copy: the pipeline and its checkpoints depend on them. Use `landing/_sandbox/`.
- Only touch Quickstart objects: `<catalog>.<schema>` and names starting `launchpad`/`Quickstart ·`.
- Cost: listing and reading a day of files costs one warehouse wake-up (~$1, estimate at list price). A file
  arrival job costs a serverless job run per trigger (cents to ~$0.50); pause it afterwards.
