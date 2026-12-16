# 01 · Ingestion: how data gets in

Lakeshore's data arrives three ways: daily files in the landing volume (Auto Loader → `bronze_*`), events the Ops
Console pushes with **Zerobus Ingest**, and orders written to **Lakebase** and exported to the lakehouse. These
prompts show each path, how schema drift is handled, and how to react to new files.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-ING-1 · Walk the landing volume
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-ingestion`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-ingestion Walk me through the Launchpad landing volume: list the entity folders, show how many daily
folders and files each has and their formats, then read 5 rows of today's orders file with read_files and explain
the fields.
```

### X-ING-2 · Follow one order from file to gold
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-ingestion`, `launchpad-pipeline`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-ingestion Pick one order_id from the most recent orders landing file and trace it through the layers:
its raw rows in bronze_orders (with _source_file and _ingested_at), its single current row in silver_orders after
AUTO CDC, and its lines in gold_sales_lines. Explain what each layer added or removed.
```

### X-ING-3 · Show schema drift with _rescued_data
- **Level:** Build
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-ingestion`
- **Creates:** a test file in `landing/_sandbox/drift/` (inside the Launchpad schema's volume)
- **Undo:** delete `landing/_sandbox/`; TEARDOWN drops the schema and its volumes

```text
@launchpad-ingestion Show me how Launchpad survives schema drift. Follow the skill's sandbox recipe: write a test
order with an extra field the contract doesn't know into landing/_sandbox/drift, read it with an explicit schema
and a rescued data column, and show me where the extra field ended up. Then count rescued rows in bronze_orders.
```

### X-ING-4 · Watch Zerobus Ingest events arrive
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 plus app time (~$0.48/h) (estimate)
- **Skills:** `launchpad-ingestion`, `launchpad-app`
- **Creates:** a few orders in Lakebase `app_orders` and events in `bronze_app_events`
- **Undo:** nothing to undo (demo rows; TEARDOWN removes the project and schema)

```text
@launchpad-ingestion I'm going to place 5 orders in the Ops Console's Live Orders page. Tell me where to click, then
show me the matching events in bronze_app_events by minute, and explain how Zerobus Ingest got them there without
Kafka and what happens if Zerobus is unavailable.
```

### X-ING-5 · From Lakebase to the lakehouse
- **Level:** Explore
- **Time:** 20 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-ingestion`, `launchpad-jobs`
- **Creates:** nothing new (refreshes `lb_app_orders` and `silver_app_orders`)
- **Undo:** nothing to undo

```text
@launchpad-ingestion Show me how orders placed in the app reach the lakehouse. Compare the order count in Lakebase
app_orders with lb_app_orders, then run only the daily job's lakebase_export task (a task subset) and a pipeline
update of just silver_app_orders, and show the counts match.
```

### X-ING-6 · A job that reacts to new files
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-ingestion`, `launchpad-jobs`
- **Creates:** job `launchpad-file-arrival-demo` (tagged, registered) and a notebook in `/Users/<you>/e2e_quickstart`
- **Undo:** pause or delete the job; TEARDOWN deletes it and the folder

```text
@launchpad-ingestion Create the file arrival demo job from the skill: it watches landing/_sandbox/ and its notebook
counts the files there. Register it, drop one new file into the sandbox, show me the run it triggered, then pause
the trigger.
```

### X-ING-7 · Add a new source end to end
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$2–3 (estimate)
- **Skills:** `launchpad-ingestion`, `launchpad-pipeline`
- **Creates:** CSV files in `landing/_sandbox/returns/` and a new pipeline file with table `bronze_returns_demo`
- **Undo:** delete the pipeline file (the next update removes the table); TEARDOWN drops the schema

```text
@launchpad-ingestion Add a returns feed to Launchpad as a new source. Write a few days of returns as CSV files into
landing/_sandbox/returns/ (built from returned orders in silver_orders), then add a new pipeline file with a bronze
streaming table bronze_returns_demo that reads that folder with Auto Loader, an explicit schema and _rescued_data.
Run an update of only that table and show its rows. Remind me how to keep the file in my Git folder.
```
