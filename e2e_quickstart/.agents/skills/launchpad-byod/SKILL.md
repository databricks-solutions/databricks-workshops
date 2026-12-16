---
name: launchpad-byod
description: Bring your own data to Launchpad — map the user's real tables (customers, products, orders, order lines, optionally stores/clickstream/tickets) onto the Launchpad data contract, validate the mapping, and switch the demo from synthetic to real data. Use for "use my data", "real data", "map my tables", "BYOD".
---

# Bring your own data (mission M15)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Launchpad's pipeline, dashboards, Genie Agent and app all run on a fixed **data contract**. BYOD maps the user's
tables onto that contract with SQL expressions in a mapping file; a validator proves it before anything changes.
Nothing is copied out of Databricks; source tables are only read (SELECT).

Mapping file: `/Volumes/<catalog>/<schema>/state/byod_mapping.yml`
Contract (columns, types, allowed values): `{ctx["files_root"]}/src/launchpad/byod/contract.py`
Validator notebook: `{ctx["files_root"]}/src/notebooks/byod/byod_validate`
Activate notebook: `{ctx["files_root"]}/src/notebooks/byod/byod_activate`

## Steps
1. **Ask** which catalog/schema holds their data if they didn't say. Never guess production schemas.
2. **Discover** candidate tables (read-only):
   `SELECT table_name, comment FROM <catalog>.information_schema.tables WHERE table_schema = '<schema>'`
   then `DESCRIBE TABLE` the likely ones. Required: customers, products, orders, order lines.
   Optional: stores, clickstream/web events, support tickets.
3. **Draft the mapping** in YAML (format below). Rules:
   - every `*_id` → `CAST(<col> AS STRING)`; timestamps → `CAST(... AS TIMESTAMP)` or `to_timestamp(...)`
   - map their status/channel values onto the allowed values with `CASE` (orders.status ∈ placed, shipped,
     delivered, returned, cancelled; orders.channel ∈ web, app, store)
   - if they have no line numbers, use `row_number() OVER (PARTITION BY order_id ORDER BY product_id)`
   - leave optional columns out rather than inventing data
   ```yaml
   version: 1
   window_days: 90
   max_rows_per_day: 250000
   entities:
     customers:
       source: <catalog>.<schema>.<table>
       columns: {customer_id: "CAST(id AS STRING)", email: email, city: city, state: state, signup_ts: created_at, updated_at: updated_at}
     products:
       source: <catalog>.<schema>.<table>
       columns: {product_id: "CAST(sku AS STRING)", product_name: name, category: category, unit_price: list_price, unit_cost: cost}
     orders:
       source: <catalog>.<schema>.<table>
       filter: "is_test = false"
       columns: {order_id: "CAST(order_id AS STRING)", customer_id: "CAST(customer_id AS STRING)", order_ts: ordered_at,
                 status: "CASE lower(state) WHEN 'complete' THEN 'delivered' WHEN 'canceled' THEN 'cancelled' ELSE lower(state) END",
                 channel: "CASE WHEN source = 'pos' THEN 'store' ELSE 'web' END"}
     order_items:
       source: <catalog>.<schema>.<table>
       columns: {order_id: "CAST(order_id AS STRING)", line_no: line_number, product_id: "CAST(sku AS STRING)", quantity: qty, unit_price: price}
   ```
4. **Save** it: in Python
   `w.files.upload(f'/Volumes/{ctx["catalog"]}/{ctx["schema"]}/state/byod_mapping.yml', io.BytesIO(text.encode()), overwrite=True)`.
5. **Validate**: run the notebook `byod_validate` (or in Python:
   `from launchpad.byod import mapping, validate` then
   `validate.validate(mapping.loads(text), lambda q: [r.asDict(True) for r in spark.sql(q).collect()])`).
   Fix every ❌ (FAIL) and re-validate; explain ⚠️ (WARN) items to the user. Repeat until there are no FAILs.
6. **Ask for confirmation**, then run `byod_activate` — it archives the synthetic files, exports their data into the
   landing volume, sets `data_mode=byod` and runs ONE pipeline full refresh (a few dollars, plus ≈ $25–30 one-time
   if tickets are mapped — AI Functions enrich the last 7 days of them in one batch). Costs are list prices measured
   in a test workspace (AWS us-east-1, Dec 2026); yours may differ. Report the new row
   counts of `gold_customer_360` and `gold_daily_sales`.

## Guardrails
- Only SELECT from their tables. Never write to their schemas. Keep `window_days` ≤ 180.
- PII they map (names, email, phone, street) is masked in `silver_customers` by default; say so.
- If validation can't pass (e.g. no order lines), stop and explain what's missing instead of fabricating data.
