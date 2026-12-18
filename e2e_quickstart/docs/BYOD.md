# Bring your own data (BYOD)

The Quickstart runs on synthetic data by default. BYOD switches it to **your** data without changing the pipeline,
dashboards, Genie Agent or app: you map your tables onto the Launchpad **data contract**, a validator proves the
mapping, and an export writes your data into the landing volume in the contract format. The same Lakeflow
pipeline (with its expectations and AI Functions) then builds bronze → silver → gold from your data.

```
your tables ──(mapping: SQL expressions)──▶ validate ──▶ export to landing/ ──▶ same pipeline ──▶ gold ─▶ dashboards · Genie · app · Lakebase
```

## What you need
- SELECT on tables holding **customers, products, orders and order lines** (required), and optionally stores,
  web/app events and support tickets.
- About 30–180 days of order history (the window is configurable).

## The fastest way: Genie Code (prompt P15)
```
@launchpad-byod My data is in <catalog>.<schema>. Map my tables onto the Launchpad data contract, save the mapping,
validate it and fix any failures. Do not activate until I confirm.
```
Genie Code explores your schema, drafts `byod_mapping.yml`, runs the validator and iterates until there are no
❌ failures. Then run `src/notebooks/byod/byod_activate` (or ask Genie Code to) after you confirm.

## Doing it by hand
1. Run `src/notebooks/byod/byod_validate` once — it writes a template to
   `/Volumes/<catalog>/e2e_quickstart_launchpad/state/byod_mapping.yml`.
2. Edit the template: for each entity set `source` and map contract columns to SQL expressions over your table:
   ```yaml
   orders:
     source: sales.prod.orders
     filter: "is_test = false"
     columns:
       order_id: CAST(order_id AS STRING)
       customer_id: CAST(customer_id AS STRING)
       order_ts: ordered_at
       status: CASE lower(state) WHEN 'complete' THEN 'delivered' WHEN 'canceled' THEN 'cancelled' ELSE lower(state) END
       channel: CASE WHEN source_system = 'pos' THEN 'store' ELSE 'web' END
   ```
   Unmapped optional columns use contract defaults. The full contract (columns, types, allowed values) is in
   `src/launchpad/byod/contract.py` and [CONTRACTS.md](CONTRACTS.md) §6.1.
3. Re-run `byod_validate` until there are no ❌. It checks: the SQL compiles · keys are non-null and unique ·
   values cast to the contract types · status/channel/etc. fit the allowed values · facts fall inside the window
   (and per-day volume is under `max_rows_per_day`) · orders ↔ customers, lines ↔ orders/products, tickets ↔
   customers join up · which PII columns you mapped.
4. Run `byod_activate`: it re-validates, moves the synthetic files to `landing/_archive/<timestamp>/`, exports your
   data, sets `data_mode = byod` and runs one pipeline **full refresh** (a few dollars for 90 days of data; if you
   map support tickets, add ≈ $25–30 one-time for AI Functions enriching the last 7 days of them in one batch). These
   are list prices measured in a test workspace on AWS us-east-1, Dec 2026; yours may differ.

From then on the daily job exports **one new day** of your data instead of generating synthetic data.

## Worked example: TPC-H (validated)
[`tests/fixtures/byod_tpch_mapping.yml`](../tests/fixtures/byod_tpch_mapping.yml) maps the `samples.tpch` tables onto
the contract and was run end to end (validate → activate → pipeline full refresh): 37,500 customers with their TPC-H
market segments, ~9.3K orders over a 60-day window, $1.36B net revenue in `gold_daily_sales`, and the metric view
answering on that data (dashboards, Genie and the app read the same gold tables). It shows the patterns real mappings need:
- **Shifting dates** so old data lands in the demo window: `date_add(o_orderdate, datediff(current_date(), DATE'1998-08-02'))`.
- **Mapping codes to contract values** with `CASE` (order status F/O/P → delivered/placed/shipped; priority → channel).
- **Windowing child rows through their parent**: order lines have no date, so their `filter` keeps only lines of
  orders inside the window (otherwise the validator flags `order_id → orders` at ~2%).
- **Sampling consistently** (`custkey % 20 = 0` on both customers and orders) so references still join.
The first validation of this mapping correctly failed on the un-windowed order lines — that's the validator doing its job.

## Safety
- Only `SELECT`s run against your tables, as you; mappings containing `;`, comments or DDL/DML keywords are rejected.
- Your data stays in your workspace (UC volume + the demo schema) and is removed by TEARDOWN.
- PII you map to email, phone and street is masked in `silver_customers` (column masks) for everyone outside the
  account group `launchpad_pii_readers`; `gold_customer_360` only carries a masked email. **Names are not masked** —
  the app's customer search uses them. If names are sensitive, map `first_name` to a constant (e.g. `'Customer'`)
  and `last_name` to `customer_id`.
- `max_rows_per_day` caps each day (sampling above it) to keep pipeline cost predictable.

## Going back to synthetic data
Move the BYOD landing folders aside, restore the archived synthetic folders from `landing/_archive/<timestamp>/`,
set `data_mode` back to `synthetic` in the state file and run a pipeline full refresh — or simply TEARDOWN and
re-launch.
