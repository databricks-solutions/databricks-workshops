# Warehouse Fit: Lakehouse Real-Time (Lakehouse//RT, Beta) vs Serverless SQL

Warehouse Fit runs the same queries on a Lakehouse//RT warehouse and on a Serverless SQL warehouse, both Small, and
tells you where each one is the better home for a workload. It can also analyse your own workspace's query history,
replay the queries that could move, and either name them or conclude that your warehouse choice is already right.

It is one job, `[e2e_quickstart] launchpad-03-warehouse-fit` (the short name `launchpad-03-warehouse-fit` is used below), plus a Lakeview dashboard, "Launchpad · Warehouse Fit".

## What it does

| Mode | Input | What it runs | Output |
|---|---|---|---|
| `synthetic` (default) | Demo tables (gold/silver, metric view) | 13 curated archetypes, both engines, plus a concurrency test and cold-start timings | Per-archetype comparison and which query types fit RT |
| `history` | Your `system.query.history` (last `lookback_days`) | Fingerprint every SELECT pattern, apply RT rules, replay the top eligible ones on both engines | Candidate workloads with share of volume and list-price spend, or "already optimized" |
| `both` | Both of the above | Both | Verdict from the history run, synthetic comparison alongside |

The history mode only reads. It never writes to your tables.

## How to run it

From the workspace, open the job `launchpad-03-warehouse-fit` and click **Run now** (default: `mode=synthetic`).
To change the mode, set the job parameters before running:

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `synthetic` | `synthetic`, `history` or `both` |
| `quick` | `false` | 3 repetitions and a 15 s concurrency window (about 10 minutes) |
| `lookback_days` | `14` | Query history window (1-90) |
| `max_patterns` | `25` | Patterns to replay, ranked by frequency × duration |
| `replays_per_pattern` | `5` | Repetitions per engine per pattern |
| `concurrency` / `concurrency_seconds` | `8` / `45` | Threads and window for the point-lookup concurrency test, per engine |
| `max_replay_usd` | `10` | Budget guard for replays (estimated at list price) |
| `replay` | `true` | Set `false` to classify statically only |
| `source_warehouse_ids` | *(all)* | Comma list to restrict history to some warehouses |

Each run writes to the demo schema: `fit_runs`, `fit_results`, `fit_recommendations`, `fit_history_patterns`, and
`fit_engine_stats` (concurrency QPS, latency percentiles and cold start). The dashboard shows the latest run of each kind.
A self-contained HTML report and a Markdown copy go to `/Volumes/<catalog>/e2e_quickstart_launchpad/reports/warehouse_fit/<run_id>.html|.md`.

## Reading the verdict

Per query (or per history pattern), each engine gets p50 and p90 timings from the same runs. Warm-up runs are excluded.

- **RT recommended**: RT p50 is at most 0.67 × Serverless SQL p50, RT p90 is no worse, and RT had no errors.
- **Serverless SQL recommended**: RT errored or hit a guardrail (the statement still ran on Serverless SQL), or RT p50
  is at least 1.1 × Serverless SQL p50.
- **Either**: everything in between.
- **Not replayed / Not eligible for RT / Not a data workload**: the pattern was not run on RT, with the reason shown.

Timings come from `system.query.history` (`total_duration_ms`) when they are available for enough runs. Otherwise the
report says so and uses client wall-clock, which includes HTTP round trips.

In history mode the headline is one of:

- **"Your warehouse selection is already optimized"**: no replayed pattern was RT-recommended.
- **"N workload pattern(s) fit Lakehouse//RT"**: the candidates are listed with their share of captured SELECT volume and
  their current list-price SQL spend. That spend is **what could move, not savings**. Savings only come from needing
  less compute after you move, which this job cannot predict. Spend is allocated to patterns by share of execution
  time across the warehouses in scope, so idle warehouse time is included and per-pattern figures are upper bounds.

## Safety

- **Read-only.** Replay runs only statements that start with `SELECT` or `WITH`, are a single statement, and contain
  no write, DDL, scripting, parameter markers or launchpad-owned comments. Anything else is skipped with its reason.
- **Eligibility first.** The Lakehouse//RT compatibility rules (in `src/launchpad/fit/rt_rules.py`) are applied before
  replay. Blockers include non-SELECT statements, system-table reads, AI
  functions, Python UDFs, unsupported spatial/XML/regex constructs, `event_log()`, external/foreign/Delta Sharing/HMS/
  raw-format tables, and Genie or SQL-task callers. Patterns with a blocker are not replayed on RT.
- **Replays are bounded.** Each replay has a 60 s client deadline and a unique comment so no cache can serve it.
  Patterns longer than 60 s (p50) or reading more than 5 GB are not replayed. The run estimates each pattern's cost
  before starting it and stops when `max_replay_usd` would be exceeded.
- **The job's identity decides what can be read.** Patterns the job cannot read on either engine are skipped.
- **Own traffic is excluded** from the history analysis, as are `information_schema` and `system.*` queries.
- **Warehouses are returned to their starting state.** Warehouses the run started are stopped at the end (also on
  failure). Warehouses that were already running are left running. A cold start is measured only for a warehouse
  that was STOPPED when the run began, and that first start is the measurement. A running warehouse is never stopped
  to measure anything; the report notes "already running — cold start not measured" instead.

## Cost

Estimated run cost = warehouse wall-clock × effective DBU/h × list price ($0.70/DBU). Lakehouse//RT emits 30% fewer
DBUs during its Beta intro discount (until 2027-01-31; observed in the test workspace's billing data), so a Small RT
warehouse is 8.4 DBU/h effective. Serverless SQL Small is 12 DBU/h. The job logs and reports its estimate. Measured
estimates (list prices measured in a test workspace on AWS us-east-1, Dec 2026; yours may differ): quick synthetic
$2.23, full synthetic $2.75, `both` $4.62, history with 10 replayed patterns $2.40 (see below).

## Measured example (synthetic mode, a test workspace)

A full run: `mode=synthetic`, `quick=false` (7 repetitions per archetype per engine, warm-up excluded).
Serverless SQL Small and Lakehouse//RT Small. Job run time about 12 minutes, estimated
cost **$2.75**. Every archetype ran on both engines: 91 successful executions per engine, zero errors. Timings are
server `total_duration_ms` from `system.query.history` (91 of 91 successful statements joined on each engine).

| Archetype | Category | SQL p50 | RT p50 | SQL p90 | RT p90 | Speedup | Recommendation |
|---|---|---:|---:|---:|---:|---:|---|
| point_customer_360 | point lookup | 442 ms | 14 ms | 616 ms | 14 ms | 31.6x | RT recommended |
| point_order_by_id | point lookup | 460 ms | 29 ms | 821 ms | 30 ms | 15.9x | RT recommended |
| selective_customer_orders_90d | selective filter | 496 ms | 27 ms | 725 ms | 34 ms | 18.4x | RT recommended |
| selective_session_events | selective filter | 864 ms | 136 ms | 1.70 s | 140 ms | 6.4x | RT recommended |
| dash_daily_sales_channel_30d | dashboard tile | 208 ms | 14 ms | 241 ms | 15 ms | 14.9x | RT recommended |
| dash_top10_products_category | dashboard tile | 292 ms | 14 ms | 529 ms | 14 ms | 20.9x | RT recommended |
| dash_funnel_7d | dashboard tile | 219 ms | 14 ms | 250 ms | 14 ms | 15.6x | RT recommended |
| metric_view_revenue_by_region | metric view | 377 ms | 112 ms | 427 ms | 113 ms | 3.4x | RT recommended |
| medium_join_top_brands | medium join | 257 ms | 41 ms | 285 ms | 42 ms | 6.3x | RT recommended |
| large_scan_monthly_revenue_category | large scan | 287 ms | 34 ms | 383 ms | 34 ms | 8.4x | RT recommended |
| large_scan_daily_distinct_sessions | large scan | 225 ms | 234 ms | 249 ms | 252 ms | 0.96x | Either |
| heavy_shuffle_attribution | heavy shuffle | 306 ms | 418 ms | 343 ms | 421 ms | 0.73x | Serverless SQL recommended |
| heavy_window_running_ltv | heavy window | 238 ms | 303 ms | 260 ms | 310 ms | 0.79x | Serverless SQL recommended |

Verdict: "Lakehouse//RT fits 10 of 13 synthetic archetypes." The point lookups, selective filters, dashboard tiles and
the medium join and large scan aggregations are RT's sweet spot. The two heavy shuffle and window queries and the
large distinct-count scan are faster or equal on Serverless SQL.

Concurrency (point lookups, 8 threads, 45 s per engine, client-side):

| Engine | QPS | p50 | p95 | p99 | Errors |
|---|---:|---:|---:|---:|---:|
| Serverless SQL | 10.6 | 661 ms | 1.30 s | 2.28 s | 0 |
| Lakehouse//RT | 209.8 | 36 ms | 50 ms | 71 ms | 0 |

Cold start (STOPPED → RUNNING → first result): Lakehouse//RT **3.1 s** to RUNNING, **3.9 s** to first result.
Serverless SQL was not measured: its warehouse was already RUNNING at run start because the Ops Console app and Genie
use the same warehouse and resume it. The policy never stops a running warehouse to measure, so the report says so.

Repeat runs: the quick synthetic run (3 repetitions, $2.23) and the `both` run
($4.62) agree on the verdict. Serverless SQL p50 moved by up to about 1.5x between runs (shared warehouse), while
RT p50 varied by under 10%. Use the full-run table for comparisons, and expect Serverless SQL numbers to vary.

## Measured example (history mode, a test workspace)

A run with `mode=history`, lookback 14 days, `max_patterns=10`, `replays_per_pattern=2`, `max_replay_usd=3`.
Warehouses: Serverless SQL Small and Lakehouse//RT Small. The job ran in about 10 minutes and
the estimated cost was **$2.40**.

- 178 distinct statement texts from 14 days of SELECTs → 153 patterns, 115 eligible for RT by static rules.
- 9 patterns replayed on both engines. Server-side timings joined for all 36 successful replay runs.
- Measured p50 (server `total_duration_ms`), Serverless SQL vs Lakehouse//RT:

| Pattern | Shape | SQL p50 | RT p50 | Recommendation |
|---|---|---:|---:|---|
| h_0ec462a6 | aggregate | 495 ms | 74 ms | RT recommended |
| h_e13a4963 | aggregate | 386 ms | 74 ms | RT recommended |
| h_10c235ff | aggregate | 426 ms | 132 ms | RT recommended |
| h_9f296e95 | aggregate | 378 ms | 27 ms | RT recommended |
| h_5fa7b88e | scan | 1.05 s | 92 ms | RT recommended |
| h_611d7629 | join | 272 ms | 29 ms | RT recommended |
| h_6aac3616 | aggregate | 412 ms | 20 ms | RT recommended |
| h_03ded424 | scan | 212 ms | 8 ms | RT recommended |
| h_60b44fa7 | scan | 254 ms | 32 ms | RT recommended |

Verdict: "9 of 9 replayed patterns are faster on Lakehouse//RT." These patterns are small selective and aggregate
queries, which is RT's sweet spot. They are a small share of this workspace's SELECT volume. The
dominant health-check and always-on warehouse traffic is excluded (no-table statements are never replayed). Spend
allocated to these patterns is current list-price usage that could move, not savings.

Example patterns that were not replayed on RT: `event_log()` pipeline queries (UNSUPPORTED_FEATURE on RT, blocked
by the static rules), and Genie-generated queries (Genie does not run on RT).

## Limitations

- **Serverless SQL cold start is not measured in the test workspace** because the Ops Console app and Genie keep
  resuming the Serverless SQL warehouse. Lakehouse//RT cold start is measured. A customer's warehouse with no other traffic will show a true
  Serverless SQL cold start in the same run.
- Serverless SQL p50 varies by up to about 1.5x between runs on a shared warehouse. Compare runs on the same
  warehouse state, and treat single-run differences under that margin as noise.
- Concurrency and cold start are measured client-side and are sensitive to network latency from the job's compute.
- Replays use the job's identity and default catalog/schema. Statements that rely on the session default schema
  (for example unqualified `bronze_events`) are skipped.
- Statement texts are captured up to 4,000 characters. Longer statements are reported but not replayed.
- Lineage only covers tables the job identity can see, and `system.access.table_lineage` covers a fraction of
  statements. Unresolved tables are reported, not treated as managed.
- Lakehouse//RT has no result cache. Patterns mostly served from cache in history are flagged
  `B_CACHE_FLATTERED`, and their RT results need an uncached comparison.
- Lakehouse//RT is Beta and its feature set changes. Re-check the rules before using them as a guarantee.
- Authenticating with a personal access token leaves RT on a slower connection path. The report notes this.
