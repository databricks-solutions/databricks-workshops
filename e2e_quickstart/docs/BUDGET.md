# What it costs: around $1,000 for the full 30 days

> **Heads-up on cost:** this is a real platform running in your own workspace, so it uses real Databricks usage. The
> full 30-day experience (the setup, a month of daily data, the app, and the missions and explorations you choose)
> typically comes to **around $1,000 at list price**. That's what an immersive month on the whole platform costs, not
> a target: you decide how much you explore, the spend alerts and the cost guard keep you under the limit you set
> (`budget_usd`, default $1,000), and TEARDOWN removes everything when you're done.

All figures are **list price**, measured in a test workspace (AWS us-east-1, Enterprise tier, Dec 2026, read from
`system.billing.list_prices`). Yours may differ: your contract price, cloud and region change the dollar amounts; the
shape stays the same. The **Launchpad · FinOps & Spend** dashboard and the cost guard track what you actually spend,
attributed to the demo by resource id and tags (`launchpad_module`), against the typical breakdown below.

## Unit prices used

| What | Rate | Notes |
|---|---|---|
| Serverless SQL warehouse, Small | 12 DBU/h × $0.70 = **$8.40/h** while running | auto-stops after 5 idle minutes; 1 cluster max |
| Lakehouse Real-Time (Lakehouse//RT, Beta) warehouse, Small | 12 DBU/h nominal, **30% fewer DBUs** emitted until 2027-01-31 (observed in that workspace's billing data) → 8.4 DBU/h × $0.70 = **$5.88/h** | same price per DBU as DBSQL |
| Databricks App, MEDIUM | 0.5 DBU/h × $0.95 = **$0.48/h** while running | billed continuously while up → the app sleeps after 30 idle minutes |
| Lakebase Autoscaling | 0.213 DBU per CU-hour × $0.52 = **$0.11 per CU-hour** | 0.5–2 CU, suspends after 5 idle minutes (no compute cost while suspended) |
| Jobs & pipelines (serverless) | **$0.45/DBU** | daily/evening jobs use STANDARD mode (cheaper, slower startup) |
| Foundation Model APIs / AI Functions | $0.07/DBU, per token | measured below |
| Storage | $0.023/DSU | a few GB → cents per month |

## Where the usage typically goes

| Bucket | Typical | What it covers |
|---|---|---|
| Launch (one-time) | $35 | 90-day backfill, first pipeline run incl. AI Functions on the last 7 days of tickets, provisioning, baseline benchmark (measured ≈ $33–35) |
| Platform heartbeat (30 days) | $60 | daily data + incremental pipeline + Lakebase sync + 6 alert evaluations + cost guard, evening guard (measured ≈ $1.5–2/day) |
| Warehousing — your SQL/BI/Genie time | $280 | ≈ 33 hours of the Small Serverless SQL warehouse running |
| Lakehouse//RT | $110 | benchmarks + app serving (≈ 18 RT-hours) |
| Lakebase | $40 | OLTP + synced table, scale-to-zero |
| Apps | $75 | ≈ 150 app-hours (it sleeps when idle) |
| AI (AI Functions, FMAPI, Genie, Genie Code beyond the free tier) | $160 | |
| Double-clicks (model serving, history replay) | $100 | time-boxed, auto-deleted |
| Reserve | $140 | e.g. a second launch, a BYOD activation with tickets |
| **Total** | **$1,000** | |

On the **FinOps & Spend** dashboard the launch's pipeline run (incl. the one-time AI backfill) is pipeline usage,
so it shows under *Platform heartbeat*: that bucket starts ahead of its line on day 1 and the gap closes over the
month.

Most of it is *your* exploration time: the automated parts are small; the rest is time on warehouses, Genie, Genie
Code and the app. That breakdown assumes about 6–12 hands-on hours a week. With less time, steady pace (below) keeps
the platform running between your sessions.

## Pace: lean or steady

The pace decides how much of the experience runs on its own between your sessions. It lives in the state file, so you can switch at any time
without a redeploy: START_HERE widget 9, `@launchpad-finops switch to steady pace`, or
`launchpad pace steady --timezone America/New_York` from a terminal. Steady needs the launch complete.

| | lean (default) | steady |
|---|---|---|
| App | sleeps after 30 idle minutes | always on |
| Store orders | only when you place or simulate them | ≈ 30 an hour in Lakebase during store hours (default 08:00–18:59, your time zone) |
| Pipeline | once a day (daily job) | also hourly in store hours (the pulse job, `launchpad-05-pulse`) |
| Alerts | once a day | plus a live-orders check every pulse (one ≈ 6-minute warehouse wake-up) |
| Genie | when you ask | plus a morning briefing: the Genie Agent answers the questions in `src/genie/briefing.json` and an alert emails the answers |
| Runs by itself over 30 days | **≈ $80–95** (measured) | **≈ $790** (measured, below) |
| For | 6–12 hands-on hours a week | 1–2 hands-on hours a week, for example a guided evaluation |

Steady, measured over 24 hours in a test workspace (AWS us-east-1, list price, 2026-12-17 16:00 → 12-18 16:00 UTC,
store hours 08–18 New York, nobody using the app): **$25.69**, or about **$25.15 on a typical day**. That window held
two morning briefings; a normal day has one. All 11 pulses succeeded, and the app stayed on through the evening guard.

| What | Measured per day | 30 days |
|---|---|---|
| App always on (MEDIUM, 24/7: 24 billed hours at $0.475) | $11.40 | $342 |
| Pulse warehouse: 11 wake-ups (≈ $0.81 each; the briefing pulse ≈ $1.35) | $9.46 | $284 |
| Pulse jobs + 11 incremental pipeline updates | $1.27 | $38 |
| Lakehouse//RT (the app's product catalog, refreshed once a day) | $0.47 | $14 |
| Lakebase (store orders, hourly export, sync; scales to zero overnight) | $0.26 | $8 |
| Daily heartbeat + evening guard | $2.30 | $69 |
| **Typical day / 30 days** | **$25.15** | **≈ $755** |
| Launch (one-time) | | $35 |
| **Runs by itself** | | **≈ $790** |

Genie's own LLM use for the briefing didn't show in billing: it's within a named user's free monthly allowance (the
pulse runs as the deployer). 1–2 hands-on hours a week add roughly $40–80 of warehouse time, so steady lands around
$830–870, with the reserve left for anything you explore further. Fewer store hours cost less (`--start-hour`,
`--end-hour`); the app line stays. `launchpad pace status` prints the same estimate from these unit costs. With
steady pace the FinOps dashboard's typical breakdown is: launch $35, heartbeat $85, warehousing $360, Lakehouse//RT $45,
Lakebase $40, apps $345, AI $40, double-clicks $20, reserve $30.

Steady spends money whether or not anyone logs in; that's the point, and the reason to say so up front. The
guardrails still apply: at 90% of your spend limit (spent or projected) the cost guard's safe mode switches back to lean,
pauses the pulse and stops the app. A redeploy pauses the pulse again; the next daily run turns it back on.

## Measured in a test workspace (AWS, 2026-12-10)

Wall-clock timings from the second, clean install (START_HERE → everything green on the first try):

| Run | Wall clock | Notes |
|---|---|---|
| START_HERE end to end | 38 min | deploy ≈ 3 min + launch job 32 min + Launch card |
| Launch job | 32 min | preflight 45 s · bootstrap 37 s · 90-day history 6.3 min · pipeline full refresh 17 min (AI Functions on 7 days of tickets) · Lakebase setup 46 s · provisioning 66 s · cost snapshot 97 s · Lakebase sync 87 s · baseline benchmark 5.7 min · verify 36 s |
| Daily job | ≈ 21 min | STANDARD performance mode: ≈ 5–6 min startup per serverless task · incremental pipeline 11 min · Lakebase sync 3.4 min · cost guard 5.8 min · 6 alerts ≈ 30 s each (one warehouse wake-up) · mission tracker 37 s |
| Warehouse Fit, synthetic quick / full / both | ≈ 6 / 15 / 25 min | estimated $2.23 / $2.75 / $4.62 per run |
| Warehouse Fit, history (14 days, ≤ 20 patterns) | ≈ 15 min | replay capped by `max_replay_usd` (default $10) |

<!-- MEASURED-COSTS -->
### Measured costs (list price, from `system.billing.usage`, attributed with the cost guard's rules)

| What | Measured | Notes |
|---|---|---|
| Launch: pipeline full refresh | **$28.86** | ≈ $28 of it is AI Functions (`ai_analyze_sentiment` + `ai_classify`) enriching the last 7 days of tickets (~2,300) in **one batch** — billed as ≈ 320 DBU model serving + 80 DBU AI Functions. Set the bundle variable `ai_backfill_days=0` to skip it. |
| Launch: job tasks (preflight → verify) | $1.10 | serverless notebook tasks |
| Daily: incremental pipeline update | $0.02–0.04 | AI Functions on ~350 new tickets: cents (the per-ticket path, not the batch path) |
| Daily: job tasks (STANDARD mode) | ≈ $0.04 | |
| Daily: alert evaluation | ≈ $1 (estimate) | one Small warehouse wake-up (≈ 1 min of queries + 5 min auto-stop) × $8.40/h; all six alerts evaluate together |
| Lakebase (compute + synced-table refresh) | $0.07 over launch + daily run | scale-to-zero |
| App | ≈ $0.37–0.48 per running hour | sleeps after 30 idle minutes |
| SQL warehouse during launch, benchmark and testing | $8.88 for 2 active hours | Small Serverless SQL ($8.40/h while running) |
| Lakehouse//RT during launch, benchmark and testing | $1.36 for 2 active hours | |

A whole validation deployment — launch, one daily run, app and API tests, the baseline benchmark — came to
**≈ $40**. Reproduce the numbers with `scripts/measure_spend.py` (billing lags ~3 hours).

Projection for 30 days (measured unit costs, warehouse time estimated): launch ≈ $35 + heartbeat ≈ $45–60 =
**≈ $80–95 of automated spend**, leaving ≈ $900 for
your exploration time; the cost guard enforces the total.

## Guardrails that keep it predictable
- Warehouses auto-stop (5 min) and are capped at one cluster; Lakebase scales to zero; the app sleeps when idle
  (lean pace; steady keeps it on).
- Alerts are evaluated once a day inside the daily job (their own schedules are paused), so alerts never keep a
  warehouse awake.
- **Cost guard** (daily + evening): writes `fin_usage_daily`, emails at 50/80/100% of your spend limit (alerts), and at 90% enters
  **safe mode** — pauses the daily job, switches steady pace back to lean, stops the app and both warehouses,
  deletes optional endpoints.
- Optional account-level controls (account admin): a budget filtered on tag `launchpad`, and a Unity Gateway budget
  for Genie / Genie Code with **Block usage**. Block usage is approximate: it enforces on estimated cost, so small
  overages are possible.
