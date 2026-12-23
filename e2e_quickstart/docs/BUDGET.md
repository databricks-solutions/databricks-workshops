# What it costs: around $1,000 for the full 30 days

> **Heads-up on cost:** this is a real platform running in your own workspace, so it uses real Databricks usage. The
> full 30-day experience (the setup, a month of daily data, the app, and the missions and explorations you choose)
> typically comes to **around $1,000 at list price**. You decide how much you explore; the spend alerts and the cost
> guard help you stay under the limit you set (`budget_usd`, default $1,000), and TEARDOWN removes everything when
> you're done.

List prices for AWS us-east-1, Enterprise tier. Your contract price, cloud and region change the dollar amounts.
Estimates at list price; your prices may differ.

## Unit prices

| What | Rate | Notes |
|---|---|---|
| Serverless SQL warehouse, Small | 12 DBU/h × $0.70 = **$8.40/h** while running | auto-stops after 5 idle minutes; 1 cluster max |
| Lakehouse Real-Time (Lakehouse//RT) warehouse, Small | 12 DBU/h × $0.70 = **$8.40/h** while running | priced per DBU, like Databricks SQL; same size, same rate. Savings come only from needing less compute |
| Databricks App, MEDIUM | 0.5 DBU/h × $0.95 = **$0.48/h** while running | billed continuously while up, so the app sleeps after 30 idle minutes |
| Lakebase Autoscaling | 0.213 DBU per CU-hour × $0.52 = **$0.11 per CU-hour** | 0.5–2 CU, suspends after 5 idle minutes (no compute cost while suspended) |
| Jobs and pipelines (serverless) | **$0.45/DBU** | daily and evening jobs use STANDARD mode (cheaper, slower startup) |
| Foundation Model APIs and AI Functions | $0.07/DBU, per token | included in the step estimates below |
| Storage | $0.023/DSU | a few GB, so cents per month |

## Step estimates

| Step | Estimate | Notes |
|---|---|---|
| Setup job at deploy | about $1–5, once | today's data and one pipeline run, so the Genie Agent has its tables |
| Launch | about $35, once | 90-day history, the first pipeline run, provisioning and the baseline benchmark. About $28 of it is AI Functions on the last 7 days of support tickets; `ai_backfill_days=0` skips that part |
| Automated heartbeat | about $1.50–2 a day | the daily job, incremental pipeline update, Lakebase sync, alert evaluation and the cost guard |
| Chapter 1 · Land the data | about $0.50 | |
| Chapter 2 · Build the medallion | about $29 | includes the AI Functions on support tickets |
| Chapter 3 · Serve it | under $1 | |
| Chapter 4 · Analyze | about $1–2 | |
| Chapter 5 · Optimize and verify | about $2–3 | |
| Warehouse Fit report | about $2–5 per run | synthetic quick, full or both; history replay is capped by `max_replay_usd` (default $10) |
| Steady pace | about $25 a day | see [Pace](#pace-lean-or-steady) |

Most of the usage comes from your own time on warehouses, Genie, Genie Code and the app. The automated parts are small.

## Pace: lean or steady

The pace decides what keeps running between your sessions. It lives in the state file, so you can switch at any time
without a redeploy: START_HERE widget 9, `@launchpad-finops switch to steady pace`, or
`launchpad pace steady --timezone America/New_York` from a terminal. Steady needs the launch complete.

| | lean (default) | steady |
|---|---|---|
| App | sleeps after 30 idle minutes | stays on |
| Store orders | only when you place or simulate them | about 30 an hour in Lakebase during store hours (default 08:00–18:59, your time zone) |
| Pipeline | once a day (daily job) | also hourly in store hours (the pulse job, `launchpad-05-pulse`) |
| Alerts | once a day | plus a live-orders check every pulse |
| Genie | when you ask | plus a morning briefing: the Genie Agent answers the questions in `src/genie/briefing.json`, and an alert emails the answers |

Steady pace keeps the platform running like production between your sessions: the app stays on, an hourly pulse job
runs in store hours, and Genie emails a morning briefing. **Steady pace uses about $25 a day at list price.**
Fewer store hours cost less (`--start-hour`, `--end-hour`); the app line stays.

## The FinOps & Spend dashboard

The **Quickstart · FinOps & Spend** dashboard attributes usage to the Quickstart by resource id and tags
(`launchpad_module`). It shows:

- spend to date, by module and by product;
- the daily spend trend;
- your spend limit (`budget_usd`), what remains of it, the runway at the current spend rate, and the projection
  against the limit.

The limit is the only reference line. The dashboard has no typical or planned curve to compare against.

## Guardrails

- Warehouses auto-stop (5 min) and are capped at one cluster; Lakebase scales to zero; the app sleeps when idle
  (lean pace; steady keeps it on).
- Alerts are evaluated once a day inside the daily job (their own schedules are paused), so alerts never keep a
  warehouse awake.
- **Spend alerts** email you at 50%, 80% and 100% of your spend limit.
- **Cost guard** (daily and evening) records daily usage and, at 90% of the limit (spent or projected), enters
  **safe mode**: it pauses the daily job, switches steady pace back to lean, stops the app and both warehouses, and
  deletes optional endpoints. A redeploy pauses the pulse again; the next daily run turns it back on.
- Optional account-level controls (account admin): a budget filtered on tag `launchpad`, and a Unity Gateway budget
  for Genie and Genie Code with **Block usage**. Block usage is approximate: it enforces on estimated cost, so small
  overages are possible.
