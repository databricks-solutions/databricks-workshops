# Databricks End-to-End Quickstart — Design Document

> Design doc for builders: how the workshop is put together. To run it, start with `README.md` and `docs/MISSIONS.md`.

## 1. Goal

A customer clones one Git repo into a new or existing Databricks workspace, runs **one notebook**, and gets a fully
working, end-to-end Data Intelligence Platform demo built on a fictional retailer (**Lakeshore Outfitters**). They
then spend ~30 days exploring guided **missions** (some driven by Genie Code prompts). Heads-up: the full month
typically uses **around $1,000 of DBUs at list price**, the cost of an immersive month on a real platform (not a
target), with guardrails that keep spend predictable. When done, one notebook tears **everything** down and verifies
nothing is left.

Design principles (in priority order):
1. **Simple to experience.** 3 steps to launch, 1 step to tear down. Every link printed for you. Sensible defaults.
2. **Predictable spend.** Every resource is tagged, auto-stops/scales to zero, is visible on a FinOps dashboard,
   and is covered by a cost guard that downgrades the demo before spend passes the limit you set.
3. **Comprehensive.** Ingestion → pipelines → jobs → warehousing (Serverless SQL vs Lakehouse Real-Time (Lakehouse//RT, Beta)) → semantic layer →
   AI/BI + Genie + alerts → Lakebase Autoscaling → Apps → FMAPI/AI Functions → Genie Code → governance → FinOps.
4. **Genie Code is the front door, and semi-deterministic.** Genie Code deploys and builds the platform in five
   chapters (skill `launchpad-start` running START_HERE's tested cells), then guides the missions and the
   further-exploration prompts. Prebuilt skills + validated prompts + deterministic scripts and checkpoint
   validators, so Genie Code does "real" building but the outcome is predictable.
5. **Real-data optional.** Synthetic by default; an optional validated BYOD path maps the customer's own tables to
   the demo's data contract, and the Warehouse Fit report can analyze the customer's real query history.

## 2. The customer experience

```
1. Workspace → Create → Git folder → https://github.com/databricks-solutions/databricks-workshops
2. Genie Code → Customizations → Skills → Add from workspace folder → <git folder>/e2e_quickstart/.agents/skills
3. Open START_HERE, open Genie Code (Agent mode): "@launchpad-start Get me started …" → readiness + deploy
   → chapters 1–5 (land the data · build the medallion · serve it · analyze · optimize and verify), each
   explained before and toured after  (~50 min of runs; or Run all without Genie Code)
4. Follow the "Launch card" → Mission Control (the Launchpad app) → Week 1 missions, further-exploration prompts
...
30. Open TEARDOWN → type the confirmation phrase → Run all → "0 resources remaining"
```
CLI alternative: `./scripts/launchpad deploy -p <profile>` / `./scripts/launchpad destroy -p <profile>`.

## 3. The 30-day journey (missions)

| Week | Theme | Missions (★ = Genie Code mission) |
|---|---|---|
| 0 | Launch | M0 Launch & tour (automated) |
| 1 | Data engineering | M1 Ingestion (Auto Loader + Zerobus + Lakebase→UC) · M2 Medallion pipeline & expectations · ★M3 Extend the pipeline with Genie Code · M4 Jobs orchestration & repair |
| 2 | Warehousing & BI | M5 Serverless SQL + metric views · M6 AI/BI dashboard · M7 Genie Agent + alerts (Run Genie Code analysis on alert fire, Beta) · ★M8 Lakehouse//RT vs Serverless SQL (Warehouse Fit report) |
| 3 | Apps, Lakebase & AI | M9 Lakebase (OLTP, synced tables, branching) · M10 Ops Console app (embedded dashboard, latency race, live orders, AI assistant) · ★M11 Genie Code job task (daily ops brief) · M12 AI Functions + FMAPI + coding agents via Unity Gateway |
| 4 | Govern & operate | M13 Governance (tags, masks/ABAC, lineage, classification) · M14 FinOps (budgets, usage policies, cost guard) · ★M15 Bring your own data · M16 Double-clicks (model serving, Delta Sharing, Genie One) · M17 Teardown |

## 4. Architecture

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
  SQL --> ALERTS[SQL alerts → Genie Code analysis, Beta]
  RT --> APP
  FM[FMAPI via Unity Gateway] --> APP
  FM --> SDP
  SYS[(system.billing / query.history)] --> FIN[FinOps dashboard + cost guard]
  SYS --> FIT[Warehouse Fit report]
  SQL --> FIT
  RT --> FIT
```

### 4.1 Components (all tagged `launchpad=e2e_quickstart`; bundle resources are named `[e2e_quickstart] …`, shown here without the prefix)

| Component | Resource | Created by |
|---|---|---|
| Schema `<catalog>.e2e_quickstart_launchpad` + volumes `landing`, `reports`, `state` | UC | bundle |
| Serverless SQL warehouse `Launchpad Serverless SQL` (Small, auto-stop 5m, 1 cluster) | SQL | bundle |
| Lakehouse Real-Time warehouse `Launchpad Lakehouse RT` (Small, auto-stop 5m) | SQL | bundle |
| SDP pipeline `launchpad-medallion` (serverless, triggered) | Lakeflow | bundle |
| Jobs `launchpad-00-setup` (run during the deploy), `launchpad-01-launch`, `launchpad-02-daily`, `launchpad-03-warehouse-fit`, `launchpad-04-evening-guard`, `launchpad-05-pulse` (steady pace only) | Lakeflow Jobs | bundle |
| Lakebase Autoscaling project `e2e-quickstart-db` (0.5–2 CU, scale-to-zero 5m, purge on destroy) | Lakebase | bundle |
| Dashboards: Executive, FinOps, Warehouse Fit | AI/BI | bundle |
| SQL alerts: revenue drop, sentiment spike, data quality, spend 50/80/100%; live orders and Genie morning briefing (steady pace) | DBSQL | bundle |
| App `e2e-quickstart-ops` (FastAPI + React, MEDIUM, self-sleeps when idle; always on with steady pace) | Apps | bundle |
| Genie Agent `Launchpad · Lakeshore Analyst`, in `/Users/<me>/e2e_quickstart` | Genie | bundle, after the deploy-time setup job built its tables |
| Synced table `gold_customer_360` → Lakebase | Lakebase | launch job (needs source) |
| Metric view `mv_lakeshore_sales`, column masks, grants | UC | setup job (metric view) and launch job |
| Genie Code skills | the Git folder's `.agents/skills` | nothing created: Genie Code loads the folder the user registers |
| Optional (M16): serving endpoint, registered model and MLflow experiment, Delta share and recipient | various | mission notebooks (time-boxed) |

### 4.2 Data model (Lakeshore Outfitters — omni-channel outdoor & lifestyle retailer)

See `docs/CONTRACTS.md` for exact schemas. Default scale: 100K customers, 2.5K products, 60 stores,
~1.2M orders / ~3M order lines, ~18M clickstream events, ~30K support tickets over 90 days of history, plus one
new day of data per daily run.

## 5. What it costs (around $1,000 at list price, AWS us-east-1 Enterprise; a heads-up, not a target)

Unit prices (from `system.billing.list_prices`, list prices measured in a test workspace on AWS us-east-1, Dec 2026;
yours may differ): Serverless SQL $0.70/DBU · Lakehouse//RT $0.70/DBU, with 30% fewer DBUs emitted until 2027-01-31
(observed in that workspace's billing data) · Jobs/SDP serverless $0.45/DBU · Apps/all-purpose serverless $0.95/DBU ·
Lakebase $0.52/DBU (0.213 DBU per CU-hour) · FMAPI $0.07/DBU · Storage $0.023/DSU.

| Bucket | Typical | Notes |
|---|---|---|
| Launch (one-time) | $35 | backfill, full refresh (≈ $28 of AI Functions on 7 days of tickets), provisioning, first benchmark |
| Platform heartbeat (automated, 30 days) | $60 | daily job + pipeline + Lakebase sync + alert evaluation + cost guard |
| Warehousing — your SQL/BI/Genie time | $280 | ~33 warehouse-hours of Small Serverless SQL |
| Lakehouse//RT | $110 | benchmarks + app serving (~18 RT-hours) |
| Lakebase | $40 | OLTP + synced tables, scale-to-zero |
| Apps | $75 | ~150 app-hours (self-sleep after 30 min idle) |
| AI (AI Functions, FMAPI, Genie, Genie Code beyond free tier) | $160 | |
| Double-clicks (model serving, history replay) | $100 | time-boxed, auto-deleted |
| Reserve | $140 | |
| **Total** | **$1,000** | validated unit costs in `docs/BUDGET.md` |

Guardrails: tags on everything; auto-stop/scale-to-zero everywhere; app self-sleep; alerts at 50/80/100%;
cost guard at 90% → *safe mode* (pause schedules, stop app/warehouses, delete optional endpoints);
optional account budget (account admin) and Unity Gateway budget for Genie with **Block usage** (approximate: it enforces on estimated cost, so small overages are possible).

## 6. Contracts

`docs/CONTRACTS.md` is normative for: names, tags, bundle variables, job parameters, state file, table schemas,
app environment variables, and module ownership. Every component must follow it.

## 7. Testing

- **Unit** (`tests/unit`, pytest, no workspace): config, naming, SQL fingerprinting, RT compatibility rules,
  fit classification, cost model math, BYOD contract validator, teardown planning, generator determinism helpers.
- **Integration** (`tests/integration`, live workspace via `DATABRICKS_CONFIG_PROFILE`): deploy → launch →
  verify every mission checkpoint → run daily job → run fit → teardown → verify zero remaining resources.
- **App**: local run + Chrome DevTools UI validation, then deployed validation.
- **Prompts**: each prompt's skill is executed step by step against a live deployment
  (`tests/integration/validate_skills.py`: the skill's SQL, CLI commands and API calls, with the values Step 0 finds
  filled in) and the mission checkpoint must pass. The chapters' wiring (task subsets, order, the daily gate) is
  unit-tested in `tests/unit/test_guided_build.py`. Genie Code itself runs in the workspace UI and is not automated.
- **Spend**: measured unit costs from `system.billing.usage` in a test workspace → `docs/BUDGET.md`.

## 8. Key platform facts verified during design (2026-12-09, test workspace)

- Bundles create `warehouse_type: REALTIME` warehouses (schema warning only) and accept `auto_stop_mins: 1`.
  RT warehouses are created STOPPED; Serverless PRO warehouses start on create.
- RT autoscaling knob is `reyden_cluster_size_multiplier` (REST only). RT can't read: synced tables,
  system tables, default-storage tables, external tables; no Genie, no SQL job tasks; Statement Execution API only.
- Alerts v2 creation does not validate the query; Genie Agent creation does (tables must exist), so the deploy runs a
  setup job (`job_runs`, the dbsql_workshop pattern) that builds them before the bundle creates the Genie Agent.
- Genie Code job task (`genie_task.configuration_id`) is UI-only → done as a customer mission.
- Apps MEDIUM = 0.5 DBU/h, billed continuously while running → app must self-sleep.
- Serverless notebooks default to an old environment; jobs pin `environment_version` and `databricks-sdk`.
- Preinstalled `databricks` CLI on serverless refuses non-terminal use; GitHub/PyPI egress works, so START_HERE
  downloads a pinned CLI into `/tmp` to run `bundle deploy` (fallback: Git folder **Deploy** button).
- `system.billing.*` is account-wide in shared accounts → always filter by `workspace_id` + tags.
