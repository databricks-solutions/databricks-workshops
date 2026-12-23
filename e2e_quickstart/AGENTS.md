# AGENTS.md — instructions for coding agents working on the Databricks End-to-End Quickstart

Applies to Genie Code CLI, Claude Code, Codex, Cursor and other agents opened in this repo.
Genie Code *in the workspace* loads the same skills straight from the Git folder (Customizations → Skills → Add from
workspace folder → `<git folder>/e2e_quickstart/.agents/skills`); nothing is installed.

## What this repo is
A self-guided Databricks End-to-End Quickstart for a fictional retailer, Lakeshore Outfitters, with a 30-day
experience that typically uses around $1,000 at list price. A Declarative Automation Bundle (`databricks.yml`,
`resources/*.yml`) deploys infra (its setup job `launchpad-00-setup` runs during the deploy, so the bundle's Genie
Agent has its tables); the `launchpad-01-launch` job loads the history and provisions the rest, either in one run or
as the five chapters of the guided build (`src/launchpad/chapters.py`, START_HERE's chapter cells, skill
`launchpad-start`). The developer reference is `docs/CONTRACTS.md`.

Bundle resources deploy as `[e2e_quickstart] <name>` (for example `[e2e_quickstart] launchpad-01-launch`). The
instructions below use the short names. The schema is `e2e_quickstart_launchpad`.

## Ground rules
1. **Find the deployment first.** In the workspace: `from launchpad import context; ctx = context.show()` (every
   skill's Step 0; it finds the deployment through the launch job, then reads the state file). On a laptop:
   `uv run launchpad context -p <profile>`. It prints every resource id, the chapters and missions done, and the
   next step. The state file itself is `/Volumes/<catalog>/e2e_quickstart_launchpad/state/launchpad_state.json`.
2. **Name and tag everything you create**: names start with `launchpad` or `Quickstart`; tag
   `launchpad=<demo_id>` and `launchpad_module=<module>`. Register non-bundle resources in the state
   `registry` (`launchpad.state.register(...)`) so TEARDOWN removes them.
3. **Keep spend low**: smallest sizes, auto-stop ≤ 5 min, scale-to-zero, no polling loops against
   warehouses, no always-on endpoints. Check spend with the `launchpad-finops` skill before anything expensive.
4. **Never touch resources that aren't the Quickstart's.** Destructive actions only via `launchpad.teardown`
   (dry-run first) and only when the user explicitly asks.
5. **Use the shared library** in `src/launchpad` (`api.run_sql`, `api.call`, `state`, `config`) instead of
   re-implementing REST calls. Package code must stay Python 3.10-compatible and import without Spark.
6. **Verify your work** with the mission checkpoints: run `src/notebooks/ops/verify` with `mission=<Mx>`.

## Common tasks → skills (`.agents/skills/`)
| Task | Skill |
|---|---|
| Get started, deploy, build the five chapters, "continue", "where am I" | `launchpad-start` |
| Orientation, conventions, where things are | `launchpad-guide` |
| Add/modify pipeline tables | `launchpad-pipeline` |
| Lakehouse//RT vs Serverless SQL, query-history analysis | `launchpad-warehouse-fit` |
| Spend, budget, guardrails | `launchpad-finops` |
| Daily ops brief (Genie Code job task) | `launchpad-ops-brief` |
| Map your own tables (real data) | `launchpad-byod` |
| Improve the Genie Agent | `launchpad-genie-agent` |
| Lakebase queries, branches, synced tables | `launchpad-lakebase` |
| Dashboards | `launchpad-dashboard` |
| Remove everything | `launchpad-teardown` |
| Suggest further-exploration prompts (`prompts/explore/`) | `launchpad-explore` |
| The areas those prompts go deeper in | `launchpad-ingestion`, `launchpad-jobs`, `launchpad-sql`, `launchpad-alerts`, `launchpad-app`, `launchpad-ai`, `launchpad-governance` |

Every skill starts with **Step 0 · Load this deployment** (`docs/CONTRACTS.md` §11): it imports `launchpad.context`
from the skill's own repo folder, so the skills carry no rendered values and work before anything is deployed.
In a skill, write `<catalog>`, `<schema>` and `ctx["key"]` (or `{ctx["key"]}` in SQL and prose) for the values.

## Dev loop
```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest tests/unit -q                       # unit tests (no workspace)
databricks bundle validate --var catalog=<c> --var notification_email=<e>
./scripts/launchpad deploy -p <profile> --catalog <c> --email <e>
./scripts/launchpad context -p <profile>          # what the skills see after Step 0
./scripts/launchpad chapter -p <profile> 1         # one chapter of the guided build (1-5)
uv run --no-sync python scripts/build_notebooks.py   # after editing START_HERE/TEARDOWN cells or src/launchpad/chapters.py
```

Tests: `tests/unit` needs no workspace and covers config, naming, SQL fingerprinting, RT compatibility rules, fit
classification, cost math, the BYOD validator, teardown planning and the consistency checks. `tests/integration` runs
against a live workspace (`DATABRICKS_CONFIG_PROFILE`): deploy, launch, every mission checkpoint, a daily run, fit,
teardown, then zero remaining resources. Genie Code itself runs in the workspace UI and is not automated.
