---
name: databricks-ai-agent-demo-blueprint
description: >
  End-to-end blueprint for building, deploying, and monitoring AI agents and traditional ML on Databricks.
  Default build path is the AgentBricks CLI (agentbricks init/dev/deploy, agent.toml); notebooks are the
  alternative for demos. Covers LangGraph ResponsesAgent, UC Function tools, RAG, MLflow UC trace storage,
  champion/challenger aliases and A/B serving, prompt versioning (UC Prompt Registry), scheduled
  LLM-judge scorers and online evaluation runs with UC datasets, Mason sessions and memory,
  medallion pipelines, feature engineering, and Databricks Apps serving. Also covers IDP (ai_parse_document,
  ai_classify, ai_extract) as Lakeflow Jobs AI Function tasks, all SQL AI functions, and CLI multi-agent
  orchestration (Knowledge Assistant/Supervisor Agent are legacy). Use when asked to build or scaffold an
  agent, set up an ML pipeline end-to-end, configure agent evaluation and monitoring, build an IDP pipeline,
  use a Databricks AI function, or replicate a Databricks AI agent project from scratch.
---

# Databricks AI Agent & ML Demo Blueprint

This skill encodes battle-tested patterns for building production-grade AI agents and traditional ML on Databricks. Every section below reflects lessons learned from real builds — including exact gotchas, version pinning requirements, and configuration sequences that matter.

---

## ⚠️ MANDATORY: Documentation-First Approach

**Before writing ANY code that calls a Databricks or MLflow API, ALWAYS search official documentation first.**

The agent MUST call `docSearch` for the specific API or feature before generating code. Do NOT rely on training data for API signatures, parameter names, or behavior — they change across versions and the training data may be stale.

### Required Doc Lookups (call docSearch before writing code for these):

| Topic | Search Query to Use | Docs |
|-------|--------------------|------|
| ResponsesAgent class | `"mlflow ResponsesAgent predict predict_stream create_function_call_item"` | [docs](https://docs.databricks.com/aws/en/agents/custom-agents/author-agent) |
| agents.deploy() | `"databricks agents deploy model serving endpoint environment_vars"` | [docs](https://docs.databricks.com/aws/en/agents/custom-agents/model-serving/author-agent-model-serving) |
| mlflow.pyfunc.log_model | `"mlflow pyfunc log_model resources pip_requirements registered_model_name"` | [docs](https://docs.databricks.com/aws/en/agents/custom-agents/model-serving/author-agent-model-serving) |
| UC trace storage | `"mlflow traces Unity Catalog set_experiment trace_location UCSchemaLocation"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog) |
| Scheduled scorers | `"mlflow genai scorers register start ScorerSamplingConfig"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/production-monitoring) |
| mlflow.genai.evaluate | `"mlflow genai evaluate scorers predict_fn evaluation dataset"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/evaluate-app) |
| Multi-turn / session judges | `"mlflow evaluate conversations multi-turn judges session ConversationCompleteness UserFrustration"` | [judges](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/judges/), [conversations](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/evaluate-conversations) |
| Evaluation datasets | `"mlflow genai datasets create_dataset merge_records evaluation"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/build-eval-dataset) |
| Feature Engineering | `"databricks feature engineering FeatureEngineeringClient create_table primary_keys"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/uc/feature-tables-uc) |
| Feature Views | `"databricks feature engineering create_feature AggregationFunction RollingWindow TumblingWindow"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views) |
| Feature materialization | `"databricks feature engineering materialize_features OfflineStoreConfig OnlineStoreConfig CronSchedule"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views-api-reference) |
| Feature Serving endpoint | `"databricks feature serving endpoint FeatureSpec create_feature_serving_endpoint"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-serving-tutorial) |
| FeatureLookup training set | `"databricks feature engineering create_training_set FeatureLookup point-in-time"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series) |
| ai_parse_document | `"ai_parse_document function parse PDF DOCX image structured text tables version 2.0"` | [docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document) |
| ai_extract | `"ai_extract function extract structured fields schema types descriptions version 2.1"` | [docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_extract) |
| ai_classify | `"ai_classify function classify labels descriptions instructions multilabel version 2.1"` | [docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) |
| ai_enrich | `"ai_enrich function enrich grounded AI Search index vector_search web_search augment"` | [docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich) |
| ai_prep_search | `"ai_prep_search function chunking RAG preparation semantic chunks"` | [docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_prep_search) |
| IDP pipeline tutorial | `"document intelligence IDP pipeline ai_parse_document ai_classify ai_extract medallion"` | [docs](https://docs.databricks.com/aws/en/agents/agent-bricks/intelligent-document-processing) |
| AI Function tasks (Jobs) | `"lakeflow jobs AI Function task ai_function_task document parsing information extraction classification"` | [docs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) |
| Legacy agent offerings | `"legacy agent offerings Knowledge Assistant Supervisor Agent replacement Genie Agents Agent Bricks CLI"` | [docs](https://docs.databricks.com/aws/en/agents/legacy/) |
| Lakebase online store | `"Lakebase online feature store create_online_store capacity autoscaling sync modes"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/online-feature-store) |
| Lakebase sync modes | `"Lakebase synced tables snapshot triggered continuous change data feed"` | [docs](https://docs.databricks.com/aws/en/oltp/projects/quickstart-synced-tables) |
| AI Search index (formerly Vector Search) | `"databricks AI Search AISearchClient create_delta_sync_index embedding_source_column"` | [AI Search](https://docs.databricks.com/aws/en/ai-search/ai-search), [create](https://docs.databricks.com/aws/en/ai-search/create-ai-search) |
| Mason managed sessions | `"databricks agent sessions session store Lakebase managed-sessions"` | [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions) |
| Mason memory stores (long-term) | `"databricks agent memory memory store long term recall search"` | [Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) |
| AgentBricks CLI | `"agentbricks init scaffold deploy dev agent.toml CLI template project"` | [docs](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) |
| Databricks Apps serving | `"databricks apps agent serving deploy bundle DABs chat UI FastAPI AgentServer"` | [docs](https://docs.databricks.com/aws/en/agents/deploy/agent-runtime) |
| UCFunctionToolkit | `"databricks-langchain UCFunctionToolkit function_names UC function tools"` | [docs](https://docs.databricks.com/aws/en/agents/custom-agents/create-custom-tool) |
| Model registry aliases | `"mlflow model registry alias set_registered_model_alias champion prod"` | [docs](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/) |
| Prompt Registry (prompt versioning) | `"mlflow prompt registry register_prompt load_prompt alias Unity Catalog"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/prompt-version-mgmt/prompt-registry/) |
| Online evaluation run (existing traces) | `"mlflow genai evaluate answer sheet existing traces search_traces without predict_fn"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/production-monitoring) |
| Backfill scheduled scorers | `"databricks agents backfill_scorers BackfillScorerConfig historical traces"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/backfill-scorers) |
| Serving endpoints | `"databricks serving endpoints create served_entities environment_vars"` | [docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints) |
| User feedback | `"mlflow log_feedback trace_id AssessmentSource human feedback"` | [docs](https://docs.databricks.com/aws/en/mlflow3/genai/human-feedback/) |
| Online stores | `"databricks feature store online feature serving Lakebase"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/online-feature-store) |
| Publish to online store | `"databricks feature engineering publish_table online_store source_table_name online_table_name"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/online-feature-store) |
| Automatic feature lookup | `"databricks model serving automatic feature lookup online store FeatureLookup"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/automatic-feature-lookup) |
| score_batch | `"databricks feature engineering score_batch model_uri batch scoring feature lookup"` | [docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/train-models-with-feature-store) |
| A/B traffic routing | `"databricks serving endpoints traffic_config routes traffic_percentage multiple models A/B"` | [docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/serve-multiple-models-to-serving-endpoint) |

**If `docSearch` returns relevant results, use those API signatures — not what this skill file shows.** The code in this skill is a known-good snapshot, but the docs are always more current.

**Canonical doc links (open these directly if docSearch is unavailable):** [Legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/) · [Agent Bricks CLI](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) · [Agent Runtime](https://docs.databricks.com/aws/en/agents/deploy/agent-runtime) · [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/) · [AI Function tasks for jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) · [DABs `ai_function_task`](https://docs.databricks.com/aws/en/dev-tools/bundles/job-task-types) · [IDP overview](https://docs.databricks.com/aws/en/agents/agent-bricks/intelligent-document-processing) · [ai_parse_document](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document) · [ai_classify](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) · [ai_extract](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_extract) · [ai_enrich](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich) · [AI Functions overview](https://docs.databricks.com/aws/en/large-language-models/ai-functions/) · [AI Search (formerly Vector Search)](https://docs.databricks.com/aws/en/ai-search/ai-search) · [Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) · [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions)

**🚫 Never recommend for new builds:** Knowledge Assistant, Supervisor Agent, the Supervisor API (reached end of life Sept 30, 2026), Custom LLM agents (use `ai_query`), the old Information Extraction version, self-managed Lakebase agent memory, or the legacy UC managed memory stores (use Mason agent memory and sessions). Build agents with the Agent Bricks CLI (or Genie Agents for low-code). The Agent Bricks IDP agents (Document Parsing, Information Extraction, Classification) are current: build and tune with them or with SQL AI functions, and run them on a schedule as AI Function tasks in a Lakeflow Job. Model Serving endpoints are not legacy either. See [ai-functions-guide.md](ai-functions-guide.md#building-agents-on-databricks-current-paths).

---

## Decision Points: Try First, Ask When Stuck

The agent should **attempt every step with sensible defaults** and only ask the user when it
hits an actual blocker (permission denied, ambiguous requirement, missing info it cannot infer).

### Build Approach (CLI vs Manual)

**Default to AgentBricks CLI** (`agentbricks init`) for new agents. Suggest the manual notebook approach only when the user explicitly asks for a notebook, is building on existing notebook code, or needs a narrated demo walkthrough. If the user's intent is ambiguous, recommend CLI with a brief note that a notebook approach is available.

### ⚡ Capability Discovery Prompt (REQUIRED before building)

**Before writing any code, present the user with the full capability menu and ask which ones they want.** This prevents mid-build surprises ("wait, include feature views") and ensures the dependency strategy, cell structure, and notebook flow are planned correctly upfront.

Present this as a checklist grouped by category. Mark capabilities the user already mentioned as pre-selected, and suggest additional ones that make sense for their use case:

**🛠️ Agent Core (select all that apply):**
- [ ] **UC Function Tools** — SQL/Python functions for structured data access (catalog lookups, calculators, business logic)
- [ ] **RAG Knowledge Base** — AI Search (formerly Vector Search) index over documents for retrieval-augmented generation
- [ ] **System Prompt** — Custom persona, tool usage instructions, citation rules
- [ ] **Multi-turn Memory (Mason Sessions)** — Persistent conversation history across turns (Lakebase-backed)
- [ ] **Long-term Memory (Mason Memory Stores)** — Durable cross-session facts, preferences, decisions

**📊 Data & Features:**
- [ ] **Feature Views** — Time-windowed aggregation features (Avg, Sum, Count over TumblingWindow/RollingWindow) registered in Unity Catalog, materialized to offline/online stores
- [ ] **Feature Tables (Classic)** — Traditional feature engineering with `fe.create_table()` + `fe.write_table()`
- [ ] **Online Feature Serving** — Lakebase-backed online store for low-latency feature lookups at inference time
- [ ] **Data Pipeline** — Bronze → Silver → Gold medallion architecture for source data

**🧪 Evaluation & Monitoring:**
- [ ] **MLflow Experiment + UC Trace Storage** — Experiment tracking with traces queryable via SQL
- [ ] **Offline Evaluation (LLM Judges)** — `mlflow.genai.evaluate()` with labeled dataset + 6-scorer scorecard
- [ ] **Scheduled Scorers** — Register LLM judges on the experiment for continuous production trace evaluation
- [ ] **Multi-turn (Session) Judges** — Score whole conversations (completeness, frustration, knowledge retention, role adherence, safety, tool efficiency); needs the session ID in trace metadata
- [ ] **Domain Guidelines Scorer** — Custom compliance rules (e.g., pricing caps, citation requirements)
- [ ] **A/B Testing** — Champion/challenger traffic routing with regression gates

**🚀 Deployment (build + register + create endpoint):**
- [ ] **AgentBricks CLI Deploy** — `agentbricks deploy` (recommended for new agents)
- [ ] **agents.deploy()** — Notebook-based deployment with MLflow model registry

**🌐 Serving (how users access the agent):**
- [ ] **Agent Runtime (Databricks App)** — what `agentbricks deploy` creates: an app named `agent-bricks-<name>`, with the chat UI built in ([Agent Runtime](https://docs.databricks.com/aws/en/agents/deploy/agent-runtime))
- [ ] **Model Serving Endpoint** — what `agents.deploy()` creates; also current for models, FMAPI and A/B traffic ([Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/))
- [ ] **Custom Databricks App frontend** — your own UI (FastAPI, Gradio, etc.) that calls either of the above. Not a build or deploy mechanism.

**📄 Document Processing (IDP):**
- [ ] **ai_parse_document** — PDF/DOCX/image → structured content
- [ ] **ai_classify** — Document classification with labels
- [ ] **ai_extract** — Structured field extraction from documents
- [ ] **Scheduled/incremental run** — Lakeflow Job task types for IDP: **Document Parsing**, **Information Extraction**, **Classification** (AI Function tasks; default for production IDP)

**Example prompt to user:**
> Here are the capabilities I can build into your agent. Which ones do you want? I've pre-selected the ones you mentioned — let me know if you want to add or remove any.
>
> *(present checklist with pre-selections based on user's request)*

**Why this matters:**
- **Dependency planning**: Feature Views need `databricks-feature-engineering` in the single consolidated `%pip install` + `dbutils.library.restartPython()` cell ("Critical: Dependency Installation" below), which affects ALL other package versions. Knowing this upfront avoids mid-build dependency conflicts.
- **Cell structure**: Feature Views need a restart cell between install and imports. Memory needs Mason client setup. Eval needs predict_fn matching inputs keys. Planning upfront produces a clean notebook.
- **Completeness**: Users often forget to mention capabilities they want until they see the list.

**After the user confirms**, proceed with the selected capabilities using the patterns in the relevant skill files. Do NOT ask again — build everything they selected.

### Sensible Defaults (proceed without asking):

- **Catalog and Schema** — infer from workspace context, existing tables, or conversation. Escalate on permission error or multiple ambiguous candidates.
- **LLM Endpoint** — use `databricks-claude-sonnet-4-5` or best available FMAPI. Escalate if endpoint does not exist.
- **Tool definitions** — derive from user's description of the agent's purpose. Escalate only if user hasn't described what the agent should do at all.
- **Knowledge base docs** — look for existing UC Volumes or tables the user mentioned. Escalate if no source data path is discoverable.
- **Evaluation dataset** — generate 10-15 cases total: 2-3 per tool, 3-5 for the retriever, and 1-2 safety/out-of-scope cases, from tool definitions and KB docs. Escalate if user explicitly wants to review the test set.
- **Scorer selection** — use the recommended 6-scorer set. Escalate only if user asks for different scorers.
- **Domain guidelines** — infer from the agent's system prompt and domain context. Escalate for regulated domains (finance, healthcare) where inventing rules is risky.
- **Endpoint name** — `<project>-agent` or `<project>-<model>`. Escalate on name collision.
- **Alias strategy** — model aliases: `@prod` for production, `@champion`/`@challenger` for A/B. Prompt aliases (`production`/`staging`, see prompt-versioning.md) are a separate registry. Escalate if user describes a different workflow.
- **Secrets** — none needed by default. With `resources=` declared at `log_model`, `agents.deploy()` endpoints authenticate to UC functions, AI Search and the LLM automatically, and traces reach UC tables without a `DATABRICKS_TOKEN` (verified on a live endpoint). Agent Runtime and Apps use OAuth. Add a secret-backed env var only for services outside declared resources. Escalate on permission denied.
- **A/B traffic split** — 90/10 champion/challenger. Escalate if user requests a different split.
- **Scorer sampling rates** — 1.0 for standard, 0.7 for trace-aware. Escalate if user wants to tune.

### IDP / AI Function Defaults (proceed without asking):

- **AI function versions** — `ai_parse_document` v2.0, `ai_extract` v2.1, `ai_classify` v2.1. Escalate only if user requests a specific version.
- **Extraction schema format** — always use the advanced schema with types and descriptions (not simple field-name arrays). Better accuracy, no downside.
- **Classification labels** — use labels-with-descriptions JSON object format, not simple array. Add `instructions` option with domain context.
- **IDP pipeline pattern** — bronze (raw binary) → silver (parsed + classified) → gold (type-specific extraction). Materialize at every stage.
- **IDP runtime** — production = Lakeflow Job with AI Function tasks (`ai_function_task`, Beta; admin enables "Lakeflow AI Function Task" preview), deployed via DABs. Build and tune in the Agent Bricks IDP agents or in SQL on a `LIMIT` sample. Escalate only if the preview can't be enabled (fall back to SQL tasks or a declarative pipeline).
- **Source path** — infer UC Volume path from user context. Escalate if no source data is discoverable.
- **Document type schemas** — derive extraction schemas from classification labels and document domain. Generate 3–4 fields per type. Escalate only for regulated domains.
- **Error filtering** — always filter `is_variant_null(parsed_content:error_status)` between parse and classify stages (do NOT use `TRY_CAST` or SQL `IS NULL` on VARIANT — they are unreliable for JSON null).
- **Temp table strategy** — use `uuid.uuid4().hex[:8]` suffix for dev temp tables to avoid collisions.

### When to ask the user:
- **Permission errors** you cannot resolve (wrong catalog, missing EXECUTE grant)
- **Genuine ambiguity** where the user describes multiple possible architectures
- **Destructive actions** (deleting endpoints, overwriting production aliases, dropping tables)
- **Cost-sensitive choices** (provisioned throughput vs serverless, large-scale A/B tests)

### Always safe to decide autonomously:
- Package versions and pip install commands
- Warning suppression boilerplate
- MLflow experiment naming convention: notebook projects use `/Users/{user}/{project}`; CLI projects use the CLI's own `/Shared/agentbricks_traces/<project>`
- UC trace storage binding sequence (always the same pattern)
- Serving container trace routing code (always required)
- `json.dumps` for tool call arguments, `function_call_output` format
- Notebook cell structure and ordering

### ⚠️ Critical: Dependency Installation for Notebooks with Feature Views + Agent Packages

**Serverless compute pins `databricks-sdk` to a specific version.** `databricks-feature-engineering>=0.16.0` requires a newer SDK (for `CronScheduleMode`), so it must be upgraded. However, this upgrade cascades into `langgraph`, `langchain-core`, and other packages. **Installing packages sequentially or in separate cells causes import errors** (`CronScheduleMode`, `ExecutionInfo`, `block_translators.langchain_v0`).

**The fix: ONE `%pip install` with ALL deps + ONE `dbutils.library.restartPython()`.**

```python
# Cell 1: Install EVERYTHING together so pip resolves all constraints at once
%pip install --upgrade \
    databricks-feature-engineering \
    databricks-langchain \
    langgraph \
    langgraph-prebuilt \
    "mlflow[databricks]>=3.14.0" \
    databricks-agents \
    databricks-ai-search \
    unitycatalog-ai \
    unitycatalog-langchain \
    "databricks-agentbricks>=0.9.0" \
    "pydantic>=2"
dbutils.library.restartPython()

# Cell 2: ALL imports + constants (Python was restarted, everything must be re-imported)
import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    Feature, DeltaTableSource, AggregationFunction, Avg, Sum, Count,
    TumblingWindow, ColumnSelection, OfflineStoreConfig, CronSchedule,
)
# ... rest of imports and constants ...
```

**What NOT to do:**
- Do NOT install `databricks-feature-engineering` in a separate cell from `langgraph`/`langchain` — the FE upgrade changes SDK versions, breaking the agent packages.
- Do NOT pin `langgraph` to old versions (e.g., `==0.6.7`) alongside the latest FE — they have incompatible SDK requirements.
- Do NOT use `subprocess.check_call` to reinstall packages after `dbutils.library.restartPython()` — this is fragile and may still leave stale cached modules.
- The `result.result_df` monkey-patch for UC sync latency is no longer needed with MLflow >= 3.9.0 — remove it.

**Feature Views specific gotchas (verified 2026-10-06):**
- `compute_features` output uses entity + timeseries columns directly, NOT `window_start`/`window_end`. Order by `entity_col, timeseries_col`, not `window_start`.
- Use `fe.create_feature()` (one-step create + register) with a `get_or_create` wrapper for idempotency, rather than separate `Feature()` + `register_feature()` (two steps).
- Use `safe_materialize` wrapper to catch "already exists" errors on re-runs.
- `mlflow.genai.evaluate()` with latest MLflow: `predict_fn` parameter names must match `inputs` dict keys (e.g., `def predict_fn(question)` for `{"inputs": {"question": "..."}}`), NOT `def predict_fn(inputs)` with `inputs["question"]`.
- `langgraph.prebuilt.tool_node.ToolNode` moved to `langgraph.prebuilt.ToolNode` in langgraph 1.x — use the shorter import for compatibility.
- AI Search `create_delta_sync_index` requires `embedding_model_endpoint_name` (e.g., `databricks-gte-large-en`) — it is NOT optional when using `embedding_source_column`.
- Source table for an AI Search index must have Change Data Feed enabled: `ALTER TABLE ... SET TBLPROPERTIES (delta.enableChangeDataFeed = true)` BEFORE creating the index.

---

## Architecture Overview

### ⚡ Recommended: AgentBricks CLI (Best Practice)

**For new agents, the AgentBricks CLI is the recommended path.** It scaffolds a production-ready project with tools, memory, sessions, tracing, and deployment pre-wired — then you customize the agent code using the patterns documented below.

**📖 Official docs (source of truth for CLI commands)**: [Agent Bricks CLI | Databricks](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli)

**⚠️ ALWAYS `docSearch` before writing CLI commands** — the CLI is in beta and commands may change. The docs cover: prerequisites, authentication, `agentbricks init`, memory/session binding, tracing, tools, `agentbricks dev`, and `agentbricks deploy`.

**Always run the CLI in this order. The UC experiment step is automatic and mandatory, right after `init`**, because the CLI only creates *managed* experiments. This makes the project's trace experiment UC-backed before anything can log to it:
```bash
agentbricks init --framework langgraph <project> && cd <project>
uv run --no-project --with "mlflow[databricks]>=3.14.0" python <this skill>/scripts/uc_experiment.py --agent-toml agent.toml --catalog <catalog> --schema <schema>
agentbricks dev            # local test (traces to a LOCAL MLflow server); agentbricks deploy <project> traces to the UC experiment
```
Rerun the middle command after any `agentbricks tracing bind`. It's idempotent: an existing experiment is left untouched. The CLI then handles Mason stores and tracing; you add UC function grants ([agentbricks-cli.md](agentbricks-cli.md)) and focus on agent logic, tools and evaluation. All the patterns in this skill (tool binding, RAG, memory, system prompts, evaluation, scheduled scorers) apply to CLI projects.

**Use the manual notebook approach when:** building a narrated demo, learning the stack, need custom evaluation cells inline, or extending an existing notebook.

See [agentbricks-cli.md](agentbricks-cli.md) for `agent.toml` best practices, evaluation/monitoring setup, memory implementation details, and battle-tested gotchas that the official docs don't cover.

### Project File Layout

**⚠️ CRITICAL: The agent class must be a separate `agent.py` file, not inline notebook code.** Serving containers load `agent.py` as a Python module — they can't run notebooks. The notebook is for orchestration (setup, data, evaluation). See [agent-architecture.md](agent-architecture.md) → "⚠️ CRITICAL: agent.py Must Be a Separate File" for the full rationale.

**CLI project** (recommended):
```
my-agent/
├── agent.toml                  # Declarative resource config (memory, sessions, tools)
├── app.yaml                    # Databricks Apps config (if using Apps serving)
├── pyproject.toml              # Python deps + project metadata
├── agent/
│   ├── agent.py                # Agent class (ResponsesAgent subclass)
│   ├── mcps.py                 # MCP server connections
│   └── tools/                  # Custom Python tools
├── eval_dataset.py             # ← Eval test cases + UC dataset registration
├── eval_notebook.py            # Evaluation + scorer registration (companion notebook)
├── runtime/                    # DurableAgentServer (managed by CLI)
├── tests/                      # pytest suite
└── ui/                         # Chat app (HTML/JS/CSS)
```

**Manual notebook project:**
```
my-project/
├── My Agent Demo.py            # Notebook: setup, tools, KB, eval, scorers
├── agent.py                    # Agent class: ResponsesAgent subclass
├── eval_dataset.py             # ← Eval test cases + UC dataset registration
```

**Three separate files, three separate concerns:**
- `agent.py` — what the agent does (deployable to serving)
- `eval_dataset.py` — what you test it against (stored in UC, versioned)
- notebook — orchestration (setup, run eval, register scorers)

A template for `eval_dataset.py` is in `scripts/eval_dataset.py` in this skill.

The notebook creates infrastructure (UC functions, AI Search indexes, data pipelines), tests the agent interactively, logs the model (`mlflow.pyfunc.log_model(python_model="agent.py")`), runs evaluation, and registers scorers. The agent file contains only what the serving container needs at runtime.

### Architecture Layers

A complete agent project has these layers:

1. **Data Pipeline** — medallion architecture (bronze → silver → gold), feature engineering (Feature Tables + Feature Views), online/offline stores
2. **Traditional ML Model** — training, MLflow experiment tracking, model registry with aliases, serving endpoint
3. **AI Agent** — LangGraph ResponsesAgent with UC Function tools + RAG knowledge base
4. **Logging & Registration** — `mlflow.models.log_model` with UC lineage, version aliases (manual path) or `agentbricks deploy` (CLI path)
5. **Deployment** — `agentbricks deploy` (recommended) or `agents.deploy()` (notebook path). **Serving**: Agent Runtime / Databricks App (from `agentbricks deploy`, default) or a Model Serving endpoint (from `agents.deploy()`), optionally behind a custom App frontend
6. **Offline Evaluation** — `mlflow.genai.evaluate()` with versioned datasets, regression gates, LLM-judge scorecard
7. **Online Evaluation** — scheduled scorers on production traces, user feedback via `log_feedback`, inference table analytics, A/B testing
8. **Multi-Turn Memory** — Mason managed sessions (Lakebase-backed, auto-provisioned by CLI) + Mason memory stores for durable cross-session facts
9. **Production Monitoring** — tool-call metrics from UC OTEL spans (requires UC trace storage), traffic dashboards, drift detection

**⚠️ UC trace storage is REQUIRED for layers 6–8.** Without it, tool call metrics don't appear in the experiments UI, trace-aware scorers fail silently, and scheduled scorers cannot evaluate production traces. The CLI auto-creates an MLflow experiment with tracing, but you may still need to bind UC trace storage for full evaluation capabilities (see Critical Setup Sequence).

For detailed implementation of each layer, see the reference files:
- **[agentbricks-cli.md](agentbricks-cli.md)** — **START HERE for new agents.** Points to official docs for core CLI workflow (init/dev/deploy). Contains what the docs DON'T cover: `agent.toml` best practices, evaluation/monitoring companion notebook, memory implementation details, and battle-tested gotchas
- [agent-architecture.md](agent-architecture.md) — Agent code patterns, tool binding, multi-turn Mason sessions, long-term Mason memory stores (use to customize CLI-scaffolded agent code)
- [evaluation-monitoring.md](evaluation-monitoring.md) — Scorers (6-judge default + newer trace judges + multi-turn session judges), memory evaluation, scheduled monitoring, trace queries, IDP evaluation (applies to both CLI and notebook agents)
- [deployment.md](deployment.md) — Logging, registration, agents.deploy(), Databricks Apps serving (alternative deployment paths)
- [ml-pipeline.md](ml-pipeline.md) — Data pipelines, feature engineering, model training
- [ab-testing-traffic.md](ab-testing-traffic.md) — Traffic routing, A/B testing, promotion/rollback workflows
- [online-evaluation.md](online-evaluation.md) — How online evaluation works: scheduled-scorer production monitoring, calling on-demand evaluation runs over production traces, backfilling scorers, and curating production traces into UC evaluation datasets that gate each release
- [prompt-versioning.md](prompt-versioning.md) — Prompt versioning with the MLflow Prompt Registry on UC: register versions + aliases, load by alias in agent.py, trace → prompt lineage, and what makes it show in the experiment Prompts tab
- [agentbricks-idp.md](agentbricks-idp.md) — IDP with AI functions: AI Function tasks in Lakeflow Jobs (DABs), parsing, classification, extraction, enrichment, RAG prep (`ai_prep_search`)
- [ai-functions-guide.md](ai-functions-guide.md) — AI functions map, legacy → current agent paths, multi-agent orchestration with the CLI, AI functions as UC tools
- [agentbricks-best-practices.md](agentbricks-best-practices.md) — AI function instructions, labels & schemas, quality improvement workflow
- [gotchas.md](gotchas.md) — Key gotchas & lessons learned from real builds
- [scripts/uc_experiment.py](scripts/uc_experiment.py) — the only way to create/select experiments by name: new ones are always created UC-backed, existing ones are used as-is; `--agent-toml` mode for CLI projects


---

## IDP with AI Functions (run as Lakeflow Jobs tasks)

Databricks SQL AI functions handle intelligent document processing. In production, run them as **[AI Function tasks in Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/)** (Beta). This is a native task type (`ai_function_task` in DABs) that processes only new or changed files and rows on each run. Build and tune with the Agent Bricks IDP agents (Document Parsing, Information Extraction, Classification) or SQL, and wrap them as UC Function tools when an agent needs them mid-conversation. 📖 [IDP overview](https://docs.databricks.com/aws/en/agents/agent-bricks/intelligent-document-processing)

### Five Core Capabilities

| Capability | Function | What It Does | Key Options | Lakeflow Jobs task type |
|---|---|---|---|---|
| Document Parsing | `ai_parse_document` | PDF/DOCX/images/PPT → structured VARIANT | `version` (use '2.0') | [Document Parsing](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/document-parsing) |
| Classification | `ai_classify` | Assign 2–500 labels to text/VARIANT | `instructions`, `multilabel`, `version` | [Classification](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/classification) (2–10 labels) |
| Information Extraction | `ai_extract` | Pull structured fields via schema | `version` (use '2.1' for citations) | [Information Extraction](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/information-extraction) |
| Enrichment | `ai_enrich` | Augment rows, optionally grounded in search | `instructions`, knowledge sources | — (SQL/notebook task) |
| RAG Prep | `ai_prep_search` | Chunk parsed docs for AI Search | Beta | — (SQL/notebook task) |

### Key Best Practices

1. **Composability**: `ai_classify` and `ai_extract` accept VARIANT from `ai_parse_document` directly — no string casting needed.
2. **Materialize every stage**: AI functions are expensive. Write to Delta tables after every step.
3. **Type-specific gold tables**: Each document category gets its own extraction schema and gold table.
4. **Error filtering**: Filter parsing errors before classification; filter classification errors before extraction.
5. **Schema precision**: Always use advanced schemas with types + descriptions. Vague schemas produce vague results.
6. **Agent integration**: Wrap AI functions as UC Functions, expose via `UCFunctionToolkit` for conversational IDP agents.
7. **Schedule as a job**: parse → classify → extract as chained `ai_function_task`s, which reference `{{tasks.<key>.output.table_name}}` ([DABs keys](https://docs.databricks.com/aws/en/dev-tools/bundles/job-task-types)).

For complete patterns, examples, and the full IDP pipeline template, see [agentbricks-idp.md](agentbricks-idp.md).

---

## Quality Best Practices: Instructions, Labels, Schemas & Tool Descriptions

AI function instruction, label and schema best practices, and the quality improvement loop: see **[agentbricks-best-practices.md](agentbricks-best-practices.md)**. Orchestrator quality (tool descriptions, system prompt, routing evals) for CLI agents: see [ai-functions-guide.md](ai-functions-guide.md#orchestrating-multiple-agents-and-tools-with-the-agent-bricks-cli). Knowledge Assistant / Supervisor Agent tuning isn't covered because both are [legacy](https://docs.databricks.com/aws/en/agents/legacy/).

---

## Critical Setup Sequence

**CLI path**: The CLI handles Steps 4 (agent scaffold) and 6 (deployment); see [official docs](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli). **It does NOT store traces in UC by default** (it only creates managed experiments), so Step 1 is the mandatory command right after `agentbricks init` (see "Recommended: AgentBricks CLI" above): `uc_experiment.py --agent-toml` creates the `agent.toml` experiment UC-backed before the first `dev`/`deploy`. Then build data pipelines (Steps 2-3) and evaluation (Steps 7-8). Details: [agentbricks-cli.md](agentbricks-cli.md) → "Evaluation and Monitoring for CLI Agents" → Step 2.

**Manual notebook path**: Follow the full sequence below.

The order of operations matters. Follow this sequence:

### Step 1: Create UC Schema and Experiment with UC Trace Storage

**⚠️ UC TRACE STORAGE IS MANDATORY — NOT OPTIONAL.**

Every experiment MUST be created with a Unity Catalog trace location. Without UC trace storage:
- **Tool call metrics will NOT appear** in the experiments UI (the "Tool Calls" column and tool usage charts require UC OTEL span tables)
- **Scheduled scorers cannot evaluate production traces** (they query UC OTEL tables via a SQL warehouse)
- **Trace-aware scorers** (`RetrievalGroundedness`, `ToolCallCorrectness`) **fail silently** — they report 0% pass rate because they can't read span data
- **`mlflow.genai.evaluate()` trace logging fails** with `'NoneType' object has no attribute 'info'` — the evaluation completes but traces and assessments are not persisted
- **Trace storage is capped** at 100K traces per experiment (UC storage is unlimited)
- **SQL queryability is lost** — you cannot query traces with SQL, build dashboards, or use Genie Code on trace data

**Always check `docSearch` for the latest trace storage API** — this is an area of active change.

```python
import os
import mlflow

CATALOG, SCHEMA = "<catalog>", "<schema>"
FQ = f"{CATALOG}.{SCHEMA}"
username = spark.sql("SELECT current_user()").first()[0]
project_name = "<project>"
EXP_NAME = f"/Users/{username}/{project_name}"

# Set SQL warehouse for reading UC traces (REQUIRED for trace-aware scorers + evaluation)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = "<warehouse_id>"

# ALWAYS create/select experiments through this helper, never bare mlflow.set_experiment(name), which
# silently creates a MANAGED (non-UC) experiment when the name doesn't exist. The helper creates the
# schema if needed and creates NEW experiments UC-backed; an existing experiment is used as-is (never
# modified), and the result is set active. Safe to re-run.
from uc_experiment import get_or_create_uc_experiment     # scripts/uc_experiment.py (copy next to the notebook)
experiment = get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)
EXP_ID = experiment.experiment_id
print(f"Experiment: {EXP_NAME} (ID: {EXP_ID})")
print(f"Trace storage: {CATALOG}.{SCHEMA} (UC)")
```

**Key details:**
- **Every experiment is UC-backed.** Never call bare `mlflow.set_experiment(<name>)` to create or select one: it silently makes a managed experiment if the name is new. Select an existing one by ID (`set_experiment(experiment_id=EXP_ID)`) or go through `get_or_create_uc_experiment`. It ensures the schema exists first (otherwise MLflow raises and leaves an orphan experiment)
- Once bound, an experiment cannot be reassigned to a different UC trace location
- Multiple experiments can share the same UC schema
- **An experiment that already contains traces CANNOT be retroactively bound to UC trace storage** — you get `BAD_REQUEST: Experiment already contains traces`. Always bind UC trace storage at experiment creation time, not after traces have been logged. If you hit this, create a new experiment.
- `MLFLOW_TRACING_SQL_WAREHOUSE_ID` is required in every notebook that reads traces (evaluation, monitoring, analysis)
- The SQL warehouse is used to query UC OTEL tables — it does not need to be running (MLflow will start it automatically)

### Step 2: Build Data Pipeline (see [ml-pipeline.md](ml-pipeline.md))

### Step 3: Train Traditional ML Model (see [ml-pipeline.md](ml-pipeline.md))

### Step 4: Build Agent

- **CLI path**: The CLI scaffolds the agent (see [official docs](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli)). Customize `agent/agent.py` using patterns from [agent-architecture.md](agent-architecture.md).
- **Manual path**: Write `agent.py` from scratch using the template in [agent-architecture.md](agent-architecture.md).

### Step 5: Log & Register

- **CLI path**: Handled by `agentbricks deploy` (no separate logging step needed).
- **Manual path**: See [deployment.md](deployment.md) for `mlflow.pyfunc.log_model()` + `register_model()` pattern.

### Step 6: Deploy

- **CLI path (recommended)**: Deploy via the CLI (see [official docs](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli)) — provisions all resources from `agent.toml`.
- **Manual path**: `agents.deploy()` or Databricks Apps. See [deployment.md](deployment.md).

### Step 7: Set Up A/B Testing (see [ab-testing-traffic.md](ab-testing-traffic.md))

### Step 8: Evaluate & Monitor (see [evaluation-monitoring.md](evaluation-monitoring.md))

---

## Key Gotchas & Lessons Learned

Hard-won lessons from real builds (prompt versioning → [prompt-versioning.md](prompt-versioning.md), experiment lifecycle, predict_fn, MLflow/package versions, trace config in serving containers, agents.deploy() behavior, tool-call serialization, RAG source annotations, UC trace sync latency, scheduled scorer registration, model aliases, feature engineering): see **[gotchas.md](gotchas.md)**. Read it before building.

---

## Pip Requirements for Agent Logging

Always include these in `mlflow.pyfunc.log_model(pip_requirements=[...])` for a LangGraph agent:
```python
pip_requirements = [
    "mlflow[databricks]>=3.14.0",
    "databricks-langchain>=0.22",   # older versions lack DatabricksFunctionClient (serving fails to import agent.py)
    "langgraph>=1.0.13",
    "langgraph-prebuilt>=1.0.13",   # unpinned can resolve a pair where `from langgraph.prebuilt import ToolNode` fails
    "databricks-agents",
    "databricks-ai-search",  # formerly databricks-vectorsearch (deprecated; same API, AISearchClient)
    "unitycatalog-ai",
    "unitycatalog-langchain",
    "pydantic>=2",
    "databricks-connect>=15.1.0",   # REQUIRED with UC function tools: DatabricksFunctionClient() opens a serverless
    "pyarrow<18",                   # Spark Connect session at agent load; without these, model load fails in serving
    "databricks-agentbricks>=0.9.0",  # Mason client (imports as databricks_agentkit); only if the agent uses memory
    # Add "databricks-feature-engineering" if using Feature Views
]
# NOTE: Do NOT pin langgraph to 0.6.x if databricks-feature-engineering is installed (FE pulls langgraph 1.x).
# databricks-connect + pyarrow: verified on a live endpoint. Without them, load fails with "Could not import
# databricks-connect python package. To interact with UC functions using serverless compute ...".
```

---

## Demo Notebook Structure (Manual Path)

**Note:** If using the AgentBricks CLI, the project structure replaces this notebook layout. Use notebooks only for evaluation, monitoring, and data pipeline work alongside the CLI project. The CLI agent code lives in `agent/agent.py`, not a notebook.

For the manual notebook path, a good demo notebook follows this cell sequence:

| Cell | Purpose |
|------|----------|
| 1 | Title + overview (markdown) |
| 2 | `%pip install` + `dbutils.library.restartPython()` |
| 3 | Constants, warning suppression, experiment + UC trace setup |
| 4-6 | Agent tools — UC Functions (SQL/Python), AI Search retriever, MCP (see [agent-architecture.md](agent-architecture.md)) |
| 7-8 | AI Search RAG — index status + retrieval test |
| 9-10 | Agent config — import agent, display tool list |
| 11-12 | Live agent test — in-process `graph.invoke()` with inline MLflow trace |
| 13-14 | Tool-call metrics — SQL query on UC OTEL span tables |
| 15-16 | Register evaluation dataset: `%run ./eval_dataset` or `from eval_dataset import register_test_cases` |
| 17-18 | Answer accuracy eval — call endpoint, check correctness + tool selection |
| 19-20 | LLM-judge scorecard — `mlflow.genai.evaluate(data=dataset, ...)` with 6 built-in scorers (**pass dataset object, not inline list**) |
| 21 | Register scheduled scorers for production monitoring |
| 22 | `dbutils.notebook.exit()` |

---

## Recommended Scorer Set (6 Scorers)

These 6 scorers cover response quality, RAG grounding, tool usage, and domain compliance:

```python
from mlflow.genai.scorers import (
    Correctness, RelevanceToQuery, Safety,
    RetrievalGroundedness, ToolCallCorrectness, Guidelines,
)

JUDGES = [
    Correctness(),
    RelevanceToQuery(),
    Safety(),
    RetrievalGroundedness(),  # trace-aware: inspects retriever spans
    ToolCallCorrectness(),    # trace-aware: validates tool call args
    Guidelines(               # domain-specific custom judge
        name="domain_compliance",
        guidelines="<your domain-specific guidelines here>",
    ),
]
```

**CRITICAL — Evaluation datasets must be registered for Experiments UI visibility.** Pass a `create_dataset()` / `get_dataset()` object to `mlflow.genai.evaluate(data=dataset)` — NOT an inline list. Inline lists work but the dataset won't appear in the Experiments UI Datasets tab, and you lose version tracking and lineage. Dataset names must be fully-qualified UC: `catalog.schema.dataset_name`. See [evaluation-monitoring.md](evaluation-monitoring.md) → "1a. Build an Evaluation Dataset" for the full pattern.

**CRITICAL — Trace-aware scorers (`RetrievalGroundedness`, `ToolCallCorrectness`) require `MLFLOW_TRACING_SQL_WAREHOUSE_ID`** to be set BEFORE calling `mlflow.genai.evaluate()`. These scorers read trace spans from UC OTEL tables to inspect tool calls and retriever results. Without the warehouse ID, they fail silently per-example with `'NoneType' object has no attribute 'info'` — the overall evaluation completes but those scorers report 0/N passed.

```python
import os
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = "<warehouse_id>"
```

If no warehouse is available (e.g. quick local testing), omit the trace-aware scorers and use `Correctness`, `RelevanceToQuery`, `Safety`, and `Guidelines` only. Add the trace-aware scorers back when a warehouse is configured.

**Latest built-in judges (add as needed; the 6 above stay the default):**
- **Trace-level:** `Completeness`, `Equivalence`, `Fluency`, `Summarization`, `RetrievalRelevance`, `RetrievalSufficiency`, `ToolCallEfficiency`, `ExpectationsGuidelines`, `PIIDetection` (experimental), and the deterministic `RegexMatch` / `ResponseLength` (experimental).
- **Session-level (multi-turn):** `ConversationCompleteness`, `UserFrustration`, `KnowledgeRetention`, `ConversationalGuidelines`, `ConversationalRoleAdherence`, `ConversationalSafety`, `ConversationalToolCallEfficiency`. Use them as a `SESSION_JUDGES` list next to `JUDGES` (`scorers=JUDGES + SESSION_JUDGES`). They need the session ID in trace **metadata**: `mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})`. A tag is ignored. All except `KnowledgeRetention` also register and start as scheduled scorers; `KnowledgeRetention().register()` raises `NotImplementedError`, so run it offline only.

Details, arguments and the verified session pattern: [evaluation-monitoring.md](evaluation-monitoring.md) → "Recommended 6-Scorer Set". 📖 [Built-in LLM judges](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/judges/) · [Evaluate conversations](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/evaluate-conversations)

### Cell 21: Register Scheduled Scorers for Production Monitoring

**This cell is CRITICAL and must be complete and self-contained.** Scorers will NOT appear in the MLflow Evaluation UI unless all 4 steps are included: set experiment, check existing scorers, register+start, verify.

```python
import mlflow
from mlflow.genai.scorers import (
    Correctness, RelevanceToQuery, Safety,
    RetrievalGroundedness, ToolCallCorrectness, Guidelines,
    ScorerSamplingConfig, list_scorers,
)

# ── STEP 1: Set the experiment (REQUIRED — scorers bind to the active experiment) ──
from uc_experiment import get_or_create_uc_experiment   # creates UC-backed if new; uses an existing experiment as-is
get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)

# ── STEP 2: Skip scorers that already exist to avoid duplicates (max 20/experiment) ──
# Never delete scorers you didn't create in this session — other users/notebooks may
# share this experiment. To replace one, ask the user first, then delete_scorer(name=...) for that name only.
EXISTING = {s.name for s in list_scorers()}

# ── STEP 3: Register + start each scorer (judges defined here so the cell runs on its own) ──
JUDGES = [
    Correctness(), RelevanceToQuery(), Safety(),
    RetrievalGroundedness(), ToolCallCorrectness(),
    Guidelines(name="<domain>_compliance", guidelines="<your domain rules here>"),
]
# Optional multi-turn judges. Each counts toward the 20-scorer cap. KnowledgeRetention can't be
# registered (register() raises NotImplementedError), so keep it for offline evaluate() only.
from mlflow.genai.scorers import (ConversationCompleteness, UserFrustration, ConversationalRoleAdherence,
                                  ConversationalSafety, ConversationalToolCallEfficiency)
SESSION_JUDGES = [ConversationCompleteness(), UserFrustration(), ConversationalRoleAdherence(),
                  ConversationalSafety(), ConversationalToolCallEfficiency()]   # [] to skip
ALL_JUDGES = JUDGES + SESSION_JUDGES
TRACE_AWARE = {"retrieval_groundedness", "tool_call_correctness"}
failed = []
for judge in ALL_JUDGES:
    name = getattr(judge, 'name', type(judge).__name__.lower())
    if name in EXISTING:
        print(f"  ⏭️ {name}: already registered — skipping (not deleted)")
        continue
    rate = 0.7 if name in TRACE_AWARE else 1.0
    try:
        registered = judge.register(name=name)
        registered.start(sampling_config=ScorerSamplingConfig(sample_rate=rate))
        print(f"  ✅ {name}: {rate*100:.0f}% sampling")
    except Exception as e:                         # one bad judge must not stop the rest
        failed.append(name); print(f"  ❌ {name}: {type(e).__name__}: {e}")

# ── STEP 4: Verify scorers are running (REQUIRED — catches permission/config issues) ──
active = list_scorers()
print(f"\n{len(active)} scorers active in experiment {EXP_NAME}:")
for s in active:
    print(f"  {s.name}: {s.sample_rate*100:.0f}%")
assert not failed and len(active) >= len(ALL_JUDGES), f"Expected {len(ALL_JUDGES)} scorers, got {len(active)}; failed: {failed}"
```

**Common failures if scorers don't appear in the UI:**
- The experiment wasn't selected (`get_or_create_uc_experiment(...)`) before `.register()` — scorers bind to whatever experiment is active
- JUDGES edited to an empty list — the loop then does nothing; keep at least the 6 defaults
- Permission error on the experiment — user needs CAN_MANAGE on the experiment
- Hit the 20-scorer limit — list existing scorers and ask the user which (if any) they want removed; never delete scorers you didn't create