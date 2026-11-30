# AgentBricks CLI — The Recommended Way to Build, Test, and Deploy Agents

**The AgentBricks CLI is the best-practice path for building new agents on Databricks.** It scaffolds a production-ready project with tools, memory, sessions, tracing, and deployment pre-wired. You customize the agent code using the battle-tested patterns from the other skill files.

This file is the **primary entry point** for new agent builds. Cross-references:
- [agent-architecture.md](agent-architecture.md) — Agent code patterns, tool binding, RAG, Mason memory (customize `agent/agent.py`)
- [evaluation-monitoring.md](evaluation-monitoring.md) — Offline eval, LLM judges, scheduled scorers (applies to CLI agents)
- [deployment.md](deployment.md) — Alternative deployment paths (agents.deploy(), Databricks Apps)
- [SKILL.md](SKILL.md) — Master index, key gotchas, pip requirements, critical setup sequences

## Default Approach: CLI First

**When the user asks to build a new agent, default to the CLI path.** Only suggest the manual notebook approach when the user explicitly asks for a notebook, is building on existing notebook code, or wants a narrated demo/learning walkthrough.

If the user's intent is ambiguous, proceed with CLI and mention the notebook alternative briefly:

> I'll scaffold this with the AgentBricks CLI — it's the fastest path to a production-ready agent with tools, memory, and tracing pre-wired. (If you'd prefer a step-by-step notebook walkthrough instead, let me know.)

**Use the manual notebook when:**
- User wants a narrated demo notebook (learning/teaching)
- Building on existing notebook code
- Need fine-grained control over every component
- User explicitly asked for notebook-based approach

If the user has already stated a preference, respect it and proceed directly.

---

## Core CLI Workflow (Follow Official Docs)

**📖 Official docs**: [Agent Bricks CLI | Databricks](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli)

**⚠️ ALWAYS `docSearch` before writing CLI commands.** The CLI is in **beta** — commands, flags, and `agent.toml` schema may change between versions. The official docs are the source of truth for:

- **Prerequisites** — Python version, `pip install databricks-agentbricks`
- **Authentication** — `agentbricks login --profile <profile>`
- **Scaffolding** — `agentbricks init --framework langgraph <project>`
- **Memory & sessions** — `agentbricks sessions bind` / `agentbricks memory bind` (these only write the name to `agent.toml`; `deploy` creates missing stores)
- **Tracing** — `agentbricks tracing bind` (on by default). **The CLI alone would put traces in a managed experiment**; this skill's mandatory step 2 below creates it UC-backed right after `init`. Rerun step 2 after any `tracing bind`
- **Tools** — `agentbricks tools add` (UC functions, MCP, data sandbox)
- **Local dev** — `agentbricks dev` (port 8000, connects to Databricks model serving)
- **Deploy** — `agentbricks deploy <project>` (provisions from `agent.toml`, returns URL)
- **Management** — `agentbricks deployments list|logs <app>`, `agentbricks deployments stop -y <app>` (`-y` is required when non-interactive)

```bash
# The core commands, in this order. Step 2 is this skill's addition and is MANDATORY:
agentbricks init --framework langgraph my-agent && cd my-agent       # 1. scaffold (writes [tracing].experiment_name)
uv run --no-project --with "mlflow[databricks]>=3.14.0" python <path to this skill>/scripts/uc_experiment.py --agent-toml agent.toml --catalog <catalog> --schema <schema>
                                                                      # 2. create that experiment UC-backed (CLI only makes managed ones)
agentbricks dev                                                       # 3. local test (traces go to a LOCAL MLflow server, not UC)
agentbricks deploy my-agent                                           # 4. ship it
```

Step 2 always runs immediately after `init`, before `dev` or `deploy`, so the trace experiment is UC-backed from the first trace. Verified end to end with CLI 0.3.0 (`init` → step 2 → `dev` → `deploy`): step 2 created `/Shared/agentbricks_traces/<project>-<suffix>` UC-backed, and the deployed agent's traces landed in its UC tables. `agentbricks dev` traces only to a local MLflow server ("traces to a local MLflow server. Run `agentbricks deploy` to trace to the bound experiment"), so evaluate on deployed traces. Rerun it after any `agentbricks tracing bind --experiment-name <new>`. It's idempotent, and an existing experiment is left untouched. Use the catalog/schema the project's other UC objects live in (SKILL.md → "Sensible Defaults").

**Use `docSearch` queries:**
- `"agentbricks init scaffold deploy dev agent.toml CLI template project"`
- `"agentbricks agent.toml schema tools memory sessions tracing configuration"`

**What the docs DON'T cover** (and this skill does):
- `agent.toml` best practices and field reference (below)
- How to customize `agent/agent.py` with UC tools, RAG, Mason memory (cross-refs below)
- Evaluation & monitoring setup for CLI agents (companion notebook pattern)
- Battle-tested gotchas from real builds (notebook deploy blocker, OTEL naming, etc.)

### Generated Project Structure

```
my-agent/
├── agent.toml                  # Declarative resource config (memory, sessions, tools)
├── app.yaml                    # Databricks Apps config (if using Apps serving)
├── pyproject.toml              # Python project metadata + dependencies
├── .agentbricks/project.toml   # Template provenance metadata
├── agent/
│   ├── agent.py                # LangGraph agent code
│   ├── mcps.py                 # MCP server connections
│   └── tools/                  # Custom Python tools
├── runtime/                    # Agent Bricks DurableAgentServer
├── tests/                      # Pre-wired test suite
└── ui/                         # Chat app (HTML/JS/CSS)
```

**After scaffolding, add these files for evaluation:**
```
my-agent/
├── ...                         # (scaffolded files above)
├── eval_dataset.py             # ← Test cases + UC dataset registration (separate file)
├── eval_notebook.py            # ← Companion notebook for evaluation + scorers
```

The eval dataset file (`eval_dataset.py`) defines test cases and registers them as an MLflow Evaluation Dataset stored in UC. This keeps test cases version-controlled separately from agent code and evaluation logic. See [evaluation-monitoring.md](evaluation-monitoring.md) → "Best Practice: Eval Dataset as a Separate File" for the full pattern and a template in `scripts/eval_dataset.py`.

---

## `agent.toml` — Declarative Resource Configuration

`agent.toml` is the single source of truth for all Databricks-managed resources your agent uses. `agentbricks deploy` reads it to provision stores, grant permissions, and wire up the agent.

### `agent.toml` Best Practices

**`agent.toml` is the single source of truth for Databricks-managed resources.** `agentbricks deploy` reads it to provision stores, grant permissions, and wire up the agent. Manual changes outside this file (e.g., creating a Mason store in the UI) may be overwritten on the next deploy.

**When to use CLI commands vs. edit `agent.toml` directly:**

| Action | Use CLI | Edit `agent.toml` |
|---|---|---|
| Add a UC function tool | `agentbricks tools add uc-function <catalog.schema.fn>` | ✔ Also works — add `[[tools]]` entry |
| Add an MCP server | `agentbricks tools add mcp <system.ai.service>` | ✔ Also works |
| Add Genie | `agentbricks tools add genie-one` / `genie-agent <space-id> --name <id>` | ✔ Also works |
| Rebind session store | `agentbricks sessions bind <name>` | ✔ Change `[session_store].name` |
| Rebind memory store | `agentbricks memory bind <name>` | ✔ Change `[memory_store].name` |
| Change tracing experiment | `agentbricks tracing bind --experiment-id <id>` | ✔ `init` writes `[tracing].experiment_name`; prefer the CLI to change it |
| Change framework | ✘ Not supported | ✘ Not supported (re-init required) |

**Prefer CLI commands** when they exist — they validate inputs and create resources if needed. Edit `agent.toml` directly when the CLI doesn't support the change (e.g., adding a tool description override) or when scripting bulk changes.

**Common `agent.toml` mistakes:**
- **Forgetting `schema_version = 1`** — the CLI rejects files without it
- **Hand-editing `[tracing]`** — `init` writes `[tracing].experiment_name`; change it with `agentbricks tracing bind` so the experiment is validated
- **Manually creating stores without recording in `agent.toml`** — `deploy` won't grant the service principal access to stores it doesn't know about
- **Using `app.yaml` for agent config** — `app.yaml` is for Databricks Apps serving config (port, env vars), not agent resources. Agent resources go in `agent.toml`

### `agent.toml` Field Reference

```toml
schema_version = 1                     # REQUIRED: must be 1

[agent]
framework = "langgraph"                # "langgraph" or "openai"
server = "agentbricks"                 # DurableAgentServer runtime

[memory_store]
name = "my-agent-abc123-memory"        # Mason memory store (long-term facts)
                                       # init only writes the name; deploy creates it

[session_store]
name = "my-agent-abc123-sessions"      # Mason session store (conversation history)
                                       # init only writes the name; deploy creates it

[tracing]
experiment_name = "/Shared/agentbricks_traces/my-agent-abc123"   # written by init

# Tool blocks below are exactly what CLI 0.3.0 `tools add ...` writes (verified 2026-11-13)
[[tools]]                              # tools add uc-function main.finance.lookup_invoice
id = "lookup_invoice"                  # runs as the app service principal (no auth line)
source = {kind = "uc_function", function = "main.finance.lookup_invoice"}

[[tools]]                              # tools add mcp system.ai.dbsql
id = "dbsql"
source = {kind = "mcp", service = "system.ai.dbsql"}

[[tools]]                              # tools add genie-one
id = "genie_one"
auth = "user"                          # default; --auth app = app service principal
source = {kind = "genie_one"}

[[tools]]                              # tools add genie-agent <space-id> --name credit
id = "credit"
auth = "user"
source = {kind = "genie_agent", space_id = "<32-char-space-id>"}

# Data sandbox: tools add sandbox --scope table:<catalog.schema.table>  (source kind = "sandbox"; not re-verified)
```

**Notes:**
- Custom Python tools (in `agent/tools/`) do NOT need `agent.toml` entries — they're imported directly in `agent.py`
- Each `[[tools]]` block adds one tool. Add multiple blocks for multiple tools
- `agentbricks deploy` does **not** grant the app's service principal access to UC function tools (observed with CLI 0.3.0: `INSUFFICIENT_PERMISSIONS`, then "does not have EXECUTE on Routine"). Grant it yourself after the first deploy:
  ```bash
  SP=$(databricks apps get agent-bricks-<name> -o json | jq -r .service_principal_client_id)
  ```
  ```sql
  GRANT USE CATALOG ON CATALOG <catalog> TO `<SP>`;
  GRANT USE SCHEMA ON SCHEMA <catalog>.<schema> TO `<SP>`;
  GRANT EXECUTE ON FUNCTION <catalog>.<schema>.<function> TO `<SP>`;
  ```
  `CREATE OR REPLACE FUNCTION` drops the EXECUTE grant, so re-grant after each redefinition.
  **Ask the user first** before granting on any function (or catalog/schema) that already existed or that you didn't create in this session. A grant changes who can run it, and the owner may not want the app's service principal to have access.

---

## After Scaffolding: Customizing the Agent

The CLI gives you the skeleton. The skill files tell you what to put inside.

### Customizing `agent/agent.py`

The scaffolded `agent/agent.py` contains a basic LangGraph agent. Customize it with:

1. **UC Function tools** — Add governed SQL/Python functions via `agentbricks tools add` or manually in code. See [agent-architecture.md](agent-architecture.md) → "UC Function Tools" for `UCFunctionToolkit` patterns, SQL vs Python UC functions, and testing.

2. **RAG knowledge base** — Add `VectorSearchRetrieverTool` (the current tool name for AI Search, formerly Vector Search) for retrieval. See [agent-architecture.md](agent-architecture.md#ai-search-formerly-vector-search-knowledge-base) → "AI Search (formerly Vector Search) Knowledge Base" for index setup, retrieval tool config, and source citation annotations.

3. **System prompt design** — Define role, tool usage instructions, and citation rules. See [agent-architecture.md](agent-architecture.md#agentpy-template) → the `SYSTEM_PROMPT` in "agent.py Template", and "System Prompt Update for Memory"

4. **Mason session memory** — The CLI auto-provisions the session store. To customize how sessions are used in the agent logic, see [agent-architecture.md](agent-architecture.md) → "Persistent Conversation Memory with Mason".

5. **Mason long-term memory** — The CLI auto-provisions the memory store. To implement cross-session recall (preferences, decisions, context), see [agent-architecture.md](agent-architecture.md) → "Long-Term Memory with Mason Memory Stores".
   - **Critical gotcha**: `r.memory.content` NOT `r.content` — `MemorySearchResult` wraps a `Memory` dataclass

6. **Trace routing for serving** — The CLI handles this automatically. If customizing, see [gotchas.md](gotchas.md#trace-configuration-for-serving-containers) → "Trace Configuration for Serving Containers".

### Adding Tools

There is no interactive mode (CLI 0.3.0). A bare `agentbricks tools add` prints usage. Use a subcommand:

```bash
agentbricks tools add uc-function catalog.schema.lookup_ticket
agentbricks tools add mcp system.ai.web_search          # list services: agentbricks tools list --kind mcp
agentbricks tools add genie-one
agentbricks tools add genie-agent <32-char-space-id> --name sales
agentbricks tools add sandbox --scope table:samples.nyctaxi.trips
```

- **Custom Python**: Write directly in `agent/tools/` — no `agent.toml` entry needed

For detailed tool implementation patterns (SQL functions, Python functions, testing), see [agent-architecture.md](agent-architecture.md) → "UC Function Tools".

---

## Evaluation and Monitoring for CLI Agents

The CLI auto-configures tracing, but evaluation and monitoring require additional setup. Use a **companion notebook** for evaluation work.

### Step 1: Connect to the CLI Experiment

```python
import mlflow, os

# The CLI creates an experiment here (find with: agentbricks tracing list)
EXP_NAME = "/Shared/agentbricks_traces/<project>"   # UC-backed, created in Step 2 before the first deploy
get_or_create_uc_experiment(EXP_NAME, "<catalog>", "<schema>")   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = "<warehouse_id>"
```

### Step 2: Store Traces in Unity Catalog (REQUIRED, before the first `dev`/`deploy`)

`agentbricks dev` and `deploy` create the experiment named in `agent.toml` `[tracing].experiment_name` if it doesn't exist, and the CLI **only creates managed (non-UC) experiments** (CLI 0.3.0 source: "Agent Bricks only creates managed experiments"). If the experiment already exists and is UC-backed, the CLI uses it. So create it yourself first:

This is step 2 of the core workflow above. It runs automatically right after `agentbricks init`, from the project directory, **before the first `agentbricks dev` or `agentbricks deploy`** (verified end to end with CLI 0.3.0). It reads `[tracing].experiment_name` from `agent.toml`, creates the UC schema if needed, and creates the experiment UC-backed. If an experiment with that name already exists, it's left untouched and used as-is:

```bash
uv run --no-project --with "mlflow[databricks]>=3.14.0" python <path to this skill>/scripts/uc_experiment.py --agent-toml agent.toml --catalog <catalog> --schema <schema>
# -> Experiment ready: /Shared/agentbricks_traces/<project>-<suffix> (id ...) -> <catalog>.<schema>.<id>
```

Then `agentbricks deploy` finds the UC-backed experiment, grants the app MODIFY on its UC trace tables ("Trace access granted to agent runtime service principal"), and traces land in `<catalog>.<schema>.<exp_id>_otel_spans` / `_trace_metadata`.

**If `dev` or `deploy` already ran**, the CLI has already created a managed (non-UC) experiment. The helper leaves it untouched and it keeps working; it just can't be bound to UC after the fact (`BAD_REQUEST: Experiment already contains traces`). To get UC traces for this project, bind it to a new name (`agentbricks tracing bind --experiment-name <new name>`), run the command above to create that one UC-backed, and redeploy.

**Why**: Without UC trace storage, trace-aware scorers (`RetrievalGroundedness`, `ToolCallCorrectness`) fail silently, scheduled scorers can't evaluate production traces, and you lose SQL queryability. See [SKILL.md](SKILL.md) → "Critical Setup Sequence" for details.

### Step 3: Create Evaluation Dataset (Separate File, Stored in UC)

**⚠️ Put your eval dataset in a separate `eval_dataset.py` file — not inline in the notebook.** This keeps test cases version-controlled, reusable across notebooks/CI, and independently reviewable.

Copy the template from `scripts/eval_dataset.py` in this skill, then customize:

```python
# eval_dataset.py (standalone file in your project directory)
import mlflow
from mlflow.genai.datasets import create_dataset, get_dataset
from databricks.sdk.errors import NotFound
from mlflow.exceptions import MlflowException

CATALOG, SCHEMA = "<catalog>", "<schema>"
FQ = f"{CATALOG}.{SCHEMA}"
DATASET_FQ_NAME = f"{FQ}.<project>_eval_v1"

TEST_CASES = [
    {"inputs": {"question": "<q1>"}, "expectations": {"expected_facts": ["<fact_1>"]}, "tags": {"capability": "catalog"}},
    {"inputs": {"question": "<q2>"}, "expectations": {"expected_facts": ["<fact_2>"]}, "tags": {"capability": "retriever"}},
    # 10-15 examples covering all tools + retriever
]

def get_or_create_dataset(dataset_name=DATASET_FQ_NAME):
    # Needs an active experiment (get_or_create_uc_experiment) or the dataset is an orphan. MLflow 3.x: name= only.
    try:
        return get_dataset(name=dataset_name)
    except NotFound:                      # UC table doesn't exist yet
        return create_dataset(name=dataset_name)
    except MlflowException as e:          # UC table exists but has no dataset record (orphan)
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return create_dataset(name=dataset_name)

def register_test_cases(test_cases=None, dataset_name=DATASET_FQ_NAME):
    dataset = get_or_create_dataset(dataset_name)
    dataset.merge_records(test_cases or TEST_CASES)
    return dataset

if __name__ == "__main__":
    dataset = register_test_cases()
```

**From the companion eval notebook:**
```python
# Load and register the dataset (stored in UC, visible in Experiments UI)
from eval_dataset import register_test_cases
dataset = register_test_cases()
# Or: %run ./eval_dataset
```

### Step 4: Run Offline Evaluation

Use `mlflow.genai.evaluate(data=dataset)` with the registered dataset and a `predict_fn` that calls the deployed CLI agent:

`agentbricks deploy` creates a **Databricks App** (`agent-bricks-<project>`), not a Model Serving endpoint, so query its `/api/invocations` route with an OAuth token. The request shape is the one under "Invoke shape" in the gotchas below:

```python
from mlflow.genai.scorers import Correctness, RelevanceToQuery, Safety
JUDGES = [Correctness(), RelevanceToQuery(), Safety()]   # or the full 6-judge set from Step 5
import uuid, requests
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
APP_URL = w.apps.get("agent-bricks-<project>").url

@mlflow.trace
def predict_fn(question: str) -> str:          # parameter name must match the dataset's input key
    body = {"id": str(uuid.uuid4()),
            "input": {"session_id": f"eval-{uuid.uuid4().hex[:8]}", "actor": "eval",
                      "messages": [{"role": "user", "content": question}]}}
    r = requests.post(f"{APP_URL}/api/invocations", json=body,
                      headers=w.config.authenticate(), timeout=300)
    r.raise_for_status()
    msgs = (r.json().get("output") or {}).get("output", [])
    final = [m for m in msgs if m.get("type") == "ai" and not m.get("tool_calls")]
    c = final[-1]["content"] if final else ""
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))

# CRITICAL: pass dataset object, NOT an inline list
result = mlflow.genai.evaluate(
    data=dataset,           # registered dataset from Step 3
    predict_fn=predict_fn,
    scorers=JUDGES,
)
```

For the full evaluation workflow (scorers, regression gates), see [evaluation-monitoring.md](evaluation-monitoring.md) → "PHASE 1: Offline Evaluation".

### Step 5: Register Scheduled Scorers

Scheduled scorers auto-evaluate production traces. They bind to the experiment, not the deployment method:

```python
from mlflow.genai.scorers import (
    Correctness, RelevanceToQuery, Safety,
    RetrievalGroundedness, ToolCallCorrectness, Guidelines,
    ScorerSamplingConfig, list_scorers,
)

# CRITICAL: set the CLI experiment first
get_or_create_uc_experiment(EXP_NAME, "<catalog>", "<schema>")   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is

# Skip scorers that already exist (avoids duplicates without deleting anything)
# Never delete scorers you didn't create in this session — other users/notebooks may
# share this experiment. To replace one, ask the user first, then delete_scorer(name=...) for that name only.
EXISTING = {s.name for s in list_scorers()}

# IMPORTANT: Define JUDGES here (self-contained) — do NOT rely on a prior
# eval cell defining JUDGES. After a Python restart or compute timeout,
# variables from other cells are lost.
JUDGES = [
    Correctness(), RelevanceToQuery(), Safety(),
    RetrievalGroundedness(), ToolCallCorrectness(),
    Guidelines(name="domain_compliance", guidelines="<your guidelines>"),
]
TRACE_AWARE = {"retrieval_groundedness", "tool_call_correctness"}
for judge in JUDGES:
    name = getattr(judge, 'name', type(judge).__name__.lower())
    if name in EXISTING:
        print(f"  ⏭️ {name}: already registered — skipping (not deleted)")
        continue
    rate = 0.7 if name in TRACE_AWARE else 1.0
    registered = judge.register(name=name)
    registered.start(sampling_config=ScorerSamplingConfig(sample_rate=rate))

# Verify
for s in list_scorers():
    print(f"  {s.name}: {s.sample_rate*100:.0f}%")
```

For the complete scorer walkthrough, sampling strategies, and lifecycle management, see [evaluation-monitoring.md](evaluation-monitoring.md) → "Register Scheduled Scorers".

### Step 6: Production Monitoring

Query UC OTEL span tables for tool-call metrics, error rates, and latency.

**⚠️ OTEL table naming**: Tables are named `<catalog>.<schema>.<experiment_id>_otel_spans`, NOT `mlflow_experiment_trace_otel_spans`.

**⚠️ VARIANT dotted-key access**: `attributes:`mlflow.spanType`::string` returns NULL for keys with dots. Use `regexp_extract` instead (see [evaluation-monitoring.md](evaluation-monitoring.md) → "Tool-Call Metrics from UC Span Tables").

```python
EXP_ID = mlflow.get_experiment_by_name(EXP_NAME).experiment_id
otel_table = f"{CATALOG}.{SCHEMA}.{EXP_ID}_otel_spans"
```

For the full monitoring query library and OTEL query patterns, see [evaluation-monitoring.md](evaluation-monitoring.md) → "Tool-Call Metrics from UC Span Tables".

---

## Memory Implementation Details (CLI Context)

The CLI auto-provisions Mason stores (Databricks agent sessions + agent memory). Here's how to use them effectively. 📖 [Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) · [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions). Don't use the legacy self-managed Lakebase memory or the legacy UC managed memory stores.

### Session Memory (Auto-Wired)

The CLI runtime handles session persistence automatically. The session store name is in `agent.toml`.

To customize session logic in your agent code, see [agent-architecture.md](agent-architecture.md) → "MasonMemory Wrapper Class" for:
- `MasonMemory` class pattern
- `ask_with_memory()` integration
- `list_items(order_by="create_time asc")` for chronological order
- Session isolation testing (parallel sessions don't leak)

### Long-Term Memory (Requires Code)

The CLI provisions the memory store, but you implement the recall/save logic:

1. Use `MasonLongTermMemory` wrapper from [agent-architecture.md](agent-architecture.md) → "MasonLongTermMemory Wrapper Class"
2. **Critical**: `r.memory.content` NOT `r.content` for search results
3. Organize memories by path: `/preferences/`, `/context/`, `/decisions/`
4. Inject recalled facts into the system prompt before calling the graph
5. Combine with session memory for full context: [agent-architecture.md](agent-architecture.md) → "Using Both Memory Types Together"

### Memory Evaluation

Test that the agent correctly uses recalled memories:
- **Multi-turn memory tests**: [agent-architecture.md](agent-architecture.md#multi-turn-evaluation-graded-memory-tests) → "Multi-Turn Evaluation (Graded Memory Tests)"
- **Session isolation stress tests**: [agent-architecture.md](agent-architecture.md#memory-stress-test-session-isolation) → "Memory Stress Test (Session Isolation)"
- **Long-term memory recall tests**: [agent-architecture.md](agent-architecture.md) → "Long-Term Memory Evaluation"
- **Formal evaluation with MLflow**: [evaluation-monitoring.md](evaluation-monitoring.md#1e-long-term-memory-evaluation-cross-session-recall) → "1e. Long-Term Memory Evaluation (Cross-Session Recall)"

---

## Key Gotchas

### CLI-Specific
- **Beta** — the CLI is beta; API and behavior may change
- **Framework templates are fixed** — only `langgraph` and `openai` currently available
- **agent.toml is the source of truth** — manual resource changes outside this file may be overwritten on deploy
- **Deployment naming** — deployed agents are named `agent-bricks-<name>`, not the project name
- **Auth is OAuth-only** — PATs are not supported for deployed agents on the Databricks agent runtime
- **Local dev requires workspace connectivity** — `agentbricks dev` connects to Databricks model serving
- **`agentbricks dev` can fail on a fresh project with `No solution found ... gradio==4.44.0`** — it shells out to `databricks apps run-local --prepare-environment`, which installs a fixed app-framework set that may not resolve on your package index. Workaround (verified): `uv sync` in the project, then `agentbricks dev --no-prepare-environment`. The banner says port 8000, but the proxy may listen on 8001, so check the log
- **Invoke shape for CLI-deployed agents (Apps)** — the 0.3.0 template expects `{"id": "<new uuid per turn>", "input": {"session_id": "<id>", "actor": "<user id>", "messages": [{"role": "user", "content": "..."}]}}` at `POST <app-url>/api/invocations` with an OAuth bearer token. Without `id` it returns 422. The CLI's printed `endpoint invoke` hint with `"input": [...]` returns HTTP 500 `session_id must be a non-empty string`. Check the project README. (Model Serving ResponsesAgent endpoints still take `{"input": [...]}`.)
- **Long-term memory is per `actor`, and `actor` defaults to `session_id`** — in the 0.3.0 scaffold (`runtime/adapter.py`), if the request has no `input.actor`, the actor is the session ID, so `recall` in a new session finds nothing. Pass a stable user identity as `actor`. Set it in your app or server from the authenticated user, never from model output (it's a security boundary). Verified end to end: `remember` in session A plus `recall` in session B worked only with `actor` set
- **`agentbricks deploy` CANNOT run from a Databricks notebook** — the workspace safety layer blocks unrecognized binary subprocess calls from notebooks. Run `agentbricks deploy <project>` from a local terminal or CI/CD pipeline. `subprocess.run(['agentbricks', 'deploy', ...])` and `!agentbricks deploy` inside notebook cells will be blocked.

### Agent Code (Apply When Customizing)
- **Tool call arguments must be `json.dumps()`** — a string, not a dict. See [SKILL.md](SKILL.md) → "Tool Call Arguments Must Be Serialized"
- **Use `create_function_call_output_item()`** for tool responses, not raw ToolMessage. See [SKILL.md](SKILL.md) → "ToolMessage Must Use function_call_output"
- **Mason client = `databricks-agentbricks` (`databricks_agentkit.AgentKitClient`)** — not bundled with `databricks-agents`. Use `put()` (upsert) for memory writes; `add()` raises ALREADY_EXISTS on a repeated path
- **`list_items()` defaults to newest-first** — always pass `order_by="create_time asc"` for chronological order
- **`r.memory.content` NOT `r.content`** — the single most common Mason memory bug
- **MLflow version: use `>=3.14.0`** (the skill-wide floor; `ToolCallCorrectness` and UC trace location need ≥3.9, multi-turn judges ≥3.10, Prompt Registry ≥3.14)
- **LangGraph version compatibility**: When `databricks-feature-engineering` is installed, it pulls langgraph 1.x. Do NOT pin `langgraph==0.6.7` alongside FE — they conflict. Use `from langgraph.prebuilt import ToolNode` (not `from langgraph.prebuilt.tool_node import ToolNode`) for 1.x compatibility. Only pin old versions if FE is not in the project

### Evaluation (Apply to CLI Agents)
- **Select the experiment (`get_or_create_uc_experiment(...)`) before `.register()`** — scorers bind to the active experiment
- **UC trace storage is required for trace-aware scorers** — without it, `RetrievalGroundedness` and `ToolCallCorrectness` fail silently
- **`MLFLOW_TRACING_SQL_WAREHOUSE_ID` must be set** before calling `mlflow.genai.evaluate()` for trace-aware scorers
- **Max 20 scorers per experiment** — skip names that already exist; only delete a scorer after the user confirms, and never ones you didn't create
- **Always verify with `list_scorers()`** after registration — silent failures are common
- **`RetrievalGroundedness` fails silently with `VectorSearchRetrieverTool` + `ToolNode`** — the scorer needs a `RETRIEVER`-typed span with `list[dict]` outputs. Wrap the retriever in a custom `BaseTool` with `mlflow.start_span(span_type=SpanType.RETRIEVER)` and set outputs as `[{"page_content": ..., "metadata": {...}}]`. See [evaluation-monitoring.md](evaluation-monitoring.md) → "Critical: RetrievalGroundedness Requires RETRIEVER Spans"
- **Annotations `value` column is VARIANT** — cannot GROUP BY directly; cast first: `value::string`