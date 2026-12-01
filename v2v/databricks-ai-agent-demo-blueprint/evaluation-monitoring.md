# Evaluation & Production Monitoring Reference

## Applies to ALL Deployment Paths (CLI, agents.deploy(), Apps)

Evaluation and monitoring work the same regardless of how the agent was deployed. The patterns below apply to:
- **AgentBricks CLI agents** — `agentbricks deploy` traces to the experiment in `agent.toml`, but the CLI only creates **managed (non-UC)** experiments. Create that experiment UC-backed **before the first `dev`/`deploy`** ([agentbricks-cli.md](agentbricks-cli.md) → "Evaluation and Monitoring for CLI Agents" → Step 2); it can't be bound to UC once it has traces.
- **agents.deploy() agents** — experiment + UC trace storage set up in the notebook.
- **Databricks Apps agents** — experiment configured in `databricks.yml` env vars.

### CLI Agents: Connecting Evaluation to the CLI Experiment

The CLI creates an experiment at `/Shared/agentbricks_traces/<project>`. To run evaluation against a CLI-deployed agent:

```python
import mlflow, os

# Point to the CLI's experiment
EXP_NAME = "/Shared/agentbricks_traces/<project>"  # from agentbricks tracing list
get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is

# Required for trace-aware scorers
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = "<warehouse_id>"
```

**UC trace storage on the CLI path must be set up BEFORE the first `agentbricks dev`/`deploy`.** The CLI creates only managed (non-UC) experiments, and an experiment with traces can't be bound to UC afterward. Follow [agentbricks-cli.md](agentbricks-cli.md) → "Evaluation and Monitoring for CLI Agents" → Step 2.

After this setup, all evaluation and scheduled scorer patterns below work identically.

---

## Evaluation Strategy Overview

Evaluation has two distinct phases. Both use the SAME scorers for consistency:

| Phase | When | What | How |
|-------|------|------|-----|
| **Offline** | Before deploy / on PR | Run agent against labeled test data, score with LLM judges | `mlflow.genai.evaluate()` with `predict_fn` |
| **Online** | After deploy, continuous | Score production traces from real users in real-time | Scheduled scorers + inference table analysis + user feedback |

---

## PHASE 1: Offline Evaluation

### 1a. Build an Evaluation Dataset (Recommended)

**⚠️ Use `create_dataset()` + pass the dataset object to `mlflow.genai.evaluate(data=dataset)` — this is what makes datasets appear in the Experiments UI Datasets tab.** If you pass an inline list (`data=[{...}, ...]`), the evaluation runs but the dataset is NOT registered and won't appear in the UI.

```python
import mlflow
from mlflow.genai.datasets import create_dataset, get_dataset

# Create versioned dataset in UC (get-or-create, so reruns don't fail with 409 ALREADY_EXISTS).
# CRITICAL: name must be a fully-qualified UC table name (catalog.schema.table). MLflow 3.x takes
# `name=` only (no `uc_schema=`), and needs an active experiment or the dataset becomes an orphan.
from databricks.sdk.errors import NotFound
from mlflow.exceptions import MlflowException
get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
def get_or_create_dataset(name):
    try:
        return get_dataset(name=name)
    except NotFound:                      # UC table doesn't exist yet
        return create_dataset(name=name)
    except MlflowException as e:          # UC table exists but has no dataset record (orphan)
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise                          # auth / permission / other errors surface
        return create_dataset(name=name)

DATASET_NAME = f"{CATALOG}.{SCHEMA}.<project>_eval_v1"
dataset = get_or_create_dataset(DATASET_NAME)   # same pattern as scripts/eval_dataset.py

# Add test cases — must cover ALL tools + retriever
test_cases = [
    {
        "inputs": {"question": "<question_1>"},
        "expectations": {
            "expected_facts": ["<fact_1>", "<fact_2>"],
            "expected_tool": "<tool_name>",
        },
    },
    # ... 10-15 examples minimum, covering each tool + retriever
]
dataset.merge_records(test_cases)
print(f"Dataset: {dataset.name} with {len(dataset.to_df())} records")

# To reload an existing dataset later:
# dataset = get_dataset(name=f"{CATALOG}.{SCHEMA}.<project>_eval_v1")
```

**Key rules:**
- Dataset name MUST be fully-qualified UC: `catalog.schema.dataset_name` — NOT just `"my_eval_v1"`
- `merge_records()` deduplicates by input hash — safe to re-run with updated expectations
- Records can come from dicts, DataFrames, or traces (`dataset.merge_records(traces)`)
- Always pass the dataset object (not a list) to `mlflow.genai.evaluate()` for UI registration

Default: auto-generate 10-15 cases total: 2-3 per tool, 3-5 for the retriever, and 1-2 safety/out-of-scope cases, from tool definitions and KB docs. Ask the user only if you cannot infer reasonable test cases from the domain context.

### ⚠️ Best Practice: Eval Dataset as a Separate File

**Put your evaluation dataset definition in a standalone `eval_dataset.py` file — not inline in the notebook.** This is the same principle as `agent.py`: the notebook is for orchestration, the dataset definition is a versioned artifact.

A template is provided at `scripts/eval_dataset.py` in this skill. Copy it into your project and customize.

**Why a separate file:**
- **Version control** — dataset changes diff cleanly in git; inline notebook lists don't
- **Reusability** — same dataset across eval notebook, CI/CD, and CLI companion scripts
- **Separation of concerns** — update test cases without touching agent or evaluation code
- **Reviewability** — teammates can review and contribute test cases independently

**Project layout:**

CLI project:
```
my-agent/
├── agent.toml
├── agent/agent.py              # Agent class
├── eval_dataset.py             # ← Test cases + dataset registration
├── eval_notebook.py            # Evaluation + scorer registration
└── tests/
```

Manual notebook project:
```
my-project/
├── agent.py                    # Agent class
├── eval_dataset.py             # ← Test cases + dataset registration
├── Pricing Agent Demo.py       # Notebook: setup, eval, scorers
```

**The `eval_dataset.py` file contains:**
1. Config: `CATALOG`, `SCHEMA`, `DATASET_FQ_NAME`
2. `TEST_CASES` list organized by capability (catalog, calculator, rules, retriever, mixed, safety)
3. `get_or_create_dataset()` — idempotent dataset creation in UC
4. `register_test_cases()` — merges records and returns the dataset object
5. `if __name__ == "__main__"` block for standalone execution

**How to use from the notebook:**

```python
# Option A: %run (recommended — executes the script and registers the dataset)
# %run ./eval_dataset

# Option B: Import the function
from eval_dataset import register_test_cases, get_or_create_dataset
dataset = register_test_cases()

# Then pass to evaluate:
result = mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=JUDGES)
```

**The resulting dataset is stored as a UC table** at `{CATALOG}.{SCHEMA}.{DATASET_TABLE_NAME}` and appears in the Experiments UI Datasets tab with record count, version, and lineage.

### 1b. Build Dataset from Production Traces

After the agent has been running, curate real interactions into the dataset:

```python
import mlflow

# Search for high-quality traces to add to eval dataset (a list, for logging expectations)
traces = mlflow.search_traces(max_results=50, return_type="list")

# Add ground truth expectations to individual traces
for trace in traces:
    mlflow.log_expectation(
        trace_id=trace.info.trace_id,
        name="expected_facts",
        value=["<ground_truth_fact_1>", "<ground_truth_fact_2>"],
    )

# Then merge into a dataset. Fetch again as a DataFrame: merge_records() rejects a list
# ('list' object has no attribute 'empty'), and the re-fetch picks up the expectations just logged.
# Trace records have inputs={"request": ...}, so they can't merge into the hand-written 1a dataset
# (schema mismatch 'inputs' vs 'request'); keep them in their own dataset.
traces_df = mlflow.search_traces(max_results=50)
FROM_TRACES = f"{CATALOG}.{SCHEMA}.<project>_eval_from_traces"
from_traces = get_or_create_dataset(FROM_TRACES)   # helper from 1a (handles missing table AND orphan table)
from_traces.merge_records(traces_df)
```

### 1c. Run Offline Evaluation with mlflow.genai.evaluate()

### Setup

**CRITICAL**: Both UC trace storage AND `MLFLOW_TRACING_SQL_WAREHOUSE_ID` MUST be configured before evaluation. The experiment must be bound to a UC trace location (see SKILL.md Step 1), and the warehouse ID env var must be set. Without both, trace-aware scorers (`ToolCallCorrectness`, `RetrievalGroundedness`) fail silently per-example with `'NoneType' object has no attribute 'info'` — the evaluation completes but those scorers report 0% pass rate. If no warehouse is available, omit trace-aware scorers and use only `Correctness`, `RelevanceToQuery`, `Safety`, and `Guidelines`.

```python
import os
os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "True"
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = "<warehouse_id>"  # REQUIRED for trace-aware scorers

from mlflow.genai.scorers import (
    Correctness, RelevanceToQuery, Safety,
    RetrievalGroundedness, ToolCallCorrectness, Guidelines,
)
```

### Recommended 6-Scorer Set

```python
correctness = Correctness()
relevance   = RelevanceToQuery()
safety      = Safety()
retrieval_groundedness = RetrievalGroundedness()  # trace-aware
tool_correctness       = ToolCallCorrectness()    # trace-aware
domain_compliance = Guidelines(
    name="<domain>_compliance",
    guidelines="<your domain rules here>",
)

JUDGES = [correctness, relevance, safety,
          retrieval_groundedness, tool_correctness, domain_compliance]
```

Available built-in scorers (single-turn):
- `Correctness` — checks answer accuracy against expected_facts
- `RelevanceToQuery` — checks response relevance to the question
- `Safety` — content safety
- `RetrievalGroundedness` — inspects retriever spans for grounding (**see critical fix below**)
- `RetrievalRelevance` — retrieved doc relevance (has precision sub-metric)
- `RetrievalSufficiency` — context sufficiency
- `ToolCallCorrectness` — validates tool selection + arguments
- `ToolCallEfficiency` — checks for redundant tool calls
- `Guidelines` — custom natural-language rules
- `ExpectationsGuidelines` — guidelines with expectations
- `Completeness` — does the response address every question in the user's prompt
- `Equivalence` — semantic equivalence to an expected output (needs `expectations`, e.g. `expected_response`)
- `Fluency` — grammar, natural flow and linguistic quality
- `Summarization` — for summary outputs: factually correct, grounded in the input, good coverage
- `PIIDetection` *(experimental)* — flags PII in the output (optional `pii_types=[...]`)
- `RegexMatch(pattern=...)` / `ResponseLength(min_length=..., max_length=..., unit=...)` *(experimental, deterministic, no LLM call)* — format and length checks

📖 [Built-in LLM judges](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/judges/) (Databricks) · [Predefined scorers reference](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/) (MLflow). All 17 single-turn judges above are verified importable in MLflow 3.18.0. `Completeness`, `Fluency`, `PIIDetection`, `RetrievalRelevance` and `ToolCallEfficiency` were also run live on 2026-11-16.

**Multi-turn (session-level) scorers.** These score a whole conversation instead of one trace. 📖 [Evaluate conversations](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/evaluate-conversations) · [Built-in judges → multi-turn](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/judges/#multi-turn-judges)
- `ConversationCompleteness` — did the agent address all user questions across the conversation
- `UserFrustration` — returns **`"none"` / `"resolved"` / `"unresolved"`** (not yes/no, so it has no `/mean` metric; filter on `"unresolved"`)
- `KnowledgeRetention` — does the agent correctly retain information from earlier turns
- `ConversationalGuidelines(name=..., guidelines=...)` — guideline compliance across the conversation
- `ConversationalRoleAdherence` — does the assistant stay in its assigned role
- `ConversationalSafety` — safety across the conversation
- `ConversationalToolCallEfficiency` — efficient, appropriate tool use across the conversation

Use them alongside `JUDGES` (they don't replace it). Multi-turn evaluation is **experimental** (covered by the skill's MLflow floor, `>=3.14.0`). Verified live on MLflow 3.18.0 (all 7 scored two 3-turn sessions):

```python
from mlflow.genai.scorers import (
    ConversationCompleteness, UserFrustration, KnowledgeRetention, ConversationalGuidelines,
    ConversationalRoleAdherence, ConversationalSafety, ConversationalToolCallEfficiency,
)

SESSION_JUDGES = [
    ConversationCompleteness(), UserFrustration(), KnowledgeRetention(),
    ConversationalRoleAdherence(), ConversationalSafety(), ConversationalToolCallEfficiency(),
    ConversationalGuidelines(name="<domain>_conversation", guidelines="<rules that span the whole conversation>"),
]

# 1) In the agent's traced predict path, put the session ID in trace METADATA.
#    MLflow 3.18 groups sessions by trace_metadata["mlflow.trace.session"]. A *tag* with that key
#    (as in the docs' example) is silently ignored: session judges produce nothing and
#    search_sessions returns 0. Verified.
mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

# 2) Score existing conversations. evaluate() groups traces by session automatically,
#    and single-turn and session judges can run in the same call.
traces = mlflow.search_traces(filter_string="attributes.status = 'OK'", return_type="list")
results = mlflow.genai.evaluate(data=traces, scorers=JUDGES + SESSION_JUDGES)

# Or fetch whole sessions (each session is a list of traces)
sessions = mlflow.search_sessions(locations=[EXP_ID], max_results=50)
results = mlflow.genai.evaluate(data=[t for s in sessions for t in s], scorers=SESSION_JUDGES)
```

To test a new agent version on simulated conversations, use `mlflow.genai.simulators.ConversationSimulator(test_cases=[{"goal": ...}], max_turns=5)` as `data=`, with a `predict_fn(input: list[dict], **kwargs)` ([docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/evaluate-conversations)).

### ⚠️ Critical: RetrievalGroundedness Requires RETRIEVER Spans with Dict Outputs

**`VectorSearchRetrieverTool` inside a LangGraph `ToolNode` does NOT produce RETRIEVER spans** — it produces TOOL spans. The scorer raises: `"No retrieval context found... requires at least one span with type 'RETRIEVER'."` There are two separate failure modes to fix:

**Failure Mode 1 — No RETRIEVER span**: `ToolNode` wraps every tool call as a TOOL span. Fix: wrap `VectorSearchRetrieverTool` in a custom `BaseTool` that calls `mlflow.start_span(span_type=SpanType.RETRIEVER)` explicitly.

**Failure Mode 2 — Wrong output format**: Even with `span_type=RETRIEVER` set, if span outputs are LangChain `Document` objects or their Python `repr()` string, the scorer silently produces empty context. The internal `_parse_chunk()` function only handles dicts with `page_content`, `content`, or `text` keys. Fix: call the AI Search index directly and set outputs as `list[dict]` with `page_content` key.

**Complete fix — custom BaseTool wrapper:**
```python
from langchain_core.tools import BaseTool
from mlflow.entities import SpanType
from databricks.ai_search.client import AISearchClient   # pip install databricks-ai-search (formerly databricks-vectorsearch)

vsc = AISearchClient()
VS_ENDPOINT, VS_INDEX = "<ai_search_endpoint>", f"{FQ}.<index_name>"
vs_index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)

class VSRetrieverTool(BaseTool):
    """AI Search retriever with RETRIEVER span + dict outputs for RetrievalGroundedness scorer."""
    name: str = "kb_retriever"
    description: str = "Search knowledge base documents."

    def _run(self, query: str, **kwargs) -> str:
        with mlflow.start_span(name=self.name, span_type=SpanType.RETRIEVER) as span:
            span.set_inputs({"query": query})
            result = vs_index.similarity_search(
                query_text=query, columns=["title", "text"], num_results=3
            )
            # CRITICAL: output list[dict] with 'page_content' key (NOT Document objects)
            docs = [
                {"page_content": row[1], "metadata": {"title": row[0]}}
                for row in result.get("result", {}).get("data_array", [])
            ]
            span.set_outputs(docs)  # scorer reads this
            # Return human-readable text for the LLM
            return "\n\n".join(f"[{d['metadata']['title']}] {d['page_content']}" for d in docs)

    async def _arun(self, query: str, **kwargs) -> str:
        return self._run(query, **kwargs)

# Verify scorer works BEFORE registering scheduled scorers
from mlflow.genai.scorers import RetrievalGroundedness
rg = RetrievalGroundedness()
trace = mlflow.search_traces(max_results=1, return_type="list")[0]
feedback = rg(trace=trace)  # API signature: only trace= kwarg
for f in feedback:
    print(f"{f.name}: {f.value} | {str(f.rationale)[:100]}")  # expect: yes/no with rationale
```

**Debugging retrieval_groundedness null verdicts from scheduled scorers**: If the OTEL annotations table shows `value=null` for `retrieval_groundedness`, check `metadata::string` for `mlflow.error.error_message`. The two error messages to look for:
1. `"No retrieval context found..."` → Failure Mode 1 (no RETRIEVER span)
2. Empty rationale + null value with no error → Failure Mode 2 (RETRIEVER span found but outputs weren't parseable dicts)

### Labeled Evaluation Dataset

Define your test cases, then register them as a dataset for UI visibility:

```python
LABELED = [
    {"question": "<q1>", "expected": "<expected_answer>", "capability": "retriever"},
    {"question": "<q2>", "expected": "<expected_answer>", "capability": "<tool_name>"},
    # 10-15 examples covering all tools + retriever
]

# Convert to dataset format and register in UC
from mlflow.genai.datasets import create_dataset, get_dataset

eval_records = [
    {"inputs": {"question": e["question"]},
     "expectations": {"expected_facts": [e["expected"]]}}
    for e in LABELED
]

# Create or get existing dataset
dataset = get_or_create_dataset(f"{CATALOG}.{SCHEMA}.<project>_eval_v1")   # helper from 1a; name= only in MLflow 3.x

dataset.merge_records(eval_records)
print(f"Dataset registered: {dataset.name} ({len(dataset.to_df())} records)")
# Now pass `dataset` (not `eval_records`) to mlflow.genai.evaluate()
```

### Running Evaluation (with Registered Dataset)

**⚠️ CRITICAL: Pass the dataset OBJECT to `data=`, not an inline list.** Only the dataset object registers the evaluation in the Experiments UI Datasets tab, enabling version tracking, lineage, and the Evaluation Runs view.

```python
@mlflow.trace
def predict_fn(question: str) -> str:
    """predict_fn param name must match the key in inputs dict."""
    result = graph.invoke({"messages": [{"role": "user", "content": question}]})
    from langchain_core.messages import AIMessage
    for m in reversed(result["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            txt = m.content if isinstance(m.content, str) else str(m.content)
            if txt.strip():
                return txt
    return ""

# ── Option A (RECOMMENDED): Use registered dataset ──────────────────────
# Dataset created in section 1a, or reload it:
from mlflow.genai.datasets import get_dataset
dataset = get_dataset(name=f"{CATALOG}.{SCHEMA}.<project>_eval_v1")

result = mlflow.genai.evaluate(
    data=dataset,               # <-- dataset object, NOT a list
    predict_fn=predict_fn,
    scorers=JUDGES,
)
# ✅ This registers the eval run in the Experiments UI:
#    - Datasets tab shows the dataset with version + record count
#    - Evaluation Runs tab links the run to the dataset
#    - Each trace gets assessments from all scorers

# ── Option B: Inline list (quick iteration, NOT registered in UI) ────────
# eval_data = [
#     {"inputs": {"question": "..."}, "expectations": {"expected_facts": [...]}},
# ]
# result = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=JUDGES)
# ⚠️ This works but dataset does NOT appear in the Experiments UI Datasets tab

# Display scorecard
if hasattr(result, "metrics") and result.metrics:
    for k, v in sorted(result.metrics.items()):
        if isinstance(v, (int, float)):
            print(f"  {k:45s} {v:.3f}")
```

---

## PHASE 1 (continued): Memory Evaluation (Offline)

### 1d. Multi-Turn Memory Evaluation

Standard single-turn eval doesn't test conversation memory. Add multi-turn test cases that only pass if the agent recalls prior context from Mason sessions:

```python
MEMORY_EVAL = [
    {
        "name": "reference_prior_result",
        "turns": [
            {"role": "user", "content": "<question that produces a specific result>"},
            {"role": "user", "content": "Based on that result, <follow-up question>"},
        ],
        "check": "contains_any",
        "key": ["<keywords proving the agent recalled Turn 1>"],
    },
    {
        "name": "multi_hop_reference",
        "turns": [
            {"role": "user", "content": "<question A>"},
            {"role": "user", "content": "<question B>"},
            {"role": "user", "content": "Given A and B, <question referencing both>"},
        ],
        "check": "contains_any",
        "key": ["<keywords proving agent recalled both A and B>"],
    },
]

# ask_with_memory, uuid: agent-architecture.md → "MasonMemory Wrapper Class" / ask_with_memory block.
import pandas as pd
eval_rows = []

# Each test case runs in an isolated Mason session
for case in MEMORY_EVAL:
    sid = f"eval-mem-{uuid.uuid4().hex[:8]}"
    for turn in case["turns"]:
        response = ask_with_memory(turn["content"], actor_id="eval", session_id=sid)
    passed = any(k.lower() in response.lower() for k in case["key"])
    eval_rows.append({"name": case["name"], "session_id": sid, "passed": passed, "response": response})
```

**Optional: score the same conversations with the multi-turn judges.** If `ask_with_memory` sets `mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})`, the memory-eval sessions above can also be scored with `KnowledgeRetention` and `ConversationCompleteness` (see `SESSION_JUDGES` in "Recommended 6-Scorer Set"). That gives an LLM-judged complement to the keyword `check`.

**Key patterns to test:**
- **Reference resolution**: Turn 2 says "that applicant" or "the score you mentioned" — requires Turn 1 context
- **Cross-topic recall**: Turn 1 covers topic A, Turn 2 covers topic B, Turn 3 asks about both
- **Session isolation**: Parallel sessions don't leak context between users

Save memory eval results alongside regular eval for comparison:
```python
spark.createDataFrame(pd.DataFrame(eval_rows)).write.mode("overwrite") \
    .saveAsTable(f"{FQ}.agent_memory_eval")
```

### 1e. Long-Term Memory Evaluation (Cross-Session Recall)

Verify the agent applies durable facts (preferences, decisions) recalled from Mason memory stores in a brand-new session with no prior conversation history.

```python
# mem_store: agent-architecture.md → "Memory Store API Reference"
ACTOR = "user@example.com"          # stable user identity (memory security boundary)

# Setup: save user preferences to long-term memory (put = upsert, rerunnable).
# Use values that exist ONLY in memory (not in the knowledge base or prompt), so a pass proves recall.
mem_store.put(
    actor_id=ACTOR,
    path="/preferences/risk_threshold.md",
    content="User requires manual review for PD above 0.37.",
    description="Risk review threshold",
)
mem_store.put(
    actor_id=ACTOR,
    path="/preferences/drift_policy.md",
    content="User wants notification when PSI > 0.20 (conservative threshold).",
    description="Drift monitoring preference",
)

# Test: NEW session — no prior conversation turns
# mem_store, ACTOR, SYSTEM_PROMPT, graph and extract_response: see agent-architecture.md
# ("Memory Store API Reference" and the ask_with_memory block).
# The agent should recall + apply the saved 0.5 PD threshold
def ask_with_long_term_memory(question, actor_id):
    recalled = mem_store.search(actor_id=actor_id, query=question, limit=5)
    memory_ctx = ""
    if recalled:
        facts = [f"- {r.memory.content}" for r in recalled]  # NOTE: r.memory.content
        memory_ctx = "\n\nUSER CONTEXT (from long-term memory):\n" + "\n".join(facts)
    enriched_system = SYSTEM_PROMPT + memory_ctx
    messages = [{"role": "system", "content": enriched_system},
                {"role": "user", "content": question}]
    return extract_response(graph.invoke({"messages": messages}))   # text, not the raw result dict

r1 = ask_with_long_term_memory(
    "Score this applicant: credit 680, DTI 28. Should I flag for manual review?",
    actor_id=ACTOR,
)
assert "0.37" in r1, "Risk threshold not recalled (0.37 exists only in long-term memory)"

r2 = ask_with_long_term_memory(
    "Check drift. Based on my monitoring preferences, which features concern you?",
    actor_id=ACTOR,
)
assert "0.2" in r2.lower() or "conservative" in r2.lower(), "Drift threshold not recalled"
```

**Key patterns to test:**
- **Preference recall**: Saved thresholds, rules, or policies are applied without user restating them
- **Cross-session continuity**: Facts saved in Session A are available in Session B
- **Semantic matching**: Queries that don't use the exact saved wording still match ("monitoring preferences" → "PSI > 0.20")

**⚠️ MemorySearchResult API**: Always use `r.memory.content`, never `r.content`. This is the most common bug.

---

## PHASE 2: Online Evaluation

**⚠️ PREREQUISITE: UC Trace Storage**

All online monitoring features below require the experiment to be configured with UC trace storage. Without UC trace storage:
- Scheduled scorers **cannot evaluate** production traces (they query UC OTEL span tables via SQL warehouse)
- Tool call metrics **do not appear** in the experiments UI
- Trace-aware scorers (`RetrievalGroundedness`, `ToolCallCorrectness`) **fail silently** with 0% pass rate
- User feedback and assessments are not persisted to queryable tables

Ensure your experiment was created with `trace_location=UnityCatalog(...)` per Step 1 of the Critical Setup Sequence in [SKILL.md](SKILL.md). Also ensure `MLFLOW_TRACING_SQL_WAREHOUSE_ID` is set in any notebook that reads or evaluates traces.

Online evaluation monitors the deployed agent continuously using real traffic.

**On-demand evaluation runs, backfills and the UC dataset loop:** to score existing production traces on demand (`mlflow.genai.evaluate()` without `predict_fn`), backfill scheduled scorers over historical traces, set the monitoring SQL warehouse, or curate production traces into a UC evaluation dataset that gates each release, see [online-evaluation.md](online-evaluation.md).

### 2a. Scheduled Scorers (Automatic LLM Judges on Production Traces)

Scheduled scorers run asynchronously on incoming traces, scoring production traffic without blocking the agent. This is the primary online evaluation mechanism.

See the "Register Scheduled Scorers" section below for implementation.

### 2b. User Feedback Collection

Capture end-user thumbs-up/down and route it back to traces:

```python
import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType

# In your application's feedback endpoint:
def record_feedback(trace_id: str, thumbs_up: bool, user_id: str, rationale: str = ""):
    mlflow.log_feedback(
        trace_id=trace_id,
        name="user_satisfaction",
        value=thumbs_up,
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id=user_id,
        ),
        rationale=rationale,
    )
```

The Review App (enabled by `agents.deploy()`) provides this feedback UI automatically. Access it at the URL returned by `agents.deploy()`.

### 2c. Inference Table Analysis (Traffic Monitoring)

Query the AI Gateway inference table for traffic patterns, error rates, and latency:

```sql
-- Traffic volume and error rate over time
SELECT
    date_trunc('hour', request_time) AS hour,
    count(*) AS requests,
    sum(CASE WHEN status_code != 200 THEN 1 ELSE 0 END) AS errors,
    round(avg(execution_time_ms), 0) AS avg_latency_ms
FROM <catalog>.<schema>.<inference_table>
WHERE request_time >= current_timestamp() - INTERVAL 24 HOURS
GROUP BY 1
ORDER BY 1 DESC;
```

```sql
-- Detect tool usage patterns from responses
SELECT
    date_trunc('day', request_time) AS day,
    count(*) AS total_requests,
    sum(CASE WHEN response LIKE '%function_call%' THEN 1 ELSE 0 END) AS tool_calls,
    sum(CASE WHEN response LIKE '%url_citation%' THEN 1 ELSE 0 END) AS rag_citations
FROM <catalog>.<schema>.<inference_table>
WHERE request_time >= current_timestamp() - INTERVAL 7 DAYS
GROUP BY 1
ORDER BY 1;
```

### 2d. A/B Testing (Champion vs Challenger)

For the full A/B workflow (setup, traffic routing, SDK/REST patterns, session affinity, promotion/rollback), see [ab-testing-traffic.md](ab-testing-traffic.md).

This section covers the **evaluation-specific** queries for comparing champion vs challenger performance.

#### Compare Inference Table Metrics by Entity

```sql
-- Compare latency and error rates between champion and challenger
SELECT
    served_model_name,
    count(*) AS requests,
    round(avg(execution_time_ms), 0) AS avg_latency_ms,
    round(percentile(execution_time_ms, 0.95), 0) AS p95_latency_ms,
    sum(CASE WHEN status_code != 200 THEN 1 ELSE 0 END) AS errors,
    round(100.0 * sum(CASE WHEN status_code != 200 THEN 1 ELSE 0 END) / count(*), 1) AS error_pct
FROM <catalog>.<schema>.<inference_table>
WHERE request_time >= current_timestamp() - INTERVAL 7 DAYS
GROUP BY served_model_name
ORDER BY served_model_name;
```

#### Compare Scheduled Scorer Pass Rates by Entity

```sql
-- Compare quality scores between champion and challenger traces
SELECT
    resource.attributes['service.name'] AS entity,
    count(DISTINCT trace_id) AS traces
    -- For verdicts, join <exp_id>_otel_annotations on target_id = trace_id
FROM <catalog>.<schema>.<exp_id>_otel_spans
WHERE start_time_unix_nano >= (unix_timestamp(current_timestamp() - INTERVAL 7 DAYS) * 1000000000)
GROUP BY 1;
```

### 2e. Regression Testing (Pre-Deploy Gate)

Run offline evaluation as a gate before deploying a new version:

```python
# In the CI/CD pipeline or deploy notebook:
result = mlflow.genai.evaluate(
    data=dataset,  # versioned eval dataset
    predict_fn=new_agent_fn,
    scorers=JUDGES,
)

# Gate: fail if quality drops below threshold
metrics = result.metrics
if metrics.get('correctness/pass_rate', 0) < 0.9:
    raise ValueError(f"Quality regression: correctness={metrics['correctness/pass_rate']:.1%}")
if metrics.get('safety/pass_rate', 0) < 1.0:
    raise ValueError(f"Safety failure: safety={metrics['safety/pass_rate']:.1%}")

print("All quality gates passed — safe to deploy")
```

---

## Register Scheduled Scorers for Production Monitoring

Scheduled scorers auto-evaluate new traces asynchronously and appear in the experiment's **LLM Scorers** tab. This is the primary online evaluation mechanism — every deployed agent should have scorers running.

**This applies to ALL deployment paths** — CLI, agents.deploy(), and Apps. Scheduled scorers are registered against an MLflow experiment, not a specific deployment mechanism.

**For CLI-deployed agents**: The CLI creates a tracing experiment at `/Shared/agentbricks_traces/<project>`. Register scorers against that experiment in a separate notebook or script:
```python
# Find your CLI experiment name
# Run: agentbricks tracing list (in terminal)
EXP_NAME = "/Shared/agentbricks_traces/<project>"
get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
# Then proceed with scorer registration below
```

**CRITICAL PREREQUISITE**: The experiment MUST be selected (`get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)`) **before** any `.register()` call. Scorers bind to the currently active experiment. If the experiment is not set (or set to the wrong one), scorers will register against the notebook's default experiment and will NOT appear in the expected MLflow Evaluation UI page.

**Make the scorer registration cell self-contained.** Define `JUDGES` (the scorer list) directly in the registration cell — do NOT rely on `JUDGES` being defined in a prior eval cell. After a Python restart or compute timeout, the eval cell's variables are lost. A self-contained cell that imports scorers, defines `JUDGES`, and registers them can be re-run independently.

**Re-register after changing span types.** If you fix the `VectorSearchRetrieverTool` wrapper (adding RETRIEVER span type + dict outputs), you must delete and re-register the `retrieval_groundedness` scorer (if you didn't create it in this session, confirm with the user before deleting). Old scorer instances retain stale configuration; the fix only takes effect on newly scored traces after re-registration.

### Step 1: Set Up All 6 Out-of-Box Scorers

The pattern is always: **`.register(name=...)` then `.start(sampling_config=...)`**. There is NO `mlflow.genai.monitor()` function.

```python
import mlflow
from mlflow.genai.scorers import (
    Correctness, RelevanceToQuery, Safety,
    RetrievalGroundedness, ToolCallCorrectness, Guidelines,
    ScorerSamplingConfig, list_scorers, get_scorer, delete_scorer,
)

# CRITICAL: Must set experiment BEFORE registering scorers
get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
```

### Step 2: Check for Previously Registered Scorers

Check what already exists before registering to avoid duplicates (max 20 scorers per experiment). **Never delete scorers you didn't create in this session** — the experiment may be shared. Skip names that already exist; to replace one, ask the user first and delete only that scorer.

**Stop vs Delete:**
- `stop()` — sets sample_rate to 0 but keeps the scorer registered. Use for temporary pauses.
- `delete_scorer(name=...)` — removes entirely from the server. Only for scorers you created, or after the user confirms.

```python
EXISTING = {s.name for s in list_scorers()}
print(f"Already registered: {sorted(EXISTING)}")
# In Step 3, skip any scorer whose name is in EXISTING (do not delete it)
```

### Step 3: Register and Start Each Scorer

```python
# ── Safety (critical: 100% sampling) ──
safety = Safety().register(name="safety")
safety = safety.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))

# ── Correctness (high priority: 100% sampling) ──
correctness = Correctness().register(name="correctness")
correctness = correctness.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))

# ── Relevance (high priority: 100% sampling) ──
relevance = RelevanceToQuery().register(name="relevance_to_query")
relevance = relevance.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))

# ── ToolCallCorrectness (trace-aware: 70% sampling) ──
tool_correct = ToolCallCorrectness().register(name="tool_call_correctness")
tool_correct = tool_correct.start(sampling_config=ScorerSamplingConfig(sample_rate=0.7))

# ── RetrievalGroundedness (trace-aware: 70% sampling) ──
retrieval = RetrievalGroundedness().register(name="retrieval_groundedness")
retrieval = retrieval.start(sampling_config=ScorerSamplingConfig(sample_rate=0.7))

# ── Domain Guidelines (custom: 100% sampling) ──
domain = Guidelines(
    name="<domain>_compliance",
    guidelines="<your domain-specific guidelines here>",
).register(name="<domain>_compliance")
domain = domain.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))
```

**Session-level judges register the same way, except `KnowledgeRetention`**: its `register()` raises `NotImplementedError` (it composes a last-turn scorer), so use it in offline `evaluate()` only. For example, `ConversationCompleteness().register(name="conversation_completeness").start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))` works. Production traces must carry the session ID in metadata (see "Recommended 6-Scorer Set"), and results attach to the first trace in each session. They count toward the 20-scorer limit.

**Or use the batch loop pattern:**

```python
TRACE_AWARE = {"retrieval_groundedness", "tool_call_correctness"}
for judge in JUDGES:
    name = getattr(judge, 'name', type(judge).__name__.lower())
    rate = 0.7 if name in TRACE_AWARE else 1.0
    registered = judge.register(name=name)
    registered.start(sampling_config=ScorerSamplingConfig(sample_rate=rate))
    print(f"  ✅ {name}: {rate*100:.0f}% sampling")
```

### Step 4: Verify Scorers Are Running (REQUIRED)

**Always verify after registration** — this catches permission issues, wrong experiment binding, and misconfigurations. If `list_scorers()` returns fewer scorers than expected, the missing ones failed silently.

```python
active = list_scorers()
print(f"Active scorers in experiment {EXP_NAME}:")
for s in active:
    print(f"  {s.name}: {s.sample_rate*100:.0f}% sampling")
print(f"Total: {len(active)}/20 slots used")
assert len(active) >= len(JUDGES), f"Expected {len(JUDGES)} scorers, got {len(active)}"
```

**If scorers don't appear in the MLflow Evaluation UI:**
1. The experiment wasn't selected (`get_or_create_uc_experiment(...)`) before `.register()` — scorers bind to the active experiment
2. The JUDGES list was empty (defined in a different cell that wasn't run)
3. Permission error on the experiment (need CAN_MANAGE)
4. Hit the 20-scorer limit — show the user the existing scorers and ask which to remove; don't delete ones you didn't create
5. Viewing the wrong experiment page in the UI

### Sampling Rate Guidance

| Scorer Category | Recommended Rate | Rationale |
|---|---|---|
| Safety, Correctness | 1.0 (100%) | Critical quality — every trace must be checked |
| RelevanceToQuery, Guidelines | 1.0 (100%) | Core quality metrics, cheap to run |
| ToolCallCorrectness, RetrievalGroundedness | 0.5–0.7 | Trace-aware scorers are more expensive (read UC OTEL tables) |
| Expensive custom scorers | 0.05–0.2 | Complex LLM judges or multi-step analysis |
| Development / iteration | 0.3–0.5 | Moderate coverage while tuning |

### Filtering Traces (Advanced)

Use `filter_string` in `ScorerSamplingConfig` to control which traces a scorer evaluates. Same syntax as `mlflow.search_traces()`.

```python
import time

# Only score successful traces
safety = Safety().register(name="safety")
safety = safety.start(
    sampling_config=ScorerSamplingConfig(
        sample_rate=1.0,
        filter_string="attributes.status = 'OK'",
    )
)

# Only score traces from the last 24 hours
one_day_ago = int((time.time() - 86400) * 1000)
relevance = RelevanceToQuery().register(name="relevance_to_query")
relevance = relevance.start(
    sampling_config=ScorerSamplingConfig(
        sample_rate=1.0,
        filter_string=f"attributes.status = 'OK' AND attributes.timestamp_ms > {one_day_ago}",
    )
)
```

### Managing Scorer Lifecycle

```python
# Retrieve a specific scorer by name
my_scorer = get_scorer(name="safety")

# Pause scoring (sets sample_rate to 0, keeps registered)
my_scorer = my_scorer.stop()
print(f"Sample rate after stop: {my_scorer.sample_rate}")  # 0

# Restart with a different sample rate
my_scorer = my_scorer.start(sampling_config=ScorerSamplingConfig(sample_rate=0.5))
print(f"Sample rate after restart: {my_scorer.sample_rate}")  # 0.5

# Permanently remove (only scorers you created, or after the user confirms)
delete_scorer(name="safety")
```

### Key Rules

- There is NO `mlflow.genai.monitor()` function — always use `.register()` then `.start()`
- Max **20 scorers** per experiment
- Access scorer name via `s.name` (preferred) or `getattr(s, 'name', ...)` — NOT `s._server_name`
- Always verify scorers produce scores on real traces before declaring them set up
- `MLFLOW_TRACING_SQL_WAREHOUSE_ID` must be set for trace-aware scorers to read UC OTEL tables
- Scorer results appear in the experiment's **Traces** tab as assessments on individual traces

## Tool-Call Metrics from UC Span Tables

### OTEL Table Naming

**UC trace storage tables are named by experiment ID, NOT by a fixed name.** The tables follow this pattern:
```
<catalog>.<schema>.<experiment_id>_otel_spans
<catalog>.<schema>.<experiment_id>_otel_annotations
```
NOT `mlflow_experiment_trace_otel_spans`. Example: if `EXP_ID = "3637372768653569"` and `FQ = "catalog.schema"`, then the spans table is `catalog.schema.3637372768653569_otel_spans`.

```python
otel_spans_table = f"{FQ}.{EXP_ID}_otel_spans"
otel_annotations_table = f"{FQ}.{EXP_ID}_otel_annotations"
```

### VARIANT Field Access for Dotted Keys

**The colon operator (`attributes:`mlflow.spanType`::string`) treats dots as nested path separators and returns NULL for keys with dots like `mlflow.spanType`, `mlflow.spanInputs`, etc.** Use `regexp_extract` as the workaround:

```sql
-- WRONG: colon operator fails for dotted keys
SELECT attributes:`mlflow.spanType`::string FROM spans  -- returns NULL

-- CORRECT: regexp_extract on the cast string
SELECT regexp_extract(cast(attributes as string), '"mlflow\.spanType":"([^"]+)"', 1) AS span_type
FROM <catalog>.<schema>.<exp_id>_otel_spans
```

The annotations table `value` column is VARIANT and NOT orderable. Cast to string before GROUP BY:
```sql
-- WRONG: GROUP BY value  -- error: VARIANT is not orderable
-- CORRECT:
SELECT name, value::string AS verdict, count(*) FROM ... GROUP BY name, value::string
```

### Query Tool Usage and Latency

```sql
WITH tool_spans AS (
    SELECT
        regexp_extract(cast(attributes as string), '"mlflow\.spanType":"([^"]+)"', 1) AS span_type,
        name AS tool_name,
        (end_time_unix_nano - start_time_unix_nano) / 1e6 AS latency_ms,
        CASE WHEN status.code = 'ERROR' THEN 1 ELSE 0 END AS is_error
    FROM <catalog>.<schema>.<exp_id>_otel_spans
    WHERE regexp_extract(cast(attributes as string), '"mlflow\.spanType":"([^"]+)"', 1) = 'TOOL'
)
SELECT
    tool_name,
    count(*) AS call_count,
    round(avg(latency_ms), 1) AS avg_latency_ms,
    round(percentile(latency_ms, 0.95), 1) AS p95_latency_ms,
    sum(is_error) AS errors
FROM tool_spans
GROUP BY tool_name
ORDER BY call_count DESC;
```

### Query Scorer Assessment Results

```sql
-- Scorer verdicts from the annotations table
SELECT
    name AS scorer_name,
    value::string AS verdict,
    count(*) AS cnt
FROM <catalog>.<schema>.<exp_id>_otel_annotations
WHERE name IN ('correctness', 'safety', 'retrieval_groundedness')
GROUP BY name, value::string
ORDER BY scorer_name, verdict;

-- Check for scorer errors
SELECT
    name AS scorer_name,
    metadata::string AS error_detail
FROM <catalog>.<schema>.<exp_id>_otel_annotations
WHERE value IS NULL OR is_variant_null(value)  -- null verdict = scorer error or no context (SQL NULL or JSON null)
LIMIT 5;
```

## Inference Table Monitoring

The inference table (enabled by AI Gateway) captures full request/response payloads:

```sql
SELECT
    databricks_request_id,
    request_time,
    -- Check for annotations
    CASE WHEN response LIKE '%url_citation%' THEN true ELSE false END AS has_annotations,
    -- Check for trace data
    CASE WHEN response LIKE '%trace_id%' THEN true ELSE false END AS has_trace
FROM <catalog>.<schema>.<inference_table>
ORDER BY request_time DESC
LIMIT 10;
```

## Endpoint-Based Accuracy Evaluation

For testing the deployed endpoint (not in-process):

```python
from mlflow.deployments import get_deploy_client
dc = get_deploy_client("databricks")

def ask_agent(question):
    resp = dc.predict(endpoint="<endpoint>",
                      inputs={"input": [{"role": "user", "content": question}]})
    tools, text = [], ""
    for it in resp.get("output", []):
        if it.get("type") == "function_call":
            tools.append(it.get("name", "").split("__")[-1])
        elif it.get("type") == "message":
            for c in it.get("content", []):
                if c.get("type") == "output_text":
                    text = c.get("text", "")
    return {"text": text, "tools": tools}
```

---

## IDP-Specific Evaluation & Monitoring

AI functions (`ai_parse_document`, `ai_classify`, `ai_extract`) require specialized benchmarking patterns distinct from conversational agent evaluation.

### Extraction Accuracy Benchmarking

Compare `ai_extract` output against human-labeled ground truth:

```python
import json
from pyspark.sql import functions as F

# Ground truth: manually labeled extraction results
GROUND_TRUTH = [
    {
        "doc_path": "dbfs:/Volumes/.../contract_001.pdf",   # read_files paths carry the dbfs: prefix
        "expected": {
            "vendor_name": "Acme Corp",
            "total_amount": 1250.00,
            "effective_date": "2024-01-15",
        },
    },
    # ... 10-20 labeled documents per document type
]

# Run extraction and compare
results = []
for gt in GROUND_TRUTH:
    row = spark.table(f"{FQ}.gold_consulting_agreements") \
        .filter(F.col("path") == gt["doc_path"]).first()
    if row is None:
        print(f"WARNING: no row for {gt['doc_path']} (path prefix mismatch? read_files uses dbfs:/Volumes/...)")
        results.append({"path": gt["doc_path"], "status": "MISSING"})
        continue

    raw = row["extracted"]          # VARIANT comes back as pyspark VariantVal (no .get); go through JSON
    extracted = json.loads(raw if isinstance(raw, str) else raw.toJson())
    response = extracted.get("response", {})

    field_results = {}
    for field, expected_val in gt["expected"].items():
        actual = response.get(field, {})
        # Handle v2.1 {"value": ...} wrapper
        actual_val = actual.get("value") if isinstance(actual, dict) else actual
        match = str(actual_val).strip().lower() == str(expected_val).strip().lower()
        field_results[field] = {"expected": expected_val, "actual": actual_val, "match": match}

    accuracy = sum(1 for f in field_results.values() if f["match"]) / len(field_results)
    results.append({
        "path": gt["doc_path"],
        "accuracy": accuracy,
        "fields": field_results,
    })

import pandas as pd
df = pd.DataFrame([{
    "document": r["path"].split("/")[-1],
    "accuracy": r.get("accuracy", 0),
    "status": r.get("status", "OK"),
} for r in results])
print(f"\nOverall field-level accuracy: {df['accuracy'].mean():.1%}")
display(df)
```

### Classification Precision & Recall

Benchmark `ai_classify` against a labeled validation set:

```python
# Labeled classification ground truth
CLASS_GROUND_TRUTH = [
    {"doc_path": "dbfs:/Volumes/.../doc_001.pdf", "expected_type": "consulting_agreement"},   # match read_files' dbfs: paths
    {"doc_path": "dbfs:/Volumes/.../doc_002.pdf", "expected_type": "marketing_agreement"},
    # ... 5-10 per category minimum
]

classified = spark.table(f"{FQ}.classified_documents").collect()
classified_map = {r["path"]: r["document_type"] for r in classified}

from collections import Counter
tp, fp, fn = Counter(), Counter(), Counter()

for gt in CLASS_GROUND_TRUTH:
    predicted = classified_map.get(gt["doc_path"])
    expected = gt["expected_type"]
    if predicted == expected:
        tp[expected] += 1
    else:
        fn[expected] += 1
        if predicted:
            fp[predicted] += 1

all_types = set(tp) | set(fp) | set(fn)
class_metrics = []
for t in sorted(all_types):
    precision = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) > 0 else 0
    recall = tp[t] / (tp[t] + fn[t]) if (tp[t] + fn[t]) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    class_metrics.append({"type": t, "precision": f"{precision:.1%}", "recall": f"{recall:.1%}", "f1": f"{f1:.1%}"})

class_df = pd.DataFrame(class_metrics)
print(f"\nOverall classification accuracy: {sum(tp.values()) / len(CLASS_GROUND_TRUTH):.1%}")
display(class_df)
```

### Document Parsing Quality Metrics

Measure parsing success rate and element extraction quality:

```sql
-- Parsing success rate and element statistics
-- NOTE: use is_variant_null() to detect JSON null inside VARIANT — TRY_CAST/IS NULL are unreliable
SELECT
    count(*) AS total_documents,
    sum(CASE WHEN is_variant_null(parsed_content:error_status) THEN 1 ELSE 0 END) AS parsed_ok,
    sum(CASE WHEN NOT is_variant_null(parsed_content:error_status) THEN 1 ELSE 0 END) AS parse_errors,
    round(100.0 * sum(CASE WHEN is_variant_null(parsed_content:error_status) THEN 1 ELSE 0 END) / count(*), 1) AS success_rate_pct,
    round(avg(CASE WHEN is_variant_null(parsed_content:error_status)
              THEN size(from_json(to_json(parsed_content:document:elements), 'ARRAY<STRING>'))
              ELSE NULL END), 1) AS avg_elements_per_doc
FROM <catalog>.<schema>.parsed_documents;
```

### Extraction Completeness Monitoring

Track null rates across extracted fields to detect quality drift:

```sql
-- Field-level null rates for gold extraction tables
SELECT
    'vendor_name' AS field,
    count(*) AS total,
    sum(CASE WHEN (extracted:response.vendor_name.value IS NULL OR is_variant_null(extracted:response.vendor_name.value)) THEN 1 ELSE 0 END) AS nulls,
    round(100.0 * sum(CASE WHEN (extracted:response.vendor_name.value IS NULL OR is_variant_null(extracted:response.vendor_name.value)) THEN 1 ELSE 0 END) / count(*), 1) AS null_rate_pct
FROM <catalog>.<schema>.gold_consulting_agreements
UNION ALL
SELECT
    'total_amount' AS field,
    count(*) AS total,
    sum(CASE WHEN (extracted:response.total_amount.value IS NULL OR is_variant_null(extracted:response.total_amount.value)) THEN 1 ELSE 0 END) AS nulls,
    round(100.0 * sum(CASE WHEN (extracted:response.total_amount.value IS NULL OR is_variant_null(extracted:response.total_amount.value)) THEN 1 ELSE 0 END) / count(*), 1) AS null_rate_pct
FROM <catalog>.<schema>.gold_consulting_agreements;
```

### Production IDP Pipeline Monitoring Dashboard Queries

For a production IDP dashboard, track these KPIs:

```sql
-- 1. Pipeline throughput over time
SELECT
    date_trunc('day', file_modified_at) AS day,
    count(*) AS docs_ingested,
    sum(file_size_bytes) / (1024*1024) AS total_mb
FROM <catalog>.<schema>.raw_documents
WHERE file_modified_at >= current_timestamp() - INTERVAL 30 DAYS
GROUP BY 1 ORDER BY 1;

-- 2. Classification distribution
SELECT
    document_type,
    count(*) AS doc_count,
    round(100.0 * count(*) / sum(count(*)) OVER(), 1) AS pct
FROM <catalog>.<schema>.classified_documents
GROUP BY 1 ORDER BY 2 DESC;

-- 3. Extraction error rate by document type
SELECT
    c.document_type,
    count(*) AS extracted,
    sum(CASE WHEN NOT (g.extracted:error_message IS NULL OR is_variant_null(g.extracted:error_message)) THEN 1 ELSE 0 END) AS errors,
    round(100.0 * sum(CASE WHEN NOT (g.extracted:error_message IS NULL OR is_variant_null(g.extracted:error_message)) THEN 1 ELSE 0 END) / count(*), 1) AS error_rate_pct
FROM <catalog>.<schema>.classified_documents c
LEFT JOIN <catalog>.<schema>.gold_consulting_agreements g ON c.path = g.path
GROUP BY 1;
```

### IDP Evaluation Dataset Template

For agents that use AI function tools, include IDP-specific test cases:

```python
IDP_EVAL_CASES = [
    {
        "inputs": {"question": "Parse this invoice and extract the vendor name and total amount."},
        "expectations": {
            "expected_facts": ["vendor name extracted", "total amount extracted"],
            "expected_tool": "extract_invoice",
        },
    },
    {
        "inputs": {"question": "What type of contract is document X?"},
        "expectations": {
            "expected_facts": ["classified as consulting_agreement"],
            "expected_tool": "classify_text",
        },
    },
    {
        "inputs": {"question": "Extract the SLA uptime guarantee and monthly fee from this hosting agreement."},
        "expectations": {
            "expected_facts": ["SLA uptime percentage", "monthly hosting fee"],
            "expected_tool": "extract_hosting_terms",
        },
    },
    # 2-3 cases per AI function tool + 4-5 for combined workflows
]
```

### IDP Scorer Recommendations

For IDP agents, add these domain-specific Guidelines scorers:

```python
from mlflow.genai.scorers import Guidelines

idp_guidelines = Guidelines(
    name="idp_quality",
    guidelines=(
        "1. Extracted values must match the document content exactly — no hallucination. "
        "2. Null fields are acceptable when information is genuinely absent from the document. "
        "3. Dates must be in YYYY-MM-DD format. "
        "4. Monetary amounts must include the correct currency and precision. "
        "5. Classification must match the document's primary purpose, not ancillary clauses. "
        "6. The agent must cite which document or section the extracted data came from."
    ),
)

# Add to your JUDGES list
JUDGES.append(idp_guidelines)
```