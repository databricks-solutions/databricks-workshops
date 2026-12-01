# Agent Architecture Reference

## How This File Relates to the AgentBricks CLI

**If using the CLI** (`agentbricks init --framework langgraph`), the scaffolded `agent/agent.py` already implements the LangGraph ResponsesAgent pattern below with a DurableAgentServer runtime. Use this file to:
- **Customize the agent logic** — add UC Function tools, RAG retrieval, system prompt design
- **Add Mason memory** — session memory is auto-wired by the CLI; add long-term memory patterns from the Mason section below
- **Understand the architecture** — what the CLI sets up under the hood, so you can debug and extend

**If using the manual notebook path**, use this file as the primary template for writing `agent.py` from scratch.

---

## ⚠️ CRITICAL: `agent.py` Must Be a Separate File

**The agent class MUST live in a standalone `agent.py` file — not inline in a notebook cell.** This is required for all deployment paths:

- `mlflow.pyfunc.log_model(python_model="agent.py", ...)` expects a file path
- `agentbricks deploy` reads from `agent/agent.py` in the project directory
- `agents.deploy()` deploys a registered model that was logged from a file

### Two-File Pattern (Manual Notebook Path)

The notebook is for **orchestration** (setup, data, evaluation, scorer registration). The agent is a **separate file**:

```
my-project/
├── Pricing Agent Demo.py          # Notebook: setup, tools, KB, eval, scorers
├── agent.py                        # Agent class: ResponsesAgent subclass
```

**The notebook does NOT contain the agent class.** It:
1. Creates UC functions, AI Search indexes, data pipelines
2. Tests the agent interactively (`graph.invoke(...)` for quick iteration)
3. Logs the agent model: `mlflow.pyfunc.log_model(python_model="agent.py", ...)`
4. Runs evaluation: `mlflow.genai.evaluate(predict_fn=..., ...)`
5. Registers scheduled scorers

**The `agent.py` file contains:**
1. The `ResponsesAgent` subclass (or plain LangGraph graph with `mlflow.models.set_model()`)
2. All imports the agent needs at serving time
3. The trace routing boilerplate for serving containers
4. Constants (catalog, schema, endpoint names) — NOT `spark`, `dbutils`, or notebook-only APIs

**Why this matters:**
- **Serving containers can't run notebooks** — they load `agent.py` as a Python module
- **Dependencies are isolated** — the agent file declares exactly what the serving container needs
- **Testing is cleaner** — you can unit-test `agent.py` independently with `pytest`
- **Version control works** — a single Python file diffs cleanly; notebook JSON doesn't

### When Inline Notebook Code Is OK

Inline agent code (no separate file) is fine for:
- **Interactive demos / learning** — quick iteration in a notebook, no deployment needed
- **Prototyping** — testing tool combinations before committing to a file
- **Evaluation-only runs** — `mlflow.genai.evaluate()` with a `predict_fn` that calls `graph.invoke()` directly

But the moment you need to deploy (`agents.deploy()` or `agentbricks deploy`), extract the agent into a file.

### How to Create `agent.py` from a Notebook

When using the Databricks Assistant to build an agent:
1. Use `createAsset` to create a workspace file named `agent.py` in the same directory as the notebook
2. Write the `ResponsesAgent` subclass into that file (use the template below)
3. In the notebook's logging cell, reference it: `python_model=os.path.join(os.getcwd(), "agent.py")`

---

## LangGraph ResponsesAgent Pattern

The production-proven pattern: subclass `mlflow.pyfunc.ResponsesAgent`, wrap a LangGraph `StateGraph` with tool nodes, and emit Responses API-compatible output items.

### agent.py Template

```python
"""<Project> assistant — LangGraph ResponsesAgent with UC Function tools
and AI Search (formerly Vector Search) retrieval over the knowledge base."""
import mlflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest, ResponsesAgentResponse, ResponsesAgentStreamEvent,
    to_chat_completions_input,
)
from databricks_langchain import ChatDatabricks, DatabricksFunctionClient, UCFunctionToolkit, VectorSearchRetrieverTool
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
import json, re, os, uuid
from typing import Annotated, Generator, Sequence, TypedDict

# ── Trace destination for serving container → UC export ──────────────────
# The serving container does NOT auto-route traces to UC.
# This reads the experiment's databricksTraceDestinationPath tag.
if os.environ.get("ENABLE_MLFLOW_TRACING") == "true":
    try:
        mlflow.set_experiment(
            experiment_id=os.environ.get("MLFLOW_EXPERIMENT_ID"))
    except Exception:
        pass

CATALOG, SCHEMA = "<catalog>", "<schema>"
FQ = f"{CATALOG}.{SCHEMA}"
LLM_ENDPOINT = "databricks-claude-sonnet-4-5"  # or any Foundation Model API endpoint
VS_INDEX = f"{FQ}.<index_name>"
# Retriever columns MUST exist in your AI Search index (else "Requested columns to fetch are not present
# in index"), and the citation regex in _extract_sources reads the title/doc columns by these names.
VS_TITLE_COL, VS_TEXT_COL, VS_DOC_COL = "<title_col>", "<text_col>", "<doc_name_col>"   # e.g. doc_title, chunk_text, file_name
UC_FUNCTIONS = [
    f"{FQ}.<function_1>",
    f"{FQ}.<function_2>",
]
SYSTEM_PROMPT = (
    "You are <role>. Use the knowledge-base retriever for <topic> questions. "
    "Use <tool_name> to <action>. Cite knowledge-base doc titles. Be concise."
)


class State(TypedDict):
    messages: Annotated[Sequence, add_messages]


class MyAgent(ResponsesAgent):
    def __init__(self):
        self.llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)
        # databricks-langchain 0.22: UCFunctionToolkit needs an explicit client (else "No client provided").
        # It opens a serverless Spark Connect session at load, so add "databricks-connect>=15.1.0" and
        # "pyarrow<18" to pip_requirements; otherwise model load fails in serving (verified on a live endpoint).
        self.tools = list(UCFunctionToolkit(function_names=UC_FUNCTIONS, client=DatabricksFunctionClient()).tools)
        self.tools.append(VectorSearchRetrieverTool(
            index_name=VS_INDEX, num_results=4,
            columns=[VS_TITLE_COL, VS_TEXT_COL, VS_DOC_COL]))
        self.llm_with_tools = self.llm.bind_tools(self.tools)

    def _graph(self):
        def call_model(state):
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
            return {"messages": [self.llm_with_tools.invoke(msgs)]}

        def should_continue(state):
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else "end"

        g = StateGraph(State)
        g.add_node("agent", RunnableLambda(call_model))
        # If RetrievalGroundedness is in your scorers, wrap the retriever in the RETRIEVER-span BaseTool from
        # evaluation-monitoring.md → "Critical: RetrievalGroundedness Requires RETRIEVER Spans" first; ToolNode
        # alone emits TOOL spans and the scorer silently gets no context.
        g.add_node("tools", ToolNode(self.tools))
        g.set_entry_point("agent")
        g.add_conditional_edges("agent", should_continue,
                                {"tools": "tools", "end": END})
        g.add_edge("tools", "agent")
        return g.compile()

    @staticmethod
    def _extract_sources(content: str) -> list[dict]:
        """Parse the AI Search retriever (VectorSearchRetrieverTool) ToolMessage for source doc titles."""
        # Keys in the tool output are your index's column names (VS_TITLE_COL / VS_DOC_COL above)
        titles = re.findall(rf"'{VS_TITLE_COL}':\s*'([^']*)'", content)
        doc_names = re.findall(rf"'{VS_DOC_COL}':\s*'([^']*)'", content)
        seen, sources = set(), []
        for i, title in enumerate(titles):
            if title not in seen:
                seen.add(title)
                doc_name = doc_names[i] if i < len(doc_names) else ""
                sources.append({"title": title, "doc_name": doc_name})
        return sources

    @staticmethod
    def _build_annotations(final_text: str, sources: list[dict]) -> list[dict]:
        """Build url_citation annotations for source titles found in text."""
        annotations = []
        for src in sources:
            title = src["title"]
            start = 0
            while True:
                idx = final_text.find(title, start)
                if idx == -1:
                    break
                annotations.append({
                    "type": "url_citation",
                    "start_index": idx,
                    "end_index": idx + len(title),
                    "title": title,
                    "url": f"uc://ai_search/{VS_INDEX}?doc={src.get('doc_name', '')}",
                })
                start = idx + len(title)
        return annotations

    def _run(self, req: ResponsesAgentRequest):
        """Run graph; return (final_text, output_items)."""
        msgs = to_chat_completions_input([m.model_dump() for m in req.input])
        result = self._graph().invoke({"messages": msgs})
        items, final_text, sources = [], "", []

        for i, m in enumerate(result["messages"]):
            # CRITICAL: arguments must be json.dumps string, not dict
            for tc in (getattr(m, "tool_calls", None) or []):
                items.append(self.create_function_call_item(
                    id=f"fc_{i}", call_id=tc.get("id", f"call_{i}"),
                    name=tc.get("name", ""),
                    arguments=json.dumps(tc.get("args", {}))))

            # CRITICAL: use function_call_output, not raw ToolMessage
            if isinstance(m, ToolMessage):
                content = m.content if isinstance(m.content, str) else json.dumps(m.content)
                items.append(self.create_function_call_output_item(
                    call_id=m.tool_call_id, output=content))
                sources.extend(self._extract_sources(content))

            if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
                c = m.content   # may be a list of content blocks; str() would leak a Python repr
                txt = c if isinstance(c, str) else "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
                if txt.strip():
                    final_text = txt

        # Build text output with source annotations
        annotations = self._build_annotations(final_text, sources)
        text_item = self.create_text_output_item(text=final_text, id="msg_final")
        if annotations:
            if hasattr(text_item, "model_dump"):
                d = text_item.model_dump()
                d["annotations"] = annotations
                text_item = d
            elif isinstance(text_item, dict):
                text_item["annotations"] = annotations
        items.append(text_item)
        return final_text, items

    def predict(self, req: ResponsesAgentRequest) -> ResponsesAgentResponse:
        _, items = self._run(req)
        return ResponsesAgentResponse(output=items)

    def predict_stream(self, req: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        _, items = self._run(req)
        for it in items:
            yield ResponsesAgentStreamEvent(type="response.output_item.done", item=it)


mlflow.langchain.autolog()
mlflow.models.set_model(MyAgent())
```

## Agent Tool Types — Overview

Agents on Databricks can use multiple tool types. Choose based on governance needs, latency, and integration pattern:

| Tool Type | Best For | Governance | Latency | Binding |
|---|---|---|---|---|
| **UC Functions (SQL)** | Data lookups, model scoring, SQL queries | Full UC ACLs + lineage | Serverless SQL | `UCFunctionToolkit` |
| **UC Functions (Python)** | Complex logic, API calls, custom computation | Full UC ACLs + lineage | Serverless Python | `UCFunctionToolkit` |
| **AI Search** (formerly Vector Search) | RAG retrieval over document knowledge bases | UC-governed index | Low (vector similarity) | `VectorSearchRetrieverTool` |
| **MCP Servers** | External services (GitHub, Slack, Jira, etc.), Databricks managed tools | Unity Gateway + UC permissions | Varies (network) | `DatabricksMCPServer` |
| **Custom LangChain tools** | Lightweight in-process logic (no governance needed) | None (code-only) | In-process | `@tool` decorator |

**Recommendation**: Use UC Functions for any tool that accesses data or needs governance. Use MCP for external service integrations. Use AI Search for RAG. Reserve custom tools for simple in-process helpers.

---

## UC Function Tools (SQL)

Create governed SQL functions that become agent tools via `UCFunctionToolkit`. The function's **COMMENT** is what the LLM reads to decide when to call the tool — write it like a tool description, not a code comment.

### SQL UC Function — Model Scoring

```sql
CREATE OR REPLACE FUNCTION <catalog>.<schema>.score_applicant(
  credit_score INT COMMENT 'FICO credit score (300-850)',
  dti DOUBLE COMMENT 'Debt-to-income ratio as decimal (e.g. 0.35)',
  annual_income DOUBLE COMMENT 'Annual income in USD',
  loan_amount DOUBLE COMMENT 'Requested loan amount in USD'
) RETURNS TABLE (pd_score DOUBLE)
COMMENT 'Scores a loan applicant probability of default using the champion underwriting model. Returns a PD score between 0 and 1 where higher means more risk.'
RETURN
  SELECT ai_query(
    '<serving_endpoint>',
    named_struct(
      'credit_score', credit_score, 'dti', dti,
      'annual_income', annual_income, 'loan_amount', loan_amount
    )
  ).predictions[0] AS pd_score;
```

### SQL UC Function — Data Lookup

```sql
CREATE OR REPLACE FUNCTION <catalog>.<schema>.lookup_order(
  order_id STRING COMMENT 'Order ID to look up, e.g. ORD-1234'
) RETURNS STRING
COMMENT 'Looks up order status, estimated delivery date, and items by order ID. Returns a JSON string with order details or an error message if not found.'
RETURN (
  SELECT to_json(named_struct(
    'order_id', order_id,
    'status', status,
    'eta', estimated_delivery,
    'items', collect_list(item_name)
  ))
  FROM <catalog>.<schema>.orders
  WHERE order_id = lookup_order.order_id
  GROUP BY order_id, status, estimated_delivery
);
```

### COMMENT Best Practices (Critical for Tool Calling)

The `COMMENT` on a UC function is the **tool description** the LLM sees. Poor comments → the LLM won't know when to call the tool or what arguments to pass.

- **Describe the capability, not the implementation**: "Looks up order status and items" not "Runs a SQL query against the orders table"
- **Include input format expectations**: "Order ID in format ORD-XXXX" or "Date in YYYY-MM-DD format"
- **Describe the output**: "Returns a JSON string with fields: status, eta, items" or "Returns probability between 0 and 1"
- **Add parameter COMMENTs**: Each parameter should have its own COMMENT describing format and valid ranges
- **Keep under 500 chars**: The LLM reads all tool descriptions to choose — brevity helps routing accuracy

---

## UC Function Tools (Python)

Use `create_python_function` for tools that need complex logic, external API calls, or libraries not available in SQL. The **docstring** serves the same role as SQL COMMENT — it's the tool description the LLM reads.

### Python UC Function — API Integration

```python
from unitycatalog.ai.core.base import get_uc_function_client

client = get_uc_function_client()

def get_weather(city: str, units: str = "fahrenheit") -> str:
    """
    Gets the current weather for a city.

    Use this tool when the user asks about weather conditions,
    temperature, or forecasts for a specific location.

    Args:
        city (str): City name, e.g. "San Francisco" or "New York".
        units (str): Temperature units — "fahrenheit" or "celsius".
            Defaults to "fahrenheit".

    Returns:
        str: JSON string with temperature, conditions, and humidity.
    """
    import requests
    resp = requests.get(
        f"https://api.weather.example.com/current",
        params={"city": city, "units": units},
        timeout=10,
    )
    return resp.text

client.create_python_function(
    func=get_weather,
    catalog=CATALOG,
    schema=SCHEMA,
    replace=True,
)
```

### Python UC Function Requirements

- **Type hints required**: All parameters and return value must have Python type hints
- **No `*args` / `**kwargs`**: All arguments must be explicitly defined
- **Google-style docstrings**: The toolkit parses these for the LLM. Include clear descriptions for the function AND each argument
- **Import inside the function body**: Libraries must be imported within the function — top-level imports are not resolved at runtime
- **Supported types**: `str`, `int`, `float`, `bool`, `list`, `dict` (must map to SQL-compatible types)

### Testing UC Functions Before Binding

Always test UC functions independently before adding them to the agent:

```python
# Test SQL function
result = spark.sql(f"SELECT * FROM {FQ}.score_applicant(720, 0.35, 85000, 250000)")
display(result)

# Test Python function via toolkit
toolkit = UCFunctionToolkit(function_names=[f"{FQ}.get_weather"])
tool = toolkit.tools[0]
result = tool.invoke({"city": "San Francisco"})
print(result)
```

---

## Binding Tools to the Agent (UCFunctionToolkit)

`UCFunctionToolkit` is the standard way to bind UC Functions to any LangChain/LangGraph agent:

```python
from databricks_langchain import UCFunctionToolkit

# List all UC function tools to bind
FUNC_NAMES = [
    f"{FQ}.lookup_order",
    f"{FQ}.score_applicant",
    f"{FQ}.get_weather",
]

toolkit = UCFunctionToolkit(function_names=FUNC_NAMES)
tools = toolkit.tools  # list of LangChain Tool objects

# Verify tool names and descriptions
for t in tools:
    print(f"  {t.name}: {t.description[:80]}...")
```

In `mlflow.models.log_model`, declare UC Functions as resources for lineage:

```python
from mlflow.models.resources import DatabricksFunction

resources = [DatabricksFunction(function_name=fn) for fn in FUNC_NAMES]
```

---

## AI Search (formerly Vector Search) Knowledge Base

📖 [AI Search](https://docs.databricks.com/aws/en/ai-search/ai-search) · [Create an endpoint and index](https://docs.databricks.com/aws/en/ai-search/create-ai-search) · [Query an index](https://docs.databricks.com/aws/en/ai-search/query-ai-search) · [Python SDK reference](https://api-docs.databricks.com/python/ai-search/databricks.ai_search.html)

**Databricks AI Search is the new name for Databricks Vector Search.** Verified 2026-11-16 against the docs and the current packages:

| What | Use now |
|---|---|
| Python SDK | `pip install databricks-ai-search`, `from databricks.ai_search.client import AISearchClient`. `databricks-vectorsearch` is deprecated (0.82 warns "renamed to databricks-ai-search"); its `databricks.vector_search.*` imports still work as a thin re-export. Method names are unchanged (`create_endpoint`, `create_delta_sync_index`, `get_index`, `similarity_search`, `sync`) |
| **Still named "vector search" and current. Don't rename these** | LangChain/OpenAI `VectorSearchRetrieverTool` and `DatabricksVectorSearch` (databricks-langchain 0.22, databricks-openai 0.18); the MLflow resource `DatabricksVectorSearchIndex`; REST `/api/2.0/vector-search/...`; the SDK services `w.vector_search_endpoints` / `w.vector_search_indexes`; the CLI groups `vector-search-endpoints` / `vector-search-indexes`; the DABs resource `vector_search_endpoints`; the `vector_search()` SQL function; the `ai_enrich` knowledge source `"type": "vector_search"` |

For RAG over document collections. Setup requires: (1) source Delta table with text content, (2) AI Search endpoint, (3) Delta Sync index.

```python
from databricks.ai_search.client import AISearchClient   # pip install databricks-ai-search
vsc = AISearchClient()   # notebook: auth is automatic. Elsewhere pass workspace_url= plus personal_access_token=
                         # (or service_principal_client_id/_secret); with no args it raises InvalidInputException

# Create endpoint (one-time)
vsc.create_endpoint(name="<vs_endpoint>", endpoint_type="STANDARD")   # or "STORAGE_OPTIMIZED"

# Create Delta Sync index with managed embeddings
vsc.create_delta_sync_index(
    endpoint_name="<vs_endpoint>",
    index_name=f"{FQ}.<index_name>",
    source_table_name=f"{FQ}.<docs_table>",
    primary_key="doc_name",
    pipeline_type="TRIGGERED",
    embedding_source_column="text",
    embedding_model_endpoint_name="databricks-gte-large-en",
)
```

Bind to agent as a tool:
```python
from databricks_langchain import VectorSearchRetrieverTool

# Outside a notebook, pass workspace_client=WorkspaceClient() with explicit host/token auth,
# or the tool raises InvalidInputException.
retriever_tool = VectorSearchRetrieverTool(
    index_name=VS_INDEX,
    num_results=4,
    columns=[VS_TITLE_COL, VS_TEXT_COL, VS_DOC_COL],   # must exist in your index (see the template constants)
)

# Add to tools list alongside UC Function tools
tools = list(toolkit.tools) + [retriever_tool]
```

Declare in `mlflow.models.log_model` for lineage:
```python
from mlflow.models.resources import DatabricksVectorSearchIndex
resources.append(DatabricksVectorSearchIndex(index_name=VS_INDEX))
```

---

## MCP Tools (External Services)

Use MCP (Model Context Protocol) to connect agents to external services like GitHub, Slack, Jira, or any Databricks managed MCP server. MCP tools are governed through Unity Gateway.

### Binding MCP Tools to a LangGraph Agent

```python
from databricks.sdk import WorkspaceClient
from databricks_langchain import (
    ChatDatabricks,
    DatabricksMCPServer,
    DatabricksMultiServerMCPClient,
)
from langgraph.prebuilt import create_react_agent

workspace_client = WorkspaceClient()
host = workspace_client.config.host

# Configure MCP server connections
mcp_client = DatabricksMultiServerMCPClient([
    DatabricksMCPServer(
        name="github",
        url=f"{host}/ai-gateway/mcp-services/<catalog>.<schema>.github_mcp",
        workspace_client=workspace_client,
    ),
    DatabricksMCPServer(
        name="unity-catalog",
        url=f"{host}/api/2.0/mcp",  # Databricks built-in UC MCP
        workspace_client=workspace_client,
    ),
])

# MCP tools require async context
async with mcp_client:
    mcp_tools = await mcp_client.get_tools()

    # Combine UC Function tools + MCP tools
    all_tools = list(toolkit.tools) + mcp_tools

    agent = create_react_agent(
        ChatDatabricks(endpoint="databricks-claude-sonnet-4-5"),
        tools=all_tools,
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "List my open GitHub PRs."}]}
    )
```

### MCP Key Points

- MCP servers are registered in Unity Gateway → AI Gateway → MCPs
- Use `DatabricksMultiServerMCPClient` to connect to multiple MCP servers simultaneously
- MCP tools require **async** execution (`async with`, `await`)
- For production agents using MCP, wrap the async MCP client in the agent's `__init__` and manage the lifecycle
- Permissions are governed through Unity Gateway — the agent's service principal needs access grants

---

## Combining Multiple Tool Types

A production agent typically uses a mix of tool types. Here's the recommended pattern:

```python
from databricks_langchain import (
    UCFunctionToolkit,
    VectorSearchRetrieverTool,
    ChatDatabricks,
)

# 1. UC Function tools (governed data access)
uc_toolkit = UCFunctionToolkit(function_names=[
    f"{FQ}.lookup_order",
    f"{FQ}.score_applicant",
])

# 2. AI Search retriever (RAG knowledge base); the tool class keeps its VectorSearch name
retriever = VectorSearchRetrieverTool(
    index_name=VS_INDEX,
    num_results=4,
    columns=[VS_TITLE_COL, VS_TEXT_COL, VS_DOC_COL],   # must exist in your index (see the template constants)
)

# 3. Combine all tools
all_tools = list(uc_toolkit.tools) + [retriever]
# For MCP: + mcp_tools (from async context above)

# 4. Bind to LLM
llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)
llm_with_tools = llm.bind_tools(all_tools)

print(f"Agent has {len(all_tools)} tools:")
for t in all_tools:
    print(f"  - {t.name}")
```

### Declaring All Resources for Lineage

When logging the model, declare ALL tool dependencies so MLflow tracks lineage:

```python
from mlflow.models.resources import (
    DatabricksFunction,
    DatabricksVectorSearchIndex,
    DatabricksServingEndpoint,
)

resources = [
    # UC Function tools
    DatabricksFunction(function_name=f"{FQ}.lookup_order"),
    DatabricksFunction(function_name=f"{FQ}.score_applicant"),
    # AI Search index (MLflow resource class keeps its VectorSearch name)
    DatabricksVectorSearchIndex(index_name=VS_INDEX),
    # LLM endpoint
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
]
```


## Multi-Turn Conversation Support

Basic multi-turn works automatically because:
1. The Responses API client sends the full conversation history in `req.input`
2. `to_chat_completions_input()` converts the history to LangChain message format
3. LangGraph's `add_messages` accumulator preserves conversation state
4. The system prompt is prepended fresh on each invocation

For ephemeral sessions (AI Playground, Review App), no special session management is needed — the client maintains history.

---

## Persistent Conversation Memory with Mason (Managed Sessions)

**CLI path**: `agentbricks init` auto-creates both a session store and memory store. `agentbricks sessions bind <name>` rebinds to a different store. The CLI runtime handles session wiring — use the patterns below to customize the memory logic in `agent/agent.py`.

For **durable, cross-session memory** — surviving agent restarts, queryable for audit, and enabling long-term recall — use **Mason managed sessions**, backed by **Lakebase**. All agent memory goes through Mason: sessions for short-term history, memory stores for long-term facts.

📖 [Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) · [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions) · [Self-managed agent memory (legacy)](https://docs.databricks.com/aws/en/agents/agent-memory/self-managed-memory) · [Managed memory stores (legacy)](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory-stores)

> **Legacy: don't use for new agents.** Two older memory approaches are on the [Legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/) page:
> - **Self-managed agent memory (Lakebase)**: your own Postgres tables, LangGraph checkpointers, `w.postgres` connection code.
> - **Managed memory stores (legacy)**: the earlier UC-securable memory store with `CREATE MEMORY STORE` and scopes.
>
> The docs say to use agent memory and agent sessions instead. That's the Mason path below: workspace-scoped stores that Databricks runs on Lakebase for you, Beta, enabled by an admin through the **Agent Memory Sessions** preview.
>
> **Client:** Mason's current Python client is the AgentKit SDK (`pip install "databricks-agentbricks>=0.9.0"`, `from databricks_agentkit import AgentKitClient`). The public docs and the `agentbricks init` scaffold both use it. The code below uses it, verified against a workspace on 2026-11-13.

### Why Mason?

| Approach | Persistence | Infra Required | Cross-Session | Audit/Query |
|---|---|---|---|---|
| Client-side history (default) | Ephemeral | None | No | No |
| Mason managed sessions | Durable (Lakebase) | None (auto-provisioned) | Yes | Yes (SQL) |
| ~~Self-managed Lakebase table~~ (legacy) | Durable | Manual schema + connection | Yes | Yes (SQL) |

Mason is the only recommended path: zero schema, zero connection code. The self-managed Lakebase approach is legacy, so keep it only to maintain an existing agent.

### Install

Mason's current Python client is the **AgentKit SDK**: `databricks-agentbricks`, imported as `databricks_agentkit`. It's what the public docs and the `agentbricks init` scaffold use, and only it has `put()` (upsert, ≥0.6.0). Tested end to end against a workspace on 2026-11-13 with 0.9.0. The older `databricks-mason` 0.2.0 package also works with the same calls, but it has no `put()`, and its `list()` takes only `path_prefix`.

```bash
pip install "databricks-agentbricks>=0.9.0"
```

Or add to the notebook's `%pip install` line:
```python
%pip install -q "mlflow[databricks]>=3.14.0" databricks-langchain "databricks-agentbricks>=0.9.0"
```

**CLI projects:** the `agentbricks init` scaffold already depends on `databricks-agentbricks`, and wires `databricks_agentkit.langgraph.memory_tools(actor)` (remember/recall tools, gated on `AGENT_MEMORY_STORE`) into `agent/agent.py`. Use the wrappers below only when you need custom memory logic beyond those tools.

### MasonMemory Wrapper Class

Reusable wrapper around Mason managed sessions. Gracefully degrades if Mason is unavailable (e.g., local testing without Lakebase).

```python
from databricks.sdk import WorkspaceClient
from databricks_agentkit import AgentKitClient  # Mason client (pip: databricks-agentbricks)


class MasonMemory:
    """Thin wrapper around Mason managed sessions (Lakebase-backed).
    Provisions storage automatically. Gracefully degrades if Mason unavailable."""

    def __init__(self, store_name: str):
        try:
            self._mason = AgentKitClient(WorkspaceClient())
            self._store_name = store_name
            self._available = True
        except Exception:
            self._available = False

    def _store(self):
        if not self._available:
            return None
        try:
            return self._mason.session_stores.get(self._store_name)
        except Exception:
            return self._mason.session_stores.create(self._store_name)

    def session(self, actor_id: str, session_id: str):
        """Get or create a session for the given actor + session ID."""
        store = self._store()
        if not store:
            return None
        try:
            return store.get(session_id)
        except Exception:
            return store.add(actor_id=actor_id, session_id=session_id)

    @staticmethod
    def append(session, role: str, content: str):
        """Append a single turn (user or assistant) to the session."""
        if session:
            session.append_items([{"type": "message", "role": role, "content": content}])

    @staticmethod
    def history(session) -> list[dict]:
        """Read the full session history in chronological order."""
        if not session:
            return []
        return [
            {"role": item.data["role"], "content": item.data["content"]}
            for item in session.list_items(order_by="create_time asc")
            if item.data.get("type") == "message"
        ]
```

### Key Design Points

- **`session_stores.create(name)`** provisions Lakebase storage automatically — no project/branch/endpoint setup
- **`list_items(order_by="create_time asc")`** returns chronological order — default is newest-first
- **`session.append_items([...])`** is append-only and immutable after write
- **actor_id** must come from trusted app context (authenticated user), never model-supplied values
- **session_id** is caller-chosen — use `conversation_id` from serving context or generate with `uuid.uuid4()`
- **Graceful degradation** — wrap Mason init in try/except so the agent still works without memory

### Integration Pattern: In-Process Agent + Memory

For notebook-based demos and in-process testing, wrap the LangGraph agent with memory:

```python
import uuid
import mlflow
from langchain_core.messages import AIMessage

memory = MasonMemory("<project>-sessions")
graph = MyAgent()._graph()          # in-process test graph from the agent.py template above

def extract_response(result) -> str:
    """Final assistant text from a LangGraph result. LLMs may return content as a list of
    blocks; join their text instead of str()-ing the list, which would leak a Python repr."""
    for m in reversed(result["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            c = m.content
            txt = c if isinstance(c, str) else "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
            if txt.strip():
                return txt
    return ""

@mlflow.trace
def ask_with_memory(question: str, actor_id: str, session_id: str):
    """Invoke the LangGraph agent with full session history from Mason."""
    # Session ID in trace METADATA lets the multi-turn judges (SESSION_JUDGES) score these conversations
    mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    session = memory.session(actor_id, session_id)
    prior_turns = memory.history(session)  # load from Lakebase
    all_messages = prior_turns + [{"role": "user", "content": question}]
    response_text = extract_response(graph.invoke({"messages": all_messages}))

    # Persist both turns to Mason
    memory.append(session, "user", question)
    memory.append(session, "assistant", response_text)
    return response_text
```

### Integration Pattern: ResponsesAgent with Audit Persistence

For deployed agents, add memory persistence to the `predict()` method for audit trail and cross-session recall:

```python
class MyAgent(ResponsesAgent):
    def __init__(self):
        # ... existing init ...
        self.memory = MasonMemory("<project>-sessions")

    def _persist_turn(self, user_text: str, assistant_text: str,
                      actor_id: str = "agent-user", session_id: str | None = None):
        """Persist the conversation turn to Mason for audit."""
        try:
            sid = session_id or f"session-{uuid.uuid4().hex[:12]}"
            session = self.memory.session(actor_id, sid)
            self.memory.append(session, "user", user_text)
            self.memory.append(session, "assistant", assistant_text)
        except Exception:
            pass  # best-effort; never block the response

    def predict(self, req: ResponsesAgentRequest) -> ResponsesAgentResponse:
        final_text, items = self._run(req)
        # Extract last user message and persist
        user_text = ""
        for m in reversed([m.model_dump() for m in req.input]):
            if m.get("role") == "user":
                content = m.get("content", "")
                user_text = content if isinstance(content, str) else str(content)
                break
        if user_text and final_text:
            self._persist_turn(user_text, final_text)
        return ResponsesAgentResponse(output=items)
```

### System Prompt Update for Memory

Add conversation-awareness to the system prompt:

```python
SYSTEM_PROMPT = (
    "You are <role>. "
    # ... existing tool instructions ...
    "Use the conversation history to resolve references to prior questions or results. "
    "Cite knowledge-base doc titles you used. Be concise and accurate."
)
```

### Multi-Turn Evaluation (Graded Memory Tests)

Standard single-turn eval doesn't test memory. Add multi-turn test cases that only pass if the agent recalls prior context:

```python
MEMORY_EVAL = [
    {
        "name": "reference_prior_score",
        "turns": [
            {"role": "user", "content": "Score applicant: credit 590, DTI 42..."},
            {"role": "user", "content": "Based on that score, should we flag for manual review?"},
        ],
        "check": "contains_any",
        "key": ["review", "flag", "manual", "high", "risk"],
        "description": "Turn 2 references 'that score' from Turn 1",
    },
    {
        "name": "multi_hop_reference",
        "turns": [
            {"role": "user", "content": "What is the champion model version and AUC?"},
            {"role": "user", "content": "What's the current drift status?"},
            {"role": "user", "content": "Given the AUC and drift, should we retrain per the runbook?"},
        ],
        "check": "contains_any",
        "key": ["retrain", "psi", "auc", "runbook"],
        "description": "Turn 3 references both Turn 1 (AUC) and Turn 2 (drift)",
    },
]

# Run each test case in an isolated Mason session
for case in MEMORY_EVAL:
    sid = f"eval-mem-{uuid.uuid4().hex[:8]}"
    for turn in case["turns"]:
        response = ask_with_memory(turn["content"], actor_id="eval", session_id=sid)
    # Grade the final response against expected keywords
    passed = any(k.lower() in response.lower() for k in case["key"])
```

### Memory Stress Test (Session Isolation)

Verify parallel sessions don't leak context:

```python
from concurrent.futures import ThreadPoolExecutor

def run_session(session_num, actor_id="stress-test"):
    sid = f"stress-{uuid.uuid4().hex[:8]}"
    marker = f"SESSION_{session_num}"
    for turn in range(3):
        ask_with_memory(f"[{marker}] Turn {turn+1}: ...", actor_id=actor_id, session_id=sid)
    # Verify all stored turns belong to this session (no leakage)
    session = memory.session(actor_id, sid)
    history = memory.history(session)
    user_turns = [h for h in history if h["role"] == "user"]
    return all(marker in h["content"] for h in user_turns)

with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(run_session, range(4)))
assert all(results), "Session isolation failed!"
```

### Deployment Resources

**CLI path**: `agentbricks deploy` automatically grants the service principal access to all bound Mason stores. No manual resource declaration needed.

**Manual path**: When logging a model with Mason memory, declare the session store as a dependency:

```python
from mlflow.models.resources import DatabricksServingEndpoint

resources = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    # ... other resources ...
    # Note: Mason session stores are workspace-level, not UC objects.
    # No explicit resource declaration needed for Mason — the agent
    # accesses it via WorkspaceClient with the serving SP's credentials.
]
```

### Migrating Off Self-Managed Lakebase Memory (legacy)

Older builds stored history in a hand-made Lakebase table (for example `conversation_memory(user_id, session_id, messages JSONB, updated_at)`) or a LangGraph Postgres checkpointer. For new agents, use Mason sessions and memory stores instead. To migrate an existing agent:
1. Create or bind Mason stores (`agentbricks sessions bind <name>`, `agentbricks memory bind <name>`, or `session_stores.create` / `memory_stores.create`).
2. Backfill: for each old row, append its turns to a Mason session (`actor_id` = user, same `session_id`). Write durable facts to the memory store under `/preferences/`, `/context/` or `/decisions/`.
3. Switch reads and writes to Mason, then retire the Lakebase table once the multi-turn evals pass.

📖 [Self-managed agent memory (legacy)](https://docs.databricks.com/aws/en/agents/agent-memory/self-managed-memory) · [Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) · [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions)

### Key Gotchas

- **`databricks-agentbricks` must be in pip install** — the Mason client (`databricks_agentkit`) is not bundled with `databricks-agents`
- **`list_items()` defaults to newest-first** — always pass `order_by="create_time asc"` to get chronological order for context building
- **Session stores are workspace-scoped** — the `display_name` must be unique within the workspace (3-56 chars, lowercase, hyphens only)
- **Mason is Beta** — API and behavior may change, and an admin must turn on the **Agent Memory Sessions** preview. It's still the recommended path: self-managed Lakebase memory is legacy
- **Memory persistence should be best-effort** — wrap in try/except; never block the response path
- **actor_id is a security boundary** — always set from trusted app context (authenticated user identity), never from model or user input
- **Install `databricks-agentbricks>=0.9.0` in the notebook's single `%pip` cell** (SKILL.md → "Critical: Dependency Installation for Notebooks with Feature Views + Agent Packages"), then `dbutils.library.restartPython()`. Don't install it mid-notebook with `subprocess.check_call`: SKILL.md warns this can leave stale cached modules

---

## Long-Term Memory with Mason Memory Stores

**CLI path**: `agentbricks memory bind <store-name>` only records the store name in `agent.toml` (`[memory_store].name`); it creates nothing. `agentbricks deploy` creates the store if it's missing and grants access. The scaffold's `memory_tools(actor)` (remember/recall) keys memory by `actor`, which **defaults to the session ID** unless the request sends `input.actor`. Pass the authenticated user's identity so memory carries across sessions (see [agentbricks-cli.md](agentbricks-cli.md)). You still need to implement the recall/save logic in your agent code using the patterns below.

**Sessions** hold one conversation's history. **Long-term memory** (Mason `memory_stores`) holds **durable facts** that persist across ALL future conversations — user preferences, past decisions, project context. The agent recalls them via **semantic search** and applies them without the user restating anything.

| | Session Store | Memory Store |
|---|---|---|
| **Scope** | One conversation | All conversations |
| **Lifecycle** | Conversation ends → session complete | Persists until explicitly deleted |
| **Access pattern** | `append_items` / `list_items` (chronological) | `add` / `search` (semantic) |
| **Use case** | Follow-up questions, context carry-over | Preferences, decisions, project context |
| **API** | `mason.session_stores` | `mason.memory_stores` |

### MasonLongTermMemory Wrapper Class

```python
class MasonLongTermMemory:
    """Mason memory store for durable cross-session facts (preferences, decisions, context).
    Sessions hold ONE conversation; long-term memory holds facts that persist across ALL future conversations."""

    def __init__(self, store_name: str):
        try:
            from databricks.sdk import WorkspaceClient
            from databricks_agentkit import AgentKitClient  # Mason client
            self._mason = AgentKitClient(WorkspaceClient())
            self._store_name = store_name
            self._available = True
        except Exception:
            self._available = False

    def _store(self):
        if not self._available:
            return None
        try:
            return self._mason.memory_stores.get(self._store_name)
        except Exception:
            return self._mason.memory_stores.create(self._store_name)

    def save(self, actor_id: str, path: str, content: str, description: str = ""):
        """Save (upsert) a durable fact about a user (preference, decision, context).
        put() overwrites an existing (actor_id, session_id, path) entry; add() would raise ALREADY_EXISTS."""
        store = self._store()
        if store:
            store.put(actor_id=actor_id, path=path, content=content, description=description)

    def recall(self, actor_id: str, query: str, limit: int = 5) -> list[str]:
        """Recall facts relevant to a query via semantic search."""
        store = self._store()
        if not store:
            return []
        try:
            results = store.search(actor_id=actor_id, query=query, limit=limit)
            return [r.memory.content for r in results]  # NOTE: r.memory.content, NOT r.content
        except Exception:
            return []
```

### ⚠️ Critical API Gotcha: MemorySearchResult

`memory_store.search()` returns `MemorySearchResult` objects with this structure:
- `r.memory.content` — the stored fact text
- `r.memory.description` — the stored description
- `r.memory.path` — the stored path
- `r.memory.actor_id` — who this memory belongs to
- `r.score` — semantic similarity score

**Common mistake**: `r.content` does NOT exist. Always use `r.memory.content`.

### Memory Store API Reference

```python
from databricks.sdk import WorkspaceClient
from databricks_agentkit import AgentKitClient  # Mason client (pip: databricks-agentbricks>=0.9.0)

mason = AgentKitClient(WorkspaceClient())

# Create or get a memory store
try:
    mem_store = mason.memory_stores.get("<project>-memory")
except Exception:
    mem_store = mason.memory_stores.create("<project>-memory")

# Save durable facts (organized by path within an actor). put() upserts, so it's safe to rerun.
# add() raises ALREADY_EXISTS if the (actor_id, session_id, path) entry already exists.
mem_store.put(
    actor_id="user@example.com",
    path="/preferences/risk_threshold.md",
    content="User requires manual review for PD above 0.5.",
    description="Risk review threshold preference",
)

# Recall facts via semantic search
results = mem_store.search(
    actor_id="user@example.com",
    query="risk threshold for manual review",
    limit=5,
)
for r in results:
    print(f"[{r.score:.2f}] {r.memory.content}")
```

### Integration Pattern: System Prompt Enrichment

The cleanest pattern is to recall long-term memories and inject them into the system prompt before calling the graph:

```python
def ask_with_long_term_memory(question: str, actor_id: str):
    """Agent call enriched with recalled long-term memories."""
    recalled = mem_store.search(actor_id=actor_id, query=question, limit=5)
    memory_ctx = ""
    if recalled:
        facts = [f"- {r.memory.content}" for r in recalled]
        memory_ctx = "\n\nUSER CONTEXT (from long-term memory):\n" + "\n".join(facts)

    enriched_system = SYSTEM_PROMPT + memory_ctx
    messages = [{"role": "system", "content": enriched_system},
                {"role": "user", "content": question}]
    return extract_response(graph.invoke({"messages": messages}))
```

`mem_store` is the memory store from "Memory Store API Reference" (`mason.memory_stores.get(...)`). `SYSTEM_PROMPT`, `graph` and `extract_response` come from the template and the `ask_with_memory` block above.

### Using Both Memory Types Together

For the most complete agent memory:
- **Sessions** give continuity within a conversation ("that applicant" → refers to prior turn)
- **Long-term memory** gives continuity across conversations ("my risk threshold" → saved preference)

```python
def ask_with_full_memory(question: str, actor_id: str, session_id: str):
    """Agent call with both session history and long-term memory."""
    # 1. Recall long-term memories (cross-session facts)
    recalled = mem_store.search(actor_id=actor_id, query=question, limit=5)
    ltm_ctx = ""
    if recalled:
        facts = [f"- {r.memory.content}" for r in recalled]
        ltm_ctx = "\n\nUSER CONTEXT (from long-term memory):\n" + "\n".join(facts)

    # 2. Load session history (this conversation's turns)
    session = memory.session(actor_id, session_id)        # MasonMemory wrapper from above
    prior_turns = memory.history(session)

    # 3. Build messages: enriched system prompt + session history + new question
    all_messages = (
        [{"role": "system", "content": SYSTEM_PROMPT + ltm_ctx}]
        + prior_turns
        + [{"role": "user", "content": question}]
    )
    result = graph.invoke({"messages": all_messages})

    # 4. Extract response and persist session turn
    response_text = extract_response(result)
    memory.append(session, "user", question)
    memory.append(session, "assistant", response_text)
    return response_text
```

### Long-Term Memory Evaluation

Verify the agent applies recalled preferences in a brand-new session (no prior conversation history):

```python
ACTOR = "user@example.com"          # stable user identity (the memory security boundary)

# Save a preference (put = upsert, rerunnable)
mem_store.put(
    actor_id=ACTOR,
    path="/preferences/risk_threshold.md",
    content="User requires manual review for PD above 0.5.",
    description="Risk review threshold",
)

# NEW session — agent should apply the 0.5 threshold
response = ask_with_long_term_memory(
    "Score this applicant: credit 680, DTI 28, revolving utilization 0.55. "
    "Should I flag for manual review?",
    actor_id=ACTOR,
)
assert "0.5" in response.lower() or "manual review" in response.lower()
```

### Key Gotchas — Long-Term Memory

- **`r.memory.content` not `r.content`** — the most common mistake; `MemorySearchResult` wraps a `Memory` dataclass
- **`path` organizes within an actor** — use it like a file path: `/preferences/`, `/context/`, `/decisions/`
- **`description` improves retrieval** — it's indexed for semantic search alongside content
- **`limit` parameter on `search()`** — defaults vary; always pass explicitly
- **Memory stores are workspace-scoped** — same naming constraints as session stores (3-56 chars, lowercase, hyphens)
- **`add()` is create-only** — a second `add()` on the same (actor_id, session_id, path) raises ALREADY_EXISTS ("update the existing entry instead"). Use `put()` to upsert (AgentKit ≥0.6.0). On `databricks-mason` 0.2.0, which has no `put()`, catch the error and call `.update(content=..., description=...)` on the existing entry from `list(actor_id=..., path_prefix=path)`
- **Both stores in pip_requirements** — `databricks-agentbricks` (the `databricks_agentkit` Mason client) covers both session_stores and memory_stores