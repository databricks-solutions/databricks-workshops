# Deployment Reference

## Deployment Paths (Build + Register + Create Endpoint)

| Path | Command | Best For | Details |
|------|---------|----------|---------|
| **AgentBricks CLI (recommended)** | `agentbricks deploy my-agent` | New agents, fast iteration | Auto-provisions Mason stores and tracing (grant UC function access yourself; see [agentbricks-cli.md](agentbricks-cli.md)). 📖 [Agent Bricks CLI](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) |
| **agents.deploy()** | `agents.deploy(model_name=..., model_version=...)` | Notebook-based agents, Review App | Creates serving endpoint + Review App. Requires manual model logging first. 📖 [Author an agent for Model Serving](https://docs.databricks.com/aws/en/agents/custom-agents/model-serving/author-agent-model-serving) |
| **Databricks Apps (full control)** | `databricks bundle deploy` + `databricks bundle run` | Custom server, UI or auth, git-based CI/CD | See Path 3 |

**For new agents, start with `agentbricks deploy`.** Use `agents.deploy()` when you need a Review App for stakeholder feedback or when the agent was built in a notebook.

## Serving Options (How Users Access the Agent)

| Option | What It Is | When to Use |
|--------|-----------|-------------|
| **Agent Runtime (Databricks App)** | What `agentbricks deploy` creates: app `agent-bricks-<name>` running DurableAgentServer, chat UI included ([docs](https://docs.databricks.com/aws/en/agents/deploy/agent-runtime)) | Default for new agents |
| **Model Serving Endpoint** | What `agents.deploy()` creates (current, not legacy) ([docs](https://docs.databricks.com/aws/en/machine-learning/model-serving/)) | Notebook-built agents, Review App, REST API access |
| **Custom Databricks App frontend** | Your own UI/hosting layer (FastAPI, Gradio, etc.) that calls either of the above | When you need full control over the frontend, auth, or UX. A serving wrapper that calls the agent; if you package it as an app, deploy it with `databricks bundle deploy` + `databricks bundle run` (see Path 3) |

---

## Path 1: AgentBricks CLI Deploy (Recommended)

```bash
# From the project directory (after agentbricks init + customization)
agentbricks deploy my-agent
```

This single command:
- Reads `agent.toml` and provisions all bound resources (Mason session/memory stores)
- Grants the agent service principal access to UC functions, MCP servers, and model serving
- Deploys to the Databricks agent runtime
- Returns the deployment URL
- Deployed agent is named: `agent-bricks-<name>`

**Management:**
```bash
agentbricks deployments list
agentbricks deployments logs <app-name>      # View deployment logs
agentbricks deployments stop -y <app-name>   # Stop (without -y it prompts, and aborts when non-interactive)
```

For the full CLI workflow (init → dev → deploy), see [agentbricks-cli.md](agentbricks-cli.md).

---

## Path 2: agents.deploy() (Notebook Path)

### Notebook: Log Agent Model (09_log_agent pattern)

```
%pip install -q "mlflow[databricks]>=3.14.0" databricks-langchain "databricks-agentbricks>=0.9.0" \
  langgraph langgraph-prebuilt databricks-agents \
  databricks-ai-search unitycatalog-ai unitycatalog-langchain
dbutils.library.restartPython()
# NOTE: Do NOT pin langgraph==0.6.7 alongside databricks-feature-engineering — FE pulls langgraph 1.x
```
*(Notebook magic — runs in a Databricks notebook cell, not pure Python)*

### Imports & Resources

```python
import os, mlflow
from mlflow.models.resources import (
    DatabricksServingEndpoint, DatabricksFunction, DatabricksVectorSearchIndex)
from mlflow.tracking import MlflowClient
from agent import LLM_ENDPOINT, VS_INDEX, UC_FUNCTIONS, FQ

mlflow.set_registry_uri("databricks-uc")
get_or_create_uc_experiment(f"/Users/{username}/{project_name}", CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
AGENT_MODEL = f"{FQ}.<agent_model_name>"

# Declare all resources the agent needs — serving infra provisions auth
resources = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    DatabricksServingEndpoint(endpoint_name="<ml_model_endpoint>"),
    DatabricksVectorSearchIndex(index_name=VS_INDEX),
    *[DatabricksFunction(function_name=f) for f in UC_FUNCTIONS],
]
```

### Log Model with UC Lineage

```python
with mlflow.start_run():
    # Force UC lineage tracking with Spark table reads in the run context
    for tbl in ["<table1>", "<table2>", "<table3>"]:
        spark.table(f"{FQ}.{tbl}").limit(1).collect()

    info = mlflow.pyfunc.log_model(
        name="agent",
        python_model=os.path.join(os.getcwd(), "agent.py"),
        resources=resources,
        pip_requirements=[
            "mlflow[databricks]>=3.14.0", "databricks-langchain",
            "langgraph", "langgraph-prebuilt",
            "databricks-agents", "databricks-ai-search",
            "unitycatalog-ai", "unitycatalog-langchain", "pydantic>=2",
            "databricks-connect>=15.1.0", "pyarrow<18",   # required with UC function tools (model load fails without)
            "databricks-agentbricks>=0.9.0",   # only if the agent uses Mason memory
        ],
        registered_model_name=AGENT_MODEL,
    )

    # Record data dependencies for UC lineage graph
    for tbl, ctx in [
        (f"{FQ}.<docs_table>",      "RAG knowledge base"),
        (f"{FQ}.<registry_table>",  "model info tool"),
        (f"{FQ}.<feature_table>",   "scoring reference"),
    ]:
        ds = mlflow.data.from_spark(spark.table(tbl), table_name=tbl,
                                    name=tbl.split(".")[-1])
        mlflow.log_input(ds, context=ctx)
```

### Set Version Aliases

```python
c = MlflowClient(registry_uri="databricks-uc")
v = max(c.search_model_versions(f"name='{AGENT_MODEL}'"),
        key=lambda x: int(x.version)).version

# Aliases: @prod for production, @champion/@challenger for A/B
c.set_registered_model_alias(AGENT_MODEL, "prod", v)
# Optional: c.set_registered_model_alias(AGENT_MODEL, "champion", v)
```

### Notebook: Deploy Agent (10_deploy_agent pattern)

**CRITICAL**: Upgrade `databricks-agents` before deploying:
```
%pip install -qU databricks-agents
dbutils.library.restartPython()
```
*(Notebook magic — runs in a Databricks notebook cell)*

### Deploy with agents.deploy()

```python
from databricks import agents

get_or_create_uc_experiment(f"/Users/{username}/{project_name}", CATALOG, SCHEMA)   # UC-backed; without an active experiment deploy warns and traces don't flow

deployment = agents.deploy(
    model_name=AGENT_MODEL,
    model_version=str(version),
    endpoint_name="<endpoint_name>",
    # No DATABRICKS_TOKEN needed: the resources= declared at log_model authenticate UC functions,
    # AI Search and the LLM, and traces still reach the UC trace tables (verified on a live endpoint).
)
```

`agents.deploy()` provides:
- Model serving endpoint with auto-scaling
- AI Gateway with inference table logging
- Review App for stakeholder feedback
- Automatic env vars: `ENABLE_MLFLOW_TRACING`, `MLFLOW_EXPERIMENT_ID`, `ENABLE_LANGCHAIN_STREAMING`, `RETURN_REQUEST_ID_IN_RESPONSE`

### Secret Setup (only for services outside declared resources)

Not needed for UC functions, AI Search, FMAPI endpoints or UC trace storage when they're declared as `resources=`. Use a secret-backed env var only for something the agent calls that can't be declared as a resource:

```bash
# Create scope (one-time)
databricks secrets create-scope <scope-name>

# Store a PAT (90-day expiry recommended)
databricks secrets put-secret <scope-name> databricks-token --string-value <PAT>
```

## Traditional ML Model Deployment

### Log and Register

```python
with mlflow.start_run():
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=f"{FQ}.<model_name>",
        input_example=X_test[:5],
        signature=mlflow.models.infer_signature(X_test, y_pred),
    )
    mlflow.log_metrics({"auc": auc, "precision": precision, "recall": recall})
```

### Create Serving Endpoint

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

w = WorkspaceClient()
# The SDK needs typed config objects; a plain dict fails with "'dict' object has no attribute 'as_dict'".
w.serving_endpoints.create(
    name="<endpoint_name>",
    config=EndpointCoreConfigInput(
        name="<endpoint_name>",
        served_entities=[ServedEntityInput(
            name="<served_entity_name>",                 # required; used in traffic routes
            entity_name=f"{FQ}.<model_name>",
            entity_version=str(version),
            workload_size="Small",
            scale_to_zero_enabled=True,
        )],
    ),
)
```

### Champion / Challenger Aliases

```python
c = MlflowClient(registry_uri="databricks-uc")

# Set champion
c.set_registered_model_alias(f"{FQ}.<model>", "champion", champion_version)

# Set challenger for A/B testing
c.set_registered_model_alias(f"{FQ}.<model>", "challenger", challenger_version)

# Endpoint can use alias: entity_name="<model>@champion"
```

---

## A/B Testing with Traffic Routing

For the complete A/B testing workflow — REST API, SDK, agents.deploy patterns, session affinity, metric comparison queries, promotion/rollback procedures, and gradual ramp-up timelines — see [ab-testing-traffic.md](ab-testing-traffic.md).

Quick reference:
- Default split: 90/10 champion/challenger
- `served_model_name` in `traffic_config.routes` must match `name` in `served_entities`
- Traffic percentages must sum to exactly 100
- For `agents.deploy()` endpoints, entity names follow `{catalog}-{schema}-{model}_{version}` but can be **truncated** (e.g. `..._ab_agen_3`), so read them from `w.serving_endpoints.get(name).config.served_entities`
- A second `agents.deploy()` to the same endpoint routes **100% to the new version**; set the split right after (ab-testing-traffic.md → Option C)
- A traffic-only `PUT .../config` is rejected (400). Resend the served entities with the routes (`set_traffic` in ab-testing-traffic.md)
- Before a second `agents.deploy()` to the same endpoint, wait until `w.serving_endpoints.get(name).state.config_update` is `NOT_UPDATING`. While an update is in progress (or a failed one is still settling) it raises `ValueError: ... currently updating`. If the first version failed to load, fix and redeploy it before adding a challenger
- Run A/B for at least 7 days before promotion decisions

---

## Path 3: Agent Serving on Databricks Apps (Full-Control Path)

**Source**: [Author an agent and deploy it on Databricks Apps](https://docs.databricks.com/aws/en/agents/custom-agents/author-agent) (updated Sep 15, 2026)

Databricks Apps is the **full-control** deployment path for agents. Use it when you want control over the agent code, server configuration, deployment workflow, git-based versioning, and local IDE development.

### When to Use Apps vs agents.deploy() vs CLI

| Use CLI (`agentbricks deploy`) when | Use `agents.deploy()` when | Use Databricks Apps when |
|---|---|---|
| Starting a new agent project | Agent built in a notebook | Full control over server + UI |
| Fast iteration (dev → deploy) | Need Review App for stakeholder feedback | Custom chat UI bundled with agent |
| Declarative resource management | Standard model serving endpoint | Git-based versioning + local dev |
| Auto-provisioned memory/sessions | Auto-scaling + inference table logging | Custom auth patterns (user authorization) |
| Don't need Review App (yet) | Simple env var configuration | Complex deployment configuration |

### Apps Architecture

The Apps template includes:
1. **Built-in chat UI** — bundled frontend served alongside the agent
2. **MLflow AgentServer** — async FastAPI server handling agent requests, tracing, and `/responses` endpoint
3. **ResponsesAgent interface** — compatible with AI Playground, Agent Evaluation, and Agent Monitoring
4. **MCP servers for tools** — connects to Databricks MCP servers for external service access

### Declarative Automation Bundles Config (databricks.yml)

```yaml
resources:
  apps:
    my_agent_app:
      name: 'agent-my-project'  # Must start with 'agent-' to appear in Agents list
      source_code_path: ./
      config:
        command: ['uv', 'run', 'start-app']
        env:
          - name: MLFLOW_TRACKING_URI
            value: 'databricks'
          - name: MLFLOW_REGISTRY_URI
            value: 'databricks-uc'
          - name: MLFLOW_EXPERIMENT_ID
            value_from: 'experiment'
```

### Authentication Modes

**App authorization** — uses a Databricks-created service principal; all users share the same permissions. Declare resources under `resources.apps.<app>.resources` and deploying the bundle grants permissions.

**User authorization** — acts on behalf of the signed-in user. Use `get_user_workspace_client()` inside request handlers (not at app startup). Configure allowed APIs:
```yaml
user_api_scopes:
  - sql
  - genie
  - model-serving
```

### Deployment Flow

```bash
# 1. Validate and deploy the bundle
databricks bundle deploy

# 2. Start or restart the app (required after deploy)
databricks bundle run my_agent_app
```

**Key details:**
- `bundle deploy` only uploads files and configures resources
- `bundle run` is **required** to actually start the app
- If the app was created in the Workspace UI first, bind before deploying:
  ```bash
  databricks bundle deployment bind my_agent_app <app-name> --auto-approve
  ```
- App name must start with `agent-` to appear in the workspace Agents list
- Only **medium and large** compute sizes are supported
- **PATs are not supported** for Databricks Apps — use OAuth tokens

### Local Development

```bash
# Install dependencies
pip install uv
# Node 20 LTS required: install nvm with its install script (it isn't an npm package), then:
nvm install 20

# Start locally
uv run quickstart
uv run start-app    # Starts at http://localhost:8000
```

### Apps-Specific Streaming

For Apps-deployed agents, use `ResponsesAgent` streaming:
- `output_text.delta` events for streaming text
- `response.output_item.done` for completed items
- `databricks_output.error` for propagated errors
- `custom_inputs` / `custom_outputs` for extended I/O

### Relationship to AgentBricks CLI

`agentbricks deploy` runs the agent as a Databricks App (`agent-bricks-<name>`) on Agent Runtime, managed for you with less configuration. For most use cases, the CLI is simpler and faster. Use Apps when you need the full-control features above (custom auth, custom UI, DABs-based CI/CD).
