# A/B Testing & Traffic Routing Reference

📖 [Serve multiple models to an endpoint](https://docs.databricks.com/aws/en/machine-learning/model-serving/serve-multiple-models-to-serving-endpoint) · [Create and manage serving endpoints](https://docs.databricks.com/aws/en/machine-learning/model-serving/create-manage-serving-endpoints) · [Model aliases](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/)

## Overview

A/B testing on Databricks uses **served entities** with **traffic_config** to split traffic between model versions on a single endpoint. This works for both traditional ML models and AI agents.

Default: 90/10 champion/challenger. Ask the user only if they mention a preference or the default does not fit.

---

## Step 1: Set Up Model Aliases

Before traffic routing, set aliases on the UC registered model:

```python
from mlflow.tracking import MlflowClient
c = MlflowClient(registry_uri="databricks-uc")

MODEL = "<catalog>.<schema>.<model_name>"

# Set champion (current production)
c.set_registered_model_alias(MODEL, "champion", champion_version)

# Set challenger (new candidate)
c.set_registered_model_alias(MODEL, "challenger", challenger_version)

print(f"champion: v{champion_version}, challenger: v{challenger_version}")
```

## Step 2: Configure Traffic Split on Serving Endpoint

### Option A: REST API (Most Reliable)

The `PUT /api/2.0/serving-endpoints/{name}/config` endpoint is the authoritative way to set traffic routing:

```python
import requests, json

ENDPOINT_NAME = "<endpoint_name>"
MODEL = "<catalog>.<schema>.<model_name>"
host = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# Define served entities with named versions
config = {
    "served_entities": [
        {
            "name": "champion",
            "entity_name": MODEL,
            "entity_version": str(champion_version),
            "workload_size": "Small",
            "scale_to_zero_enabled": True,
        },
        {
            "name": "challenger",
            "entity_name": MODEL,
            "entity_version": str(challenger_version),
            "workload_size": "Small",
            "scale_to_zero_enabled": True,
        },
    ],
    "traffic_config": {
        "routes": [
            {"served_model_name": "champion", "traffic_percentage": 90},
            {"served_model_name": "challenger", "traffic_percentage": 10},
        ]
    },
}

resp = requests.put(
    f"{host}/api/2.0/serving-endpoints/{ENDPOINT_NAME}/config",
    headers={"Authorization": f"Bearer {token}"},
    json=config,
)
assert resp.status_code == 200, f"Failed: {resp.text}"
print(f"Traffic split configured: champion={90}%, challenger={10}%")
```

### Option B: Databricks SDK

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    ServedEntityInput, TrafficConfig, Route,
)

w = WorkspaceClient()

w.serving_endpoints.update_config(
    name=ENDPOINT_NAME,
    served_entities=[
        ServedEntityInput(
            name="champion",
            entity_name=MODEL,
            entity_version=str(champion_version),
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
        ServedEntityInput(
            name="challenger",
            entity_name=MODEL,
            entity_version=str(challenger_version),
            workload_size="Small",
            scale_to_zero_enabled=True,
        ),
    ],
    traffic_config=TrafficConfig(
        routes=[
            Route(served_model_name="champion", traffic_percentage=90),
            Route(served_model_name="challenger", traffic_percentage=10),
        ]
    ),
)
```

### Option C: For Agent Endpoints (agents.deploy)

Tested end to end against a live endpoint (deploy champion, deploy challenger, 90/10, promote, rollback). What `agents.deploy()` actually does:
- **A second `agents.deploy()` to the same endpoint gives the NEW version 100% of traffic** and drops the existing one to 0%. It does *not* add the challenger at 0%. Set the split yourself right after the challenger deploys.
- **Served-entity names can be truncated** (e.g. `..._ab_agen_3` for model `..._ab_agent`), so don't build them from `{catalog}-{schema}-{model}_{version}`. Read them from the endpoint.
- **`PUT .../config` with only `traffic_config` is rejected**: `400 Config needs to be set and config.served_models must contain at least one element`. Resend the existing served entities unchanged together with the new routes. That's a routing-only update (about 1.5–5 min, no downtime).
- No `DATABRICKS_TOKEN` secret is needed: with `resources=` declared at `log_model`, UC functions and AI Search indexes authenticate automatically.

```python
import time, requests
from databricks import agents
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

def wait_until_idle(endpoint):
    while w.serving_endpoints.get(endpoint).state.config_update.value != "NOT_UPDATING":
        time.sleep(15)

def set_traffic(endpoint, pct_by_version: dict):
    """Route traffic by model version, e.g. {3: 90, 4: 10}. Resends served entities unchanged."""
    host, hdr = w.config.host, w.config.authenticate()
    cfg = requests.get(f"{host}/api/2.0/serving-endpoints/{endpoint}", headers=hdr).json()["config"]
    keep = ("name", "entity_name", "entity_version", "workload_size", "scale_to_zero_enabled",
            "environment_vars", "workload_type")
    served = [{k: e[k] for k in keep if k in e} for e in cfg["served_entities"]]
    by_version = {int(e["entity_version"]): e["name"] for e in cfg["served_entities"]}   # real (maybe truncated) names
    routes = [{"served_model_name": by_version[v], "traffic_percentage": pct} for v, pct in pct_by_version.items()]
    assert sum(r["traffic_percentage"] for r in routes) == 100, "percentages must sum to 100"
    resp = requests.put(f"{host}/api/2.0/serving-endpoints/{endpoint}/config", headers=hdr,
                        json={"served_entities": served, "traffic_config": {"routes": routes}})
    resp.raise_for_status()
    wait_until_idle(endpoint)

# 1. Deploy champion (gets 100%)
agents.deploy(model_name=AGENT_MODEL, model_version=str(champion_v), endpoint_name=ENDPOINT_NAME)
wait_until_idle(ENDPOINT_NAME)

# 2. Deploy challenger. agents.deploy routes 100% to it, so set the split immediately after
agents.deploy(model_name=AGENT_MODEL, model_version=str(challenger_v), endpoint_name=ENDPOINT_NAME)
wait_until_idle(ENDPOINT_NAME)
set_traffic(ENDPOINT_NAME, {champion_v: 90, challenger_v: 10})
```

**IMPORTANT**: Traffic percentages must sum to exactly 100. The API rejects configs that don't.

---

## Step 3: Session Affinity

When traffic splitting is enabled, Databricks automatically enables **session affinity** — requests from the same session route to the same entity. This prevents users from getting inconsistent responses mid-conversation.

Session affinity uses headers standard to LLM clients (e.g., session ID, conversation ID). For agents, this means a user's entire multi-turn conversation hits the same model version.

---

## Step 4: Compare Performance

### Query Inference Table by Served Entity

```sql
-- Compare champion vs challenger from the inference (payload) table. For agents.deploy() endpoints this
-- is <catalog>.<schema>.<model>_payload. Columns (verified): served_entity_id, execution_duration_ms,
-- status_code, request_time, request, response.
SELECT
    served_entity_id,
    count(*) AS requests,
    round(avg(execution_duration_ms), 0) AS avg_latency_ms,
    round(percentile(execution_duration_ms, 0.95), 0) AS p95_latency_ms,
    sum(CASE WHEN status_code != 200 THEN 1 ELSE 0 END) AS errors,
    round(sum(CASE WHEN status_code != 200 THEN 1 ELSE 0 END) * 100.0 / count(*), 2) AS error_rate_pct
FROM <catalog>.<schema>.<inference_table>
WHERE request_time >= current_timestamp() - INTERVAL 7 DAYS
GROUP BY served_entity_id
ORDER BY served_entity_id;
```

### Compare Scorer Results by Entity Version

If scheduled scorers are active, compare quality scores:

```sql
-- Compare LLM judge scores between champion and challenger
-- Columns verified on the UC trace tables (MLflow 3.18):
--   <exp_id>_trace_metadata:   trace_id, client_request_id, tags (map<string,string>), trace_metadata (VARIANT), assessments
--   <exp_id>_otel_annotations: target_id / target_type (the trace a verdict belongs to), name, value (VARIANT), ...
-- Which tag/metadata key holds the served entity depends on the serving path: after the first queries, run
--   SELECT tags, trace_metadata FROM <catalog>.<schema>.`<exp_id>_trace_metadata` LIMIT 5
-- and set <served_entity_key> below to the key you see.
WITH scored_traces AS (
    SELECT
        m.trace_id,
        m.tags['<served_entity_key>'] AS entity,
        a.name AS scorer,
        a.value::string AS verdict                 -- VARIANT: cast before comparing/grouping
    FROM <catalog>.<schema>.`<exp_id>_trace_metadata` m
    JOIN <catalog>.<schema>.`<exp_id>_otel_annotations` a
        ON a.target_id = m.trace_id                 -- annotations reference the trace via target_id
    WHERE m.tags['<served_entity_key>'] IS NOT NULL
)
SELECT
    entity,
    scorer,
    count(*) AS scored_traces,
    round(sum(CASE WHEN verdict = 'yes' THEN 1 ELSE 0 END) * 100.0 / count(*), 1) AS pass_rate_pct
FROM scored_traces
GROUP BY entity, scorer
ORDER BY entity, scorer;
```

---

## Step 5: Promote or Rollback

### Promote Challenger to Champion

```python
# 1. Shift all traffic to challenger (set_traffic from Option C: resends served entities + routes)
set_traffic(ENDPOINT_NAME, {champion_v: 0, challenger_v: 100})

# 2. Update aliases in model registry
c.set_registered_model_alias(MODEL, "champion", challenger_version)
c.delete_registered_model_alias(MODEL, "challenger")

print(f"Promoted v{challenger_version} to champion, 100% traffic")
```

### Rollback (Emergency)

```python
# Shift 100% back to champion (a routing-only update; took about 5 min in testing)
set_traffic(ENDPOINT_NAME, {champion_v: 100, challenger_v: 0})
print("ROLLBACK: 100% traffic back to champion")
```

---

## Typical A/B Workflow Timeline

| Day | Action | Traffic |
|-----|--------|---------|
| 0 | Deploy challenger alongside champion | 100/0 |
| 1 | Start A/B test | 90/10 |
| 3 | Review metrics, if healthy increase | 70/30 |
| 7 | Full comparison if metrics look good | 50/50 |
| 10 | Promote challenger or rollback | 0/100 or 100/0 |

Default: 7-10 day ramp. If the user specifies metric thresholds or timeline constraints, use those instead.