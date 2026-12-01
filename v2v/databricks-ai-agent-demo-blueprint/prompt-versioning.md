# Prompt Versioning (MLflow Prompt Registry on Unity Catalog)

Version the agent's system prompt in the UC Prompt Registry so customers see version history, diffs,
aliases (production/staging), and which prompt version produced each trace — all in the MLflow
experiment UI. Verified 2026-11-09 on MLflow 3.18.0 (serverless).

**docSearch first:** `"mlflow prompt registry register_prompt load_prompt alias Unity Catalog"`

## ⚠️ Requirements for it to SHOW in the MLflow experiment UI

| UI element | What makes it appear |
|---|---|
| Experiment **Prompts** tab | An active experiment (`mlflow.set_experiment`) when calling `register_prompt()` **or** `load_prompt()`. MLflow adds the experiment ID to the prompt tag `_mlflow_experiment_ids`. This happens in the background, so allow a few seconds. |
| Experiment linked to the UC `catalog.schema` (fallback) | Experiment tag `mlflow.promptRegistryLocation = "<catalog>.<schema>"`. Recent MLflow sets this when `register_prompt` runs with an active experiment. Set it yourself only if the Prompts tab stays empty, since older MLflow versions don't set it. |
| Trace → prompt version lineage (`mlflow.linkedPrompts`) | `load_prompt()` called **inside** a traced function. Loading at import time does NOT link. |
| Filter traces by alias (optional) | `mlflow.update_current_trace(tags={"prompt_alias": alias, "prompt_version": str(p.version)})` |

Also: `%pip install -U "mlflow[databricks]>=3.14.0"` + `dbutils.library.restartPython()`; UC privileges
CREATE FUNCTION, EXECUTE, MANAGE on the schema; fully qualified names `catalog.schema.name`;
`{{var}}` double braces; `pip install openai` on serverless before `mlflow.openai.autolog()`;
`databricks-openai>=0.18.0` for `DatabricksOpenAI` (without a floor pip can resolve 0.2.0, which lacks it).
`CATALOG`, `EXP_ID` come from SKILL.md Step 1; set `PROMPT_SCHEMA` to the schema that holds prompts (often `SCHEMA`).

## Pattern 1 — Register versions + aliases

📖 [Prompt Registry](https://docs.databricks.com/aws/en/mlflow3/genai/prompt-version-mgmt/prompt-registry/)
```python
mlflow.set_experiment(experiment_id=EXP_ID)   # REQUIRED for Prompts tab
mlflow.set_experiment_tags({"mlflow.promptRegistryLocation": f"{CATALOG}.{PROMPT_SCHEMA}"})   # fallback; see table above
PROMPT_NAME = f"{CATALOG}.{PROMPT_SCHEMA}.<agent>_system_prompt"

v1 = mlflow.genai.register_prompt(name=PROMPT_NAME, template=SYSTEM_PROMPT,
        commit_message="v1: baseline copied from agent.py", tags={"source": "agent.py"})
v2 = mlflow.genai.register_prompt(name=PROMPT_NAME,
        template="You are the {{team_name}} team's assistant. ... Respond in a {{tone}} tone.",
        commit_message="v2: parameterize team name and tone")
v3 = mlflow.genai.register_prompt(name=PROMPT_NAME,
        template=v2.template + " <domain guardrail using {{pd_threshold}}>",
        commit_message="v3: add guardrail", tags={"review": "model-risk-pending"})
mlflow.genai.set_prompt_alias(name=PROMPT_NAME, alias="production", version=v2.version)
mlflow.genai.set_prompt_alias(name=PROMPT_NAME, alias="staging", version=v3.version)
```
Each `register_prompt` creates a new immutable version, so re-running adds versions.

## Pattern 2 — Load by alias in agent.py
```python
PROMPT_URI = f"prompts:/{PROMPT_NAME}@production"   # promote/rollback = move alias, no code change
PROMPT_VARS = {"team_name": "Underwriting", "tone": "concise", "pd_threshold": "0.05"}   # one value per {{var}} in the template

def _system_prompt():
    p = mlflow.genai.load_prompt(PROMPT_URI)         # inside traced predict path → lineage
    return p.format(**PROMPT_VARS) if p.variables else p.template
```
The serving identity needs EXECUTE on the prompt. For declaring it as a `log_model` resource and the `load_prompt` cache TTL, see the [Prompt Registry docs](https://docs.databricks.com/aws/en/mlflow3/genai/prompt-version-mgmt/prompt-registry/).

## Pattern 3 — Side-by-side demo (lineage in UI)
```python
from databricks_openai import DatabricksOpenAI

client = DatabricksOpenAI()                      # workspace auth; replaces deprecated get_open_ai_client()
LLM_ENDPOINT = "<your-serving-endpoint>"       # e.g. a Foundation Model API endpoint name
mlflow.openai.autolog()

@mlflow.trace(name="prompt_versioning_demo")
def ask(question, alias):
    p = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@{alias}")
    system_prompt = p.format(**PROMPT_VARS) if p.variables else p.template
    mlflow.update_current_trace(tags={"prompt_alias": alias, "prompt_version": str(p.version)})
    r = client.chat.completions.create(model=LLM_ENDPOINT,
          messages=[{"role":"system","content":system_prompt},{"role":"user","content":question}])
    return r.choices[0].message.content
```
Pick a question that exercises the v2→v3 behavior change so the difference is visible.

## Pattern 4 — Evaluate before promoting
Run `mlflow.genai.evaluate()` per alias with the same dataset + scorers, then promote the winner. Roll back by pointing the alias back. `evaluate()` calls `predict_fn(**record_inputs)`, so `predict_fn`'s parameters must match the dataset's input keys.

```python
from mlflow.genai.datasets import get_dataset
DATASET = f"{CATALOG}.{SCHEMA}.<agent>_eval_v1"   # records shaped {"inputs": {"question": ...}}, matching ask() above
# JUDGES: your scorer list (see evaluation-monitoring.md).
results = {}
for alias in ["production", "staging"]:
    results[alias] = mlflow.genai.evaluate(
        data=get_dataset(name=DATASET), scorers=JUDGES,
        predict_fn=lambda question, alias=alias: ask(question, alias))
    print(alias, results[alias].metrics)
prod_m, stg_m = results["production"].metrics, results["staging"].metrics
held = all(stg_m.get(k, 0) >= v for k, v in prod_m.items() if k.endswith("/mean"))
if held:                                            # promote only if staging held or improved on every judge
    mlflow.genai.set_prompt_alias(name=PROMPT_NAME, alias="production", version=v3.version)
else:
    print("Staging regressed; production alias unchanged:", {k: (v, stg_m.get(k)) for k, v in prod_m.items()})
```
To gate on the production UC dataset from [online-evaluation.md](online-evaluation.md) section 3 instead, note that records merged from traces have `inputs = {"request": "<JSON string>"}`, not `question`. Write `predict_fn(request)` and `json.loads` it (e.g. `predict_fn=lambda request, alias=alias: ask(json.loads(request)["question"], alias)`), and have `agent.py` read the prompt alias from config (for example an environment variable) so the same code can run as `production` and `staging`.

## Verify before declaring done
```python
# Prompt exists in UC. On Databricks, search_prompts accepts ONLY catalog + schema: adding
# `AND experiment_id = ...` fails with "Filters are currently unsupported on Databricks Managed MLflow".
ps = mlflow.genai.search_prompts(filter_string=f"catalog = '{CATALOG}' AND schema = '{PROMPT_SCHEMA}'")
assert any(p.name == PROMPT_NAME for p in ps), "Prompt not registered"

# Prompts tab: linked to this experiment? `_mlflow_experiment_ids` is an INTERNAL tag (comma-wrapped IDs,
# undocumented) and may change on upgrade, but it's the only programmatic check that works on Databricks.
from mlflow import MlflowClient
tag = MlflowClient().get_prompt(PROMPT_NAME).tags.get("_mlflow_experiment_ids") or ""
assert f",{EXP_ID}," in tag, "Not on the Prompts tab yet: set_experiment + load_prompt, wait a few seconds"

# Lineage: which prompt version produced the demo trace
print(mlflow.get_trace(DEMO_TRACE_ID).info.tags.get("mlflow.linkedPrompts"))   # [{"name": ..., "version": "N"}]
```
UI: `/ml/experiments/<EXP_ID>/prompts/<catalog.schema.name>?promptVersion=N` (logged by register_prompt).

## Gotchas
- No active experiment → prompt exists in UC but not on the Prompts tab. Fix: set_experiment + load_prompt once.
- `prompt.variables` is a set and is empty when the template has no variables. In that case use `p.template` instead of `format()`.
- `get_open_ai_client()` is deprecated → `databricks_openai.DatabricksOpenAI`.
- Versions can't be changed after they're created, but aliases can be moved. Never edit a version; register a new one.
