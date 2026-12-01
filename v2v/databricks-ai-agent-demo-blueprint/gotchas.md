# Key Gotchas & Lessons Learned

> Part of the [databricks-ai-agent-demo-blueprint](SKILL.md) skill.


These are hard-won lessons from real builds. Every one of these caused hours of debugging.

### Experiment Lifecycle
- **Check `lifecycle_stage == "active"`** when reusing experiments — `get_experiment_by_name()` returns deleted experiments too. Using a deleted experiment's ID causes `RESOURCE_DOES_NOT_EXIST` errors
- Always use the `lifecycle_stage` guard: `if exp and exp.lifecycle_stage == "active"` before reusing `exp.experiment_id`

### predict_fn for Evaluation
- **Decorate with `@mlflow.trace`** — `mlflow.genai.evaluate()` needs traces from the predict_fn. Without explicit tracing, scorers fail with `'NoneType' object has no attribute 'info'`
- LangChain autologging may have version compatibility warnings but still works for trace capture
- The `MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION=True` env var skips input validation, NOT trace creation

### MLflow & Package Versions
- **Always use** `mlflow[databricks]>=3.14.0`: ResponsesAgent needs MLflow 3.x, `ToolCallCorrectness` and the `UnityCatalog` trace location need ≥3.9, multi-turn judges ≥3.10, and the UC Prompt Registry ≥3.14. pip installs the latest; this skill was verified on 3.18.0.
- **Don't pin LangGraph to 0.6.x**: `databricks-feature-engineering` pulls langgraph 1.x, so old pins conflict. Leave `langgraph` and `langgraph-prebuilt` unpinned, and import `from langgraph.prebuilt import ToolNode`
- **Upgrade databricks-agents before deploy**: runtime-bundled `databricks-agents` doesn't support ResponsesAgent. Run `%pip install -qU databricks-agents` + `dbutils.library.restartPython()` before calling `agents.deploy()`
- **pydantic>=2 is required** for ResponsesAgent
- **Scorer name note**: the DBR runtime default MLflow (3.8.x) lacks `ToolCallCorrectness` (it has `ToolCallEfficiency`). The skill installs `mlflow>=3.14.0`, so use `ToolCallCorrectness`; if the user skips the pip install, fall back to `ToolCallEfficiency`.

### Trace Configuration for Serving Containers
- The serving container does NOT automatically route traces to UC even with `ENABLE_MLFLOW_TRACING=true` and `MLFLOW_EXPERIMENT_ID` env vars
- **The experiment must already be bound to a UC trace location** (done in Step 1 of setup). The serving container reads the experiment's trace location tag.
- **Fix**: Add this at module level in agent.py:
```python
import os
if os.environ.get("ENABLE_MLFLOW_TRACING") == "true":
    try:
        mlflow.set_experiment(experiment_id=os.environ.get("MLFLOW_EXPERIMENT_ID"))
    except Exception:
        pass
```
- **No `DATABRICKS_TOKEN` is needed for traces to reach UC tables.** Verified on a live `agents.deploy()` endpoint with no token env var: traces landed in `<exp_id>_trace_metadata`. What matters is selecting the experiment (`get_or_create_uc_experiment(...)`) before `agents.deploy()` (the endpoint then gets `MLFLOW_EXPERIMENT_ID`) and the experiment having a UC trace location

### agents.deploy() Behavior
- `agents.deploy()` creates a new served entity alongside existing ones, named like `{catalog}-{schema}-{model}_{version}` but possibly **truncated**, and routes **100% of traffic to it**
- It automatically adds env vars: `ENABLE_LANGCHAIN_STREAMING=true`, `ENABLE_MLFLOW_TRACING=true`, `MLFLOW_EXPERIMENT_ID=<id>`, `RETURN_REQUEST_ID_IN_RESPONSE=true`
- The `environment_vars` parameter adds ADDITIONAL vars on top of those
- If it fails with "model's schema is not compatible with Agent Framework" → upgrade `databricks-agents` package

### Tool Call Arguments Must Be Serialized
- When emitting `function_call` items, arguments MUST be `json.dumps(tc.get("args", {}))` — a string, not a dict
- If you pass a dict, the serving infrastructure silently drops the tool call

### ToolMessage Must Use function_call_output
- Use `self.create_function_call_output_item(call_id=..., output=...)` — NOT a raw ToolMessage
- The Responses API expects `function_call_output` type, not `tool` type

### Source Annotations for RAG
- Parse the AI Search retriever (`VectorSearchRetrieverTool`) ToolMessage content for `'title': 'X'` patterns using regex
- Build `url_citation` annotations with `url=f"uc://ai_search/{VS_INDEX}?doc={doc_name}"`
- Attach to the text output item's `annotations` field
- Serving infrastructure hoists annotations from content level to `message.annotations` top level

### UC Trace Table Sync Latency
- Traces written during `mlflow.genai.evaluate()` may not appear in UC OTEL tables for several minutes
- This caused `result.result_df` to be None in older MLflow versions
- **With MLflow >= 3.9.0**: The `result.result_df` monkey-patch is no longer needed. The evaluation harness handles trace sync internally. If you see the old monkey-patch pattern (`construct_eval_result_df`), remove it

### Scheduled Scorer Registration
- **Select the experiment (`get_or_create_uc_experiment(...)`) before `.register()`** — scorers bind to the active experiment. If not set, scorers register against the notebook's default experiment and won't appear in the expected MLflow Evaluation UI page
- Use `.register(name=...)` then `.start(sampling_config=ScorerSamplingConfig(sample_rate=...))` — there is NO `mlflow.genai.monitor()` function
- **Always verify with `list_scorers()`** after registration — silent failures are common (wrong experiment, permissions, limit hit)
- Check `list_scorers()` before registering and skip names that already exist — never bulk-delete scorers; only delete one you created, or after the user confirms
- **`stop()` vs `delete_scorer()`**: `stop()` sets sample_rate to 0 (scorer stays registered, can be restarted). `delete_scorer(name=...)` removes permanently
- **`get_scorer(name=...)`**: retrieve a specific registered scorer to stop, restart, or inspect
- **`filter_string`**: `ScorerSamplingConfig(sample_rate=0.7, filter_string="attributes.status = 'OK'")` limits which traces the scorer evaluates (same syntax as `mlflow.search_traces()`)
- Access scorer name via `s.name` (preferred) or `getattr(s, 'name', ...)` — NOT `s._server_name` (doesn't exist)
- Always verify scorers are running after setup: `for s in list_scorers(): print(f"{s.name}: {s.sample_rate*100:.0f}%")`
- Validate scorers produce scores on real traces before declaring them working
- Max 20 scorers per experiment
- Sampling rates: Safety/Correctness=1.0, Relevance/Guidelines=1.0, trace-aware=0.5–0.7, expensive custom=0.05–0.2
- For the complete step-by-step walkthrough with all 6 built-in scorers, see [evaluation-monitoring.md](evaluation-monitoring.md) → "Register Scheduled Scorers"

### Model Versioning & Aliases
- Use `@prod`, `@dev`, `@test` aliases on the registered model
- Use `@champion` / `@challenger` for A/B testing
- Set alias after logging: `MlflowClient().set_registered_model_alias(model_name, "prod", version)`
- Find latest version: `max(client.search_model_versions(f"name='{MODEL}'"), key=lambda x: int(x.version)).version`

### Prompt Versioning
- Version the system prompt in the UC Prompt Registry (`mlflow.genai.register_prompt` / `load_prompt`) instead of hardcoding it in `agent.py`; promote and roll back by moving the `production` / `staging` alias, with no code change
- It only appears on the experiment **Prompts** tab if an experiment is active when registering or loading, and trace → prompt lineage only links when `load_prompt()` runs inside the traced function
- Full patterns, UI requirements, verification and gotchas: see [prompt-versioning.md](prompt-versioning.md)

### Feature Engineering
- **Always read from tables** (not in-memory DataFrames) when writing features so UC records lineage: `spark.table(f"{FQ}.silver_tbl")` not `silver_df`
- **Feature Tables vs Feature Views**: use Feature Tables for static/batch features, Feature Views for time-windowed aggregations
- **FeatureEngineeringClient** is pre-installed on DBR 16+ notebook clusters but may have SDK conflicts on serverless ephemeral compute
- **Feature Views materialization limits**: `RollingWindow` with `Sum`/`Avg`/`Count` cannot be materialized to online stores; only `ColumnSelection` and `TumblingWindow`/`SlidingWindow` support online materialization
- **get_feature() on re-runs**: registered Feature objects retrieved via `fe.get_feature()` may lose their `DeltaTableSource` table name on re-runs, causing `INVALID_PARAMETER_VALUE` errors. Catch and treat as "already exists"
- **FeatureLookup for training**: use `fe.create_training_set()` with `FeatureLookup` for point-in-time correct joins; this is the standard training path
- **fe.log_model()**: when logging a model trained on a FeatureLookup training set, use `fe.log_model()` instead of `mlflow.sklearn.log_model()` so serving endpoints auto-resolve features at inference time
- **Online store capacity**: Lakebase online stores use capacity units (CU_1, CU_2, CU_4, CU_8). Start with CU_1 for dev/demo
- **publish_table vs materialize_features**: `publish_table` is for classic Feature Tables; `materialize_features` is for Feature Views. Do not mix them
- **Automatic feature lookup requires fe.log_model()**: if you log with `mlflow.sklearn.log_model()` instead, Model Serving will NOT auto-resolve features from the online store
- **Lakebase network access**: serverless notebooks cannot directly connect to Lakebase Postgres endpoints (no egress). The online store is consumed from serving clients, apps, or agents, not notebooks
- **score_batch needs fe.log_model() lineage**: `fe.score_batch()` only auto-resolves features for models logged with `fe.log_model()`. For models logged with `mlflow.pyfunc.log_model()`, pass features manually
- **Do not duplicate features across Feature Tables and Feature Views**: creating the same feature in both adds duplicate computation, storage, and governance
- **FeatureSpec mixing constraint**: a FeatureSpec containing Feature Views cannot include FeatureLookup or FeatureFunction definitions in the same spec. Keep them separate

### Feature Engineering Runtime
- **Run `FeatureEngineeringClient` calls in a serverless notebook or job.** From local databricks-connect they fail with 401 "Credential was not sent or was of an unsupported type", and `create_table` can leave a UC table with no feature registration. A Spark session must exist before `FeatureEngineeringClient()`.
- **Experiment path collisions**: creating `/Users/{username}/{project_name}` (via `get_or_create_uc_experiment`) fails if a workspace folder with that name already exists (for example your notebook folder). Suffix it, e.g. `-experiment`.
