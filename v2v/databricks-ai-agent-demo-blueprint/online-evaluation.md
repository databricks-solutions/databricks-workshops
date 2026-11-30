# Online Evaluation Runs + Production Monitoring with UC Evaluation Datasets

How the three online pieces fit together, and how to call each one:

1. **Production monitoring**: scheduled scorers score a sample of live traces continuously.
2. **Online evaluation runs**: an on-demand `mlflow.genai.evaluate()` over production traces that already exist (no `predict_fn`), plus backfills of scheduled scorers over historical traces.
3. **UC evaluation datasets**: production traces worth keeping are curated into a versioned dataset in Unity Catalog. That dataset then gates the next release through offline evaluation.

Registration code for scheduled scorers (all 6 built-ins, sampling rates, filters, verification) lives in [evaluation-monitoring.md](evaluation-monitoring.md) → "Register Scheduled Scorers for Production Monitoring". This file covers what that section doesn't: how online runs are called, how results are stored, and how UC datasets close the loop.

Source: Databricks docs (Production monitoring, Backfill historical traces, Evaluate your agent, Building MLflow evaluation datasets), rechecked 2026-11-11, and the API signatures, defaults and error types were confirmed in the `mlflow-skinny` 3.18.0 and `databricks-agents` 1.13.0 source. The code hasn't been run end to end against a live workspace. Backfill is **Beta**.

**docSearch first:**
- `"mlflow genai production monitoring scheduled scorers ScorerSamplingConfig"`
- `"databricks agents backfill_scorers BackfillScorerConfig historical traces"`
- `"mlflow genai evaluate answer sheet existing traces search_traces without predict_fn"`
- `"mlflow genai datasets create_dataset merge_records production traces Unity Catalog"`

## How online evaluation works

```
users → deployed agent → traces (UC trace storage)
                            │
          ┌─────────────────┼──────────────────────────┐
          ▼                 ▼                          ▼
 scheduled scorers   online evaluation run      curate into UC dataset
 (continuous,        (on demand: evaluate()     (create_dataset +
  sampled)            over search_traces)        merge_records)
          │                 │                          │
  feedback attached   "Evaluation runs" tab     offline evaluate() with
  to each trace       in the experiment         predict_fn before promoting
```

| Piece | When it runs | What it scores | Where results show |
|---|---|---|---|
| Scheduled scorers | Continuously after `.start()` | A sample of new production traces (`sample_rate`, optional `filter_string`) | Attached as feedback to each evaluated trace: experiment **Traces** tab + monitoring dashboards |
| Backfill (Beta) | On demand, async job | Historical traces in a time window, with already-registered scorers | Same as scheduled scorers (feedback on the traces) |
| Online evaluation run | On demand | A set of existing production traces you select | Experiment **Evaluation runs** tab (one row per trace, Pass/Fail with rationale) |
| Offline evaluation on a UC dataset | Before each release | Your agent re-run on curated inputs (`predict_fn`) | **Evaluation runs** tab, linked to the dataset in the **Datasets** tab |

Use **the same scorers** in all four, so scores from production and pre-release testing can be compared directly.

## Prerequisites

- UC trace storage on the experiment (see Critical Setup Sequence in [SKILL.md](SKILL.md)); online scoring reads traces from UC.
- A SQL warehouse set for **monitoring jobs** on the experiment. Without it, production monitoring jobs fail on UC traces:

```python
from mlflow.tracing import set_databricks_monitoring_sql_warehouse_id
set_databricks_monitoring_sql_warehouse_id(sql_warehouse_id=WAREHOUSE_ID, experiment_id=EXP_ID)  # experiment_id optional: defaults to active
```

- Select the (UC-backed) experiment before registering scorers or running `evaluate()`: `mlflow.set_experiment(experiment_id=EXP_ID)`, or `get_or_create_uc_experiment(...)` from `scripts/uc_experiment.py`. Never a bare `set_experiment(<name>)`, which silently creates a managed experiment for a new name.
- **Tag production traces in the agent.** MLflow does not set `tags.environment` itself. Every `search_traces` filter below uses it, and without the tag they return **zero rows** without any error. Set it inside the traced predict path (in the serving environment, read it from an environment variable):

```python
import os
# inside agent.py, within the traced predict / predict_stream path.
# Read it from config so dev runs and offline eval (which call the same code) aren't tagged production.
mlflow.update_current_trace(tags={"environment": os.environ.get("AGENT_ENV", "dev")})   # AGENT_ENV=production in serving
```

  If your traces aren't tagged yet, drop `AND tags.environment = 'production'` from the filters and scope by time and status instead.

## 1. Production monitoring (continuous)

📖 [Production monitoring](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/production-monitoring)

```python
from mlflow.genai.scorers import Safety, RelevanceToQuery, ScorerSamplingConfig

safety = Safety().register(name="safety")
safety = safety.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))

relevance = RelevanceToQuery().register(name="relevance_to_query")
relevance = relevance.start(sampling_config=ScorerSamplingConfig(
    sample_rate=0.5, filter_string="attributes.status = 'OK'"))   # same syntax as search_traces
```

How it behaves:
- The service scores a **sample** of incoming traces asynchronously. It never blocks the agent's response.
- Results are **attached as feedback to each evaluated trace**. For multi-turn judges, they attach to the first trace in each session.
- Allow **15–20 minutes** for first results to appear.
- At most **20 scorers** per experiment.
- Custom `@scorer` functions must be defined in a Databricks notebook, with imports inside the function body. Class-based scorers can't be registered.

## 2a. Call an online evaluation run (score existing production traces)

Use this for an on-demand quality check of real traffic: last week's traces, one customer segment, the traces behind a complaint, or a new scorer you want to try before scheduling it. This is **answer-sheet evaluation**: the agent does not run again, and the scorers grade the traces as they are.

```python
import mlflow
from mlflow.genai.scorers import Safety, RelevanceToQuery, Guidelines

mlflow.set_experiment(experiment_id=EXP_ID)

traces = mlflow.search_traces(
    filter_string="attributes.status = 'OK' AND tags.environment = 'production'",
    order_by=["attributes.timestamp_ms DESC"],
    max_results=200,
)

results = mlflow.genai.evaluate(
    data=traces,                       # existing traces; no predict_fn
    scorers=[Safety(), RelevanceToQuery(), Guidelines(name="tone", guidelines="...")],
)
```

- The run appears under the experiment's **Evaluation runs** tab: one row per trace, Pass/Fail per scorer. Hover over a label for the judge's rationale, and click a request to open the full trace.
- The filter string decides what you're evaluating. Check it does what you mean: for example, `attributes.status = 'OK'` selects successful traces, not failing ones.
- Scorers that worked in development with `predict_fn` usually work on production traces too. If production traces have a different shape (other span names or outputs), adjust the scorers before scheduling them.

## 2b. Backfill scheduled scorers over historical traces (Beta)

📖 [Backfill scorers](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/backfill-scorers)

When you add or change a scheduled scorer, backfill it so its trend line also covers past traffic:

```python
from datetime import datetime, timezone
from databricks.agents.scorers import backfill_scorers, BackfillScorerConfig

# By name, at each scorer's current sample rate; no dates = last 7 days only (set client-side in databricks-agents)
job_id = backfill_scorers(scorers=["safety", "relevance_to_query"])

# From a date, with a different sample rate for one scorer
job_id = backfill_scorers(
    scorers=[BackfillScorerConfig(scorer=safety, sample_rate=0.8)],
    start_time=datetime(2026, 10, 1, tzinfo=timezone.utc),   # tz-aware; a naive datetime is read as local time
                                                             # end_time omitted = through now
)
```

- Scorers must already be **registered and started** in the experiment. Otherwise you get `Scheduled scorer 'X' not found in experiment`; check names with `list_scorers()`.
- **One backfill per scorer at a time.** A second backfill for a scorer while its previous job is still running returns `HTTPError: 409 Conflict`; wait for that job to finish, then retry.
- The call returns a job ID and runs asynchronously. Results land as feedback on the traces, just like scheduled scoring.
- A `start_time` before your oldest retained trace is fine: it scores whatever traces still exist.
- Start with a short window, and keep sample rates moderate on large histories, because cost and runtime grow with trace count.

## 3. Online datasets in Unity Catalog: close the loop

📖 [Build evaluation datasets](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/build-eval-dataset)

Production traces are your best test cases. Curate them into a **versioned evaluation dataset stored as a UC table**, then use that dataset as the gate before every release.

```python
import mlflow
from databricks.sdk.errors import NotFound
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import create_dataset, get_dataset

# Fully qualified UC table; needs CREATE TABLE on the schema.
# MLflow 3.x takes `name=` (it is the UC table name on Databricks); older docs show `uc_table_name=`.
AGENT = "<agent>"                                   # short agent name used in table names
DATASET = f"{CATALOG}.{SCHEMA}.{AGENT}_prod_eval"

def get_or_create_dataset(name):
    try:
        return get_dataset(name=name)
    except NotFound:                      # UC table doesn't exist yet
        return create_dataset(name=name)
    except MlflowException as e:         # table exists but isn't registered as a dataset
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise                          # auth / permission / other errors surface
        return create_dataset(name=name)

dataset = get_or_create_dataset(DATASET)

# Pull a window of recent production traces (already scored by the scheduled scorers)
traces = mlflow.search_traces(
    filter_string="attributes.status = 'OK' AND tags.environment = 'production'",
    order_by=["attributes.timestamp_ms DESC"],
    max_results=500,
)

# Keep only the WEAK ones: any failed judge (built-in judges return "no") or negative user feedback (False).
# Each row's `assessments` is a list of dicts: {"assessment_name": ..., "feedback": {"value": ...}, ...}
def is_weak(assessments):
    for a in assessments or []:
        value = (a.get("feedback") or {}).get("value")
        if value is False or str(value).lower() == "no":
            return True
    return False

weak = traces[traces["assessments"].apply(is_weak)].head(100)
print(f"{len(weak)} weak traces out of {len(traces)}")

# Optional: attach ground truth before adding (SMEs, or answers you've verified)
for trace_id in weak["trace_id"][:20]:
    mlflow.log_expectation(trace_id=trace_id, name="expected_facts", value=["<fact 1>", "<fact 2>"])

# RE-FETCH after logging expectations: `weak` is a snapshot from before they existed, so merging it
# gives records with empty expectations ({}).
weak_ids = list(weak["trace_id"])
fresh = mlflow.search_traces(filter_string="attributes.status = 'OK' AND tags.environment = 'production'",
                             max_results=500)
weak = fresh[fresh["trace_id"].isin(weak_ids)]

dataset = dataset.merge_records(weak)            # dedupes on inputs; safe to re-run each week
```

Then gate the next release (new prompt version, model or agent code) on it with **offline** evaluation, which re-runs the agent:

Records merged from traces have `inputs = {"request": "<the trace's request as a JSON string>"}`, not your agent's arguments. `evaluate()` calls `predict_fn(**inputs)`, so `predict_fn` must take `request` and parse it:

```python
import json
def predict_fn(request):                           # key name must be `request`
    args = json.loads(request)                     # e.g. {"question": "..."} for a traced ask(question)
    return ask(args["question"])                   # your agent's entry point

results = mlflow.genai.evaluate(data=get_dataset(name=DATASET), predict_fn=predict_fn, scorers=JUDGES)
```

Alternatively, merge clean records yourself (`[{"inputs": {"question": q}, "expectations": {...}}]`) so a `predict_fn(question)` works directly, but you lose the trace link.

Choosing which traces to add:
- The most valuable traces are the ones online scoring flagged as weak (failing Safety, Relevance or Guidelines), plus those with negative user feedback. That's what `is_weak` above keeps.
- Filter on assessments in pandas as shown. The docs only show trace status and tags in `filter_string`, not assessment values.
- Custom scorers may return other values (numbers, `"fail"`). Extend `is_weak` to match them, for example by checking `a["assessment_name"]` and a score threshold.
- The multi-turn `UserFrustration` judge returns `"none"`, `"resolved"` or `"unresolved"`, not yes/no. To curate frustrated conversations, also treat `value == "unresolved"` as weak.
- Tag traces in the app (for example `tags.environment`, `tags.customer_tier`) so the filters stay simple.

UC dataset limits (Building MLflow evaluation datasets, rechecked 2026-11-11): **2,000 rows** per dataset, **20 expectations** per record, and datasets can't live in catalogs encrypted with customer-managed keys (CMK workspaces are fine if the dataset is in a non-CMK catalog). Your Databricks account team can ask for these limits to be relaxed. If you need more rows, split datasets by intent, such as `_prod_eval_routing` and `_prod_eval_rag`.

## Suggested cadence for a demo or customer rollout

| Cadence | Action |
|---|---|
| At deploy | Start scheduled scorers. Set the monitoring SQL warehouse. Backfill the last 7 days if traffic already exists. |
| Weekly | Run an online evaluation run on the past week's traces. `merge_records` the weak ones into the UC dataset. Add expectations for the most important ones. |
| Each release | Run offline `evaluate()` on the UC dataset with the new version's `predict_fn`. Promote only if scores hold or improve: model alias, prompt alias ([prompt-versioning.md](prompt-versioning.md)), or traffic split ([ab-testing-traffic.md](ab-testing-traffic.md)). |
| After changing a scorer | Re-register it, then backfill so its trend line is continuous. |

## Verify before declaring done

```python
from mlflow.genai.scorers import list_scorers
print([(s.name, s.sample_rate) for s in list_scorers()])      # scheduled scorers active
print(get_dataset(name=DATASET).to_df().shape)                 # UC dataset populated
print(len(weak), "weak traces added this run")
```

UI checks:
- Feedback appears on recent traces in the **Traces** tab (after 15–20 min).
- The on-demand run is listed under **Evaluation runs**.
- The UC dataset shows under **Datasets**, with its version and record count.

## Gotchas
- No monitoring SQL warehouse on the experiment → monitoring jobs fail on UC traces. This is separate from `MLFLOW_TRACING_SQL_WAREHOUSE_ID`, which notebooks use to read traces.
- An online evaluation run never calls the agent. To test a *change*, you need offline evaluation with `predict_fn` on the UC dataset.
- Backfill only works for scorers that are registered **and started** in the experiment, and with no dates it covers just the last 7 days.
- Scorers are graded the same way online and offline only if they read the same span structure. Spot-check one production trace with each scorer before scheduling it.
