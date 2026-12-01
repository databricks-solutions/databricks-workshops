# ML Pipeline & Feature Engineering Reference

📖 [Feature Store](https://docs.databricks.com/aws/en/machine-learning/feature-store/) · [Feature tables](https://docs.databricks.com/aws/en/machine-learning/feature-store/uc/feature-tables-uc) · [Feature Views](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views) · [Point-in-time joins](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series) · [Train with Feature Store](https://docs.databricks.com/aws/en/machine-learning/feature-store/train-models-with-feature-store) · [Online feature store](https://docs.databricks.com/aws/en/machine-learning/feature-store/online-feature-store) · [Model lifecycle / aliases](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/) · [Data quality monitoring](https://docs.databricks.com/aws/en/data-governance/unity-catalog/data-quality-monitoring/)

## Medallion Architecture

Every demo should follow bronze -> silver -> gold/features:

### Bronze: Raw Ingestion

```python
# Ingest raw data to bronze layer
raw_df = spark.read.format("csv").option("header", True).option("inferSchema", True) \
    .load(f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/raw_data.csv")

raw_df.write.mode("overwrite").saveAsTable(f"{FQ}.<table>_bronze")
```

For streaming ingestion, use Auto Loader:
```python
df = (spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/_schema")
    .load(f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/incoming/"))

df.writeStream.option("checkpointLocation", f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/_checkpoint") \
    .trigger(availableNow=True) \
    .toTable(f"{FQ}.<table>_bronze")
```

### Silver: Cleaned & Typed

**CRITICAL**: Read from the bronze **table** (not an in-memory DataFrame) so Unity Catalog records lineage.

```python
from pyspark.sql import functions as F

bronze_tbl = spark.table(f"{FQ}.<table>_bronze")   # <-- explicit table read for UC lineage
silver_df = (bronze_tbl
    .dropDuplicates(["id"])
    .filter(F.col("id").isNotNull())
    .withColumn("numeric_col", F.col("numeric_col").cast("double"))
    .withColumn("bounded_col", F.least(F.col("bounded_col"), F.lit(1.5)))
    .filter(F.col("range_col").between(300, 850)))

silver_df.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{FQ}.<table>_silver")
```

### Labels Table (separate from features)

Keep labels in a dedicated table so features and targets are decoupled:

```python
# Read from SILVER table (not in-memory) for lineage: silver -> labels
(spark.table(f"{FQ}.<table>_silver")
    .select("id", "target_col")
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{FQ}.training_labels"))
```

---

## Feature Engineering with Feature Tables (Classic)

Feature Tables are governed Delta tables with primary keys, created via the `FeatureEngineeringClient`. They serve as the reusable feature layer across multiple models.

### Step 1: Define base + derived features

**CRITICAL**: Read from the **silver table** (not in-memory DataFrame) so UC records `silver -> feature_table` lineage.

```python
from pyspark.sql import functions as F

BASE_FEATURES = ["col_a", "col_b", "col_c", "col_d", "col_e"]

silver_tbl = spark.table(f"{FQ}.<table>_silver")           # <-- explicit table read
feat = (silver_tbl.select("id", *BASE_FEATURES)
    # --- derived features ---
    .withColumn("ratio_a_b",
        F.round(F.col("col_a") / (F.col("col_b") + F.lit(1.0)), 4))
    .withColumn("flag_threshold",
        (F.col("col_c") > 0).cast("int"))
    .withColumn("high_value_flag",
        (F.col("col_d") > F.lit(0.8)).cast("int"))
    .withColumn("normalized_e",
        F.round(F.col("col_e") / (F.col("col_b") + F.lit(1.0)), 4))
    .withColumn("stable_flag",
        (F.col("col_a") >= F.lit(3)).cast("int")))
```

### Step 2: Create the Feature Table

```python
from databricks.feature_engineering import FeatureEngineeringClient
fe = FeatureEngineeringClient()

fe.create_table(
    name=f"{FQ}.<entity>_features",
    primary_keys=["id"],
    df=feat,
    description="Features engineered from <table>_silver; reused across "
                "multiple models. Base attributes + derived risk/quality features.",
)
```

**Note**: `FeatureEngineeringClient` is pre-installed on DBR 16+ notebook clusters. If unavailable on serverless ephemeral compute, use the SQL approach:
```sql
ALTER TABLE <catalog>.<schema>.<features_table>
ADD CONSTRAINT pk_features PRIMARY KEY (id);
```

### Step 3: Write updated features (incremental)

```python
# On subsequent runs, use write_table to update:
fe.write_table(
    name=f"{FQ}.<entity>_features",
    df=new_features_df,
    mode="merge",    # "merge" for upsert, "overwrite" for full refresh
)
```

---

## Feature Views (Next-Generation)

Feature Views are the declarative feature engineering primitive. Define once, compute/materialize on demand. They complement Feature Tables for time-windowed aggregation features.

### Feature Tables vs Feature Views

| | Feature Tables (classic) | Feature Views (new) |
|---|---|---|
| **API** | `fe.create_table()` + `fe.write_table()` | `fe.create_feature()` (one-step) |
| **Computation** | You manage the Spark job | Declarative: define once, compute on demand |
| **Time windows** | Manual window logic | Built-in `RollingWindow`, `TumblingWindow`, `SlidingWindow` |
| **Point-in-time joins** | Only if the feature table has a timeseries key (`timeseries_columns`) **and** the lookup passes `timestamp_lookup_key`; otherwise `FeatureLookup` joins the latest value ([docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series)) | Automatic in `create_training_set` |
| **Online serving** | Publish to online store manually | Materialize to Lakebase-backed store |
| **Best for** | Static features, full control | Aggregation features, time-windowed metrics |

### Best Practice: When to Use Which

**Feature Tables** are the right choice for reusable, curated features from complex or multi-stage batch pipelines where you need full pipeline control, Delta Sharing, third-party online stores, or a GA-only authoring path.

**Feature Views** are the right choice for declarative transformations, time-window aggregations, streaming features, and managed materialization for newer projects.

**Together**: a Feature View can consume a Delta table produced by an upstream feature-table pipeline when that layering is useful. Use feature tables for durable base features and Feature Views for managed derived or real-time features — only when the separation is clear.

**Key constraints:**
- **Do not duplicate features across both systems.** Creating the same feature as both a Feature Table column and a Feature View adds duplicate computation, storage, and governance overhead.
- **A FeatureSpec containing Feature Views cannot be mixed with FeatureLookup or FeatureFunction definitions in the same spec.** Keep Feature View specs and Feature Table specs separate.
- **Both authoring methods can publish to the Online Feature Store.** Feature Tables use `fe.publish_table()`; Feature Views use `fe.materialize_features()`.

**Rule of thumb:** start with Feature Tables for your core entity features (the "golden record" for each entity), and add Feature Views when you need time-windowed aggregations, streaming features, or managed refresh schedules. For greenfield projects with simple feature needs, Feature Views alone may suffice.

### Setup: Source and Imports

```python
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    DeltaTableSource,
    Feature,
    AggregationFunction,
    Sum,
    Avg,
    ColumnSelection,
    RollingWindow,
    TumblingWindow,
)
from datetime import timedelta

fe = FeatureEngineeringClient()

# Point at the source table (typically the silver layer)
source = DeltaTableSource(
    catalog_name=CATALOG,
    schema_name=SCHEMA,
    table_name="<table>_silver",
)
```

### Create Aggregation Feature Views

```python
def get_or_create_feature(name, **kwargs):
    """Create a feature if it doesn't exist, otherwise retrieve it."""
    try:
        fe.create_feature(
            catalog_name=CATALOG, schema_name=SCHEMA, name=name, **kwargs)
        print(f"  Created: {name}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"  Already registered: {name}")
        else:
            raise e
    return Feature(name=name, **kwargs)

# --- TumblingWindow: non-overlapping fixed-size windows ---
avg_metric_30d = get_or_create_feature(
    "avg_metric_30d",
    source=source,
    function=AggregationFunction(
        Avg(input="<numeric_col>"),
        TumblingWindow(window_duration=timedelta(days=30)),
    ),
    entity=["<group_key>"],
    timeseries_column="<timestamp_col>",
)

# --- RollingWindow: sliding lookback from each point ---
total_amount_7d = get_or_create_feature(
    "total_amount_7d",
    source=source,
    function=AggregationFunction(
        Sum(input="<amount_col>"),
        RollingWindow(window_duration=timedelta(days=7)),
    ),
    entity=["<group_key>"],
    timeseries_column="<timestamp_col>",
)

# --- ColumnSelection: pass-through / latest value (no aggregation) ---
latest_value = get_or_create_feature(
    "latest_<col>",
    source=source,
    function=ColumnSelection("<col>"),
    entity=["<group_key>"],
    timeseries_column="<timestamp_col>",
)
```

### Compute Features (ad-hoc, no materialization)

```python
feature_df = fe.compute_features(
    features=[avg_metric_30d, total_amount_7d]
)
display(feature_df)
```

---

## Training Sets with Point-in-Time Joins

### Classic Feature Tables: FeatureLookup

```python
from databricks.feature_engineering import FeatureLookup

# Load labels (just the key + target)
labels_df = spark.table(f"{FQ}.training_labels")

# NOT point-in-time: without a timeseries key this joins each id's current feature values.
training_set = fe.create_training_set(
    df=labels_df,
    feature_lookups=[
        FeatureLookup(
            table_name=f"{FQ}.<entity>_features",
            lookup_key="id",
            feature_names=["col_a", "col_b", "ratio_a_b", "flag_threshold"],
        ),
    ],
    label="target_col",
    exclude_columns=["<other_label_df_key_cols>"],   # every non-feature, non-label column in labels_df, e.g. application_id;
                                                     # otherwise it becomes a required model input at scoring time
)

# Point-in-time (https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series): the feature table needs a timeseries key
# (create_table(..., primary_keys=["id", "<ts_col>"], timeseries_column="<ts_col>")) and the lookup
# passes the label's event time. Exclude that timestamp from the training set, or it becomes a required
# model input at scoring time.
pit_training_set = fe.create_training_set(
    df=labels_df,                                     # must contain id, <event_ts_col>, target_col
    feature_lookups=[
        FeatureLookup(
            table_name=f"{FQ}.<entity>_features",
            lookup_key="id",
            timestamp_lookup_key="<event_ts_col>",
            feature_names=["col_a", "col_b", "ratio_a_b", "flag_threshold"],
        ),
    ],
    label="target_col",
    exclude_columns=["<event_ts_col>", "<other_label_df_key_cols>"],
)

training_df = pit_training_set.load_df()   # point-in-time; use training_set.load_df() only when there is no timeseries key
```

### Feature Views: Automatic Point-in-Time Joins

```python
# Feature Views handle point-in-time correctness automatically
labeled_df = (spark.table(f"{FQ}.<table>_silver")
    .select("<group_key>", "<timestamp_col>", "target_col"))

training_set = fe.create_training_set(
    df=labeled_df,
    features=[avg_metric_30d, total_amount_7d],
    label="target_col",
)

training_df = training_set.load_df()
```

---

## Online Store (Lakebase)

Publish features to a Lakebase-backed online store for millisecond point lookups at inference time.

### Create Online Store

```python
from databricks.feature_engineering.entities import (
    OfflineStoreConfig,
    OnlineStoreConfig,
    CronSchedule,
    TableTrigger,
)

ONLINE_STORE_NAME = "<project>-online-store"

try:
    store = fe.create_online_store(name=ONLINE_STORE_NAME, capacity="CU_1")
    print(f"Created online store: {store.name}")
except Exception as e:
    if "already exists" in str(e).lower():
        store = fe.get_online_store(name=ONLINE_STORE_NAME)
        print(f"Online store already exists: {store.name}")
    else:
        raise e
```

### Materialize Features

Trigger rules by feature type:
- `TumblingWindow` / `SlidingWindow` -> `CronSchedule` -> offline + online
- `RollingWindow` (Sum/Avg/Count) -> NOT supported for online materialization
- `ColumnSelection` -> `TableTrigger` -> online only

```python
# Retrieve registered feature objects for materialization
reg_feature_a = fe.get_feature(full_name=f"{CATALOG}.{SCHEMA}.avg_metric_30d")
reg_feature_b = fe.get_feature(full_name=f"{CATALOG}.{SCHEMA}.latest_<col>")

# TumblingWindow aggregations -> offline + online (hourly refresh)
fe.materialize_features(
    features=[reg_feature_a],
    offline_config=OfflineStoreConfig(
        catalog_name=CATALOG,
        schema_name=SCHEMA,
        table_name_prefix="<project>_offline",
    ),
    online_config=OnlineStoreConfig(
        catalog_name=CATALOG,
        schema_name=SCHEMA,
        table_name_prefix="<project>_online",
        online_store_name=ONLINE_STORE_NAME,
    ),
    trigger=CronSchedule(
        quartz_cron_expression="0 0 * * * ?",  # every hour
        timezone_id="UTC",
    ),
)

# ColumnSelection -> online only (refreshes on source table update)
fe.materialize_features(
    features=[reg_feature_b],
    online_config=OnlineStoreConfig(
        catalog_name=CATALOG,
        schema_name=SCHEMA,
        table_name_prefix="<project>_latest_online",
        online_store_name=ONLINE_STORE_NAME,
    ),
    trigger=TableTrigger(),
)
```

---

## Feature Serving Endpoint

Serve feature values at low latency via REST API. Pass entity keys, get back feature values.

### Create FeatureSpec + Endpoint

```python
from databricks.feature_engineering.entities.feature_serving_endpoint import (
    EndpointCoreConfig,
    ServedEntity,
)

FEATURE_SPEC_NAME = f"{CATALOG}.{SCHEMA}.<project>_feature_spec"
ENDPOINT_NAME = "<project>-feature-serving"

# FeatureSpec bundles features into a single deployable unit
try:
    fe.create_feature_spec(
        name=FEATURE_SPEC_NAME,
        features=[reg_feature_a, reg_feature_b],
    )
    print(f"Created FeatureSpec: {FEATURE_SPEC_NAME}")
except Exception as e:
    if "already exists" in str(e).lower():
        print(f"FeatureSpec already exists: {FEATURE_SPEC_NAME}")
    else:
        raise e

# Feature Serving Endpoint
try:
    fe.create_feature_serving_endpoint(
        name=ENDPOINT_NAME,
        config=EndpointCoreConfig(
            served_entities=ServedEntity(
                feature_spec_name=FEATURE_SPEC_NAME,
                workload_size="Small",
                scale_to_zero_enabled=True,
            )
        ),
    )
    print(f"Created serving endpoint: {ENDPOINT_NAME}")
except Exception as e:
    if "already exists" in str(e).lower():
        print(f"Serving endpoint already exists: {ENDPOINT_NAME}")
    else:
        raise e
```

### When to Use What

| Use case | What to use | How it works |
|---|---|---|
| **Model training / batch inference** | `fe.create_training_set()` | Computes point-in-time-correct features from source; no online store needed |
| **Deployed models (real-time)** | **Model Serving endpoint** | Endpoint auto-looks up features from online store via lineage tracked at `fe.log_model()` time |
| **External apps needing raw features** | **Feature Serving endpoint** | REST API returns feature values without a model, for downstream services or dashboards |

---

## Publishing Classic Feature Tables to Online Store

For classic feature tables (not Feature Views), use `fe.publish_table()` to sync the offline table to a Lakebase online store:

```python
online_store = fe.get_online_store(name="<project>-online-store")

fe.publish_table(
    online_store=online_store,
    source_table_name=f"{FQ}.<entity>_features",
    online_table_name=f"{CATALOG}.{SCHEMA}.<entity>_features_online",
)
```

`publish_table` creates the online table if it does not exist, syncs data from the offline table, and sets up infrastructure to keep them in sync. The default mode is `TRIGGERED` (sync on demand). In production, use a **Lakebase synced table** with `CONTINUOUS` mode so the online store stays in sync automatically (requires the Lakebase DB registered as a UC catalog with `CREATE CATALOG` on the metastore).

---

## Online Feature Lookup Patterns

One governed feature definition serves two paths:
- **Offline** (Delta) for training/batch via `FeatureLookup` or `compute_features`
- **Online** (Lakebase) for millisecond point lookups at inference time

### Direct Lakebase Point Lookup (for agents, apps, external services)

The online store is consumed by whatever performs real-time scoring (Databricks App, agent tool, or external service) over the Lakebase SQL endpoint:

```python
import psycopg2

# Generate a database credential:
#   databricks postgres generate-database-credential --project <project>
LB_HOST = "<endpoint>.database.<region>.cloud.databricks.com"
LB_DB = "databricks_postgres"

conn = psycopg2.connect(
    host=LB_HOST,
    dbname=LB_DB,
    user="<service_principal_or_email>",
    password="<oauth_token>",  # from generate-database-credential
    sslmode="require",
)
cur = conn.cursor()
cur.execute(
    "SELECT <feat1>, <feat2>, <feat3> "
    "FROM public.<entity>_features_online WHERE <pk_col> = %s",
    (entity_id,),
)
features = cur.fetchone()   # single-digit-ms point lookup in-region
```

**Where this runs**: the online store is consumed from the serving client (model endpoint, Databricks App, agent tool, or external service), not from notebooks. Serverless notebooks have no direct network egress to the Lakebase Postgres port.

### Automatic Feature Lookup in Model Serving

When a model is trained with `FeatureLookup` and logged via `fe.log_model()`, Model Serving **automatically** looks up features from the online store at inference time. No manual lookup code is needed:

1. Train with `fe.create_training_set()` using `FeatureLookup`
2. Log with `fe.log_model()` (not `mlflow.sklearn.log_model`)
3. Publish features to online store with `fe.publish_table()`
4. Deploy model to a serving endpoint
5. At inference, pass only the **lookup key** (e.g., entity ID); Model Serving resolves features automatically

```python
# Step 2: Log model with feature lineage
# Cast integer features to int64 BEFORE fit and input_example. The online store returns INT as int64,
# while a signature inferred from Spark int columns is int32, so every serving request otherwise fails:
# "Can not safely convert int64 to int32".
#   X_train = X_train.astype({c: "int64" for c in X_train.select_dtypes("int32").columns})
fe.log_model(
    model=trained_model,
    artifact_path="model",
    flavor=mlflow.sklearn,
    training_set=training_set,   # captures FeatureLookup lineage
    registered_model_name=f"{FQ}.<model_name>",
    input_example=X_sample,
)
```

At serving time, the request only needs the lookup key:
```python
import requests
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
response = requests.post(
    f"{w.config.host}/serving-endpoints/<endpoint>/invocations",
    headers=w.config.authenticate(),                   # OAuth/PAT from your Databricks auth config
    json={"dataframe_records": [{"<pk_col>": "<entity_id>"}]},
)
# Model Serving auto-resolves features from the online store
```

The online lookup returns each key's **latest** feature values. A timestamp sent in the request is ignored (with a warning), so serving is not point-in-time even for a timeseries-trained model.

### Batch Scoring with Feature Lookups (score_batch)

For batch inference, `fe.score_batch()` automatically joins features from the feature table:

```python
# Provide the lookup keys; score_batch resolves features automatically.
# For a point-in-time (timeseries) model, also pass the timestamp_lookup_key column, or it fails with
# "timestamp lookup key '<ts>' not found in DataFrame".
keys_df = spark.table(f"{FQ}.<scoring_input>").select("<pk_col>")            # PIT model: .select("<pk_col>", "<event_ts_col>")

predictions = fe.score_batch(
    model_uri=f"models:/{FQ}.<model_name>@prod",   # the skill's production alias (see deployment.md)
    df=keys_df,
)

predictions.write.mode("overwrite").saveAsTable(f"{FQ}.scored_<table>")
```

You can also pass custom feature values to override specific features:
```python
# Override some features; score_batch looks up the rest
custom_df = spark.table(f"{FQ}.<scoring_input>").select("<pk_col>", "<custom_feature>")

predictions = fe.score_batch(
    model_uri=f"models:/{FQ}.<model_name>@prod",   # the skill's production alias (see deployment.md)
    df=custom_df,   # custom_feature used as-is; other features looked up
)
```

---

## Model Training

```python
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report

get_or_create_uc_experiment(f"/Users/{username}/{project_name}", CATALOG, SCHEMA)   # scripts/uc_experiment.py: new experiments are created UC-backed; existing ones used as-is
mlflow.sklearn.autolog()

# Load features (from feature table or training set)
df = training_df.toPandas() if hasattr(training_df, 'toPandas') else training_df
X = df.drop(columns=["id", "target_col"])
y = df["target_col"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="<model>_training"):
    model = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1)
    model.fit(X_train, y_train)

    y_pred = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)

    mlflow.log_metric("auc", auc)
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=f"{FQ}.<model_name>",
        input_example=X_test[:5],
    )
```

## Log Model with Feature Lineage

When logging a model trained on a `FeatureLookup` training set, use `fe.log_model` so the serving endpoint automatically resolves features at inference time:

```python
fe.log_model(
    model=model,
    artifact_path="model",
    flavor=mlflow.sklearn,
    training_set=training_set,        # from fe.create_training_set()
    registered_model_name=f"{FQ}.<model_name>",
)
```

## Batch Scoring

```python
import mlflow.pyfunc

model = mlflow.pyfunc.load_model(f"models:/{FQ}.<model_name>@prod")   # @champion only if you set it for A/B
features_df = spark.table(f"{FQ}.<entity>_features").toPandas()

predictions = model.predict(features_df.drop(columns=["id"]))
features_df["score"] = predictions

spark.createDataFrame(features_df).write.mode("overwrite") \
    .saveAsTable(f"{FQ}.scored_<table>")
```

## Summary Tables for Agent Tools

Create simple lookup tables that UC Function tools can query:

```python
# Model registry summary for get_champion_model_info tool
from mlflow.tracking import MlflowClient
c = MlflowClient(registry_uri="databricks-uc")
versions = c.search_model_versions(f"name='{FQ}.<model>'")

rows = []
for v in versions:
    run = c.get_run(v.run_id)
    rows.append({
        "version": int(v.version),
        "auc": round(run.data.metrics.get("auc", 0), 4),
        # search_model_versions items have no usable `aliases` list in MLflow 3.18; fetch the full version
        "alias": ",".join(c.get_model_version(f"{FQ}.<model>", v.version).aliases),
    })

spark.createDataFrame(rows).write.mode("overwrite") \
    .saveAsTable(f"{FQ}.model_registry_summary")
```

## Drift Monitoring Table

```python
# Calculate PSI per feature for drift detection
def psi(expected, actual, bins=10):
    """Population Stability Index."""
    import numpy as np
    breakpoints = np.linspace(min(expected.min(), actual.min()),
                              max(expected.max(), actual.max()), bins + 1)
    e_pct = np.histogram(expected, breakpoints)[0] / len(expected) + 1e-6
    a_pct = np.histogram(actual, breakpoints)[0] / len(actual) + 1e-6
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

# Compare the training window with a recent window, write to drift_summary
FEATURES = ["<feature_1>", "<feature_2>"]
train_pdf = spark.table(f"{FQ}.<training_features_table>").select(*FEATURES).toPandas()
recent_pdf = spark.table(f"{FQ}.<recent_scoring_table>").select(*FEATURES).toPandas()
drift = []
for f in FEATURES:
    v = psi(train_pdf[f].dropna().to_numpy(), recent_pdf[f].dropna().to_numpy())
    drift.append({"feature": f, "psi": v, "status": "drift" if v > 0.2 else "watch" if v > 0.1 else "ok"})
DRIFT_TABLE = f"{FQ}.drift_summary"
# Overwriting replaces someone else's history if the table already existed or wasn't created in this
# session. ASK the user first; set OVERWRITE_OK = True only after they confirm, otherwise append.
OVERWRITE_OK = not spark.catalog.tableExists(DRIFT_TABLE)
spark.createDataFrame(drift).write.mode("overwrite" if OVERWRITE_OK else "append").saveAsTable(DRIFT_TABLE)
```

For managed, scheduled drift and quality checks, use [data quality monitoring](https://docs.databricks.com/aws/en/data-governance/unity-catalog/data-quality-monitoring/) instead of hand-rolled PSI.


---

## Lakebase Online Store — Production Best Practices

### Capacity Planning & Sizing

| Environment | Recommended CU | RAM | Max Connections | Notes |
|---|---|---|---|---|
| Dev/Demo | 0.5–1 CU | ~1–2 GB | 105–218 | Scale-to-zero friendly |
| Staging | 2–4 CU | ~4–8 GB | 443–894 | Mirrors production shape |
| Production (small) | 4–8 CU | ~8–16 GB | 894–1795 | Most feature serving workloads |
| Production (large) | 8–16 CU | ~16–32 GB | 1795–3597 | High-throughput real-time inference |
| Production (XL) | 16–64 CU | ~32–128 GB | 3597–3993 | Autoscaling; large feature sets |

**Key sizing rules:**
- Each CU ≈ 2 GB RAM. RAM must fit your **working set** (hot features) — not necessarily all features.
- Start with `CU_1` for dev/demo, scale up based on latency SLOs. Check the backing Lakebase project's autoscaling range: in testing, a `CU_1` store reported `autoscaling_limit_min_cu=4, max_cu=8`, so the cost floor may be higher than CU_1 suggests.
- Lakebase now supports **autoscaling** (0.5–64 CU): set min/max range, Lakebase scales automatically.
- Autoscaling range constraint: `max - min ≤ 16 CU`. For example, 8–24 CU is valid, but 1–32 CU is not.
- For workloads > 64 CU, use larger fixed-size computes (65–112 CU, no autoscaling).

### Autoscaling Configuration

```python
# Create online store with autoscaling (recommended for production)
store = fe.create_online_store(
    name="<project>-online-store",
    capacity="CU_4",           # minimum CU
    # Autoscaling is configured in the Lakebase UI or via Terraform/SDK
    # Set min=4, max=16 for a typical production workload
)
```

**Autoscaling considerations:**
- Set minimum CU large enough to cache your working set in memory
- Performance may degrade briefly while scaling up and warming caches
- Connection limits are based on `min(max_CU, 8 × min_CU)`
- Scaling within configured range happens without downtime
- Changing min/max configuration may cause brief interruption

### Sync Modes for Online Tables

| Mode | Description | When to Use | Cost |
|---|---|---|---|
| **Snapshot** | One-time full copy | Source changes >10% of rows per cycle | 10x more efficient for bulk changes |
| **Triggered** | Scheduled incremental updates | Changes on a known cadence (hourly, daily) | Good cost/lag balance |
| **Continuous** | Real-time streaming (~seconds lag) | Changes must appear in near real-time | Highest cost; minimum 15s intervals |

**Best practices:**
- Use **Triggered** mode for most feature serving workloads (hourly or daily refresh is sufficient for batch-computed features)
- Use **Continuous** mode only for features that must reflect real-time changes (fraud detection, live recommendations)
- **Snapshot** mode for initial loads or features that are fully recomputed on each pipeline run
- Triggered and Continuous modes require **Change Data Feed** on the source Delta table:
  ```sql
  ALTER TABLE <catalog>.<schema>.<feature_table> SET TBLPROPERTIES (delta.enableChangeDataFeed = true);
  ```

### Monitoring Online Store Health

```python
# Programmatic health check via FeatureEngineeringClient
store = fe.get_online_store(name="<project>-online-store")
print(f"Store: {store.name}")
print(f"Status: {store.state}")
```

```sql
-- Check sync status for published tables
-- (Available in the Lakebase UI under Synced Tables)
-- For Feature Views, check materialization pipeline status in the
-- Feature Engineering UI or via fe.list_materialized_features(feature_name=...)  (returns is_online, job_id, table_name)
```

### Troubleshooting Common Lakebase Issues

| Symptom | Root Cause | Fix |
|---|---|---|
| `INVALID_PARAMETER_VALUE` on `get_feature()` | Feature object loses table name on re-runs | Catch and treat as "already exists" |
| High latency on first query after idle | Scale-to-zero cold start | Set min CU ≥ 1 for latency-sensitive workloads |
| `No egress to Lakebase` from notebook | Serverless notebooks block Postgres port | Query from serving endpoints, apps, or agents — not notebooks |
| Sync lag > expected | Triggered mode with infrequent schedule | Switch to Continuous or reduce trigger interval |
| `Change data feed not enabled` | Source table missing CDF property | Run `ALTER TABLE ... SET TBLPROPERTIES (delta.enableChangeDataFeed = true)` |
| Connection limit exceeded | Too many concurrent clients | Scale up CU (each CU adds ~225 max connections) |
| `RollingWindow` features missing online | Rolling aggregations not supported online | Use `TumblingWindow` or `SlidingWindow` instead for online |

### Security & Credentials

```python
# For direct Lakebase access from apps/agents:
# 1. Generate a database credential via CLI:
#    databricks postgres generate-database-credential --project <project>
#
# 2. Or use OAuth (recommended for production):
import psycopg2

conn = psycopg2.connect(
    host="<endpoint>.database.<region>.cloud.databricks.com",
    dbname="databricks_postgres",
    user="<service_principal_or_email>",
    password="<oauth_token>",  # from generate-database-credential
    sslmode="require",        # ALWAYS require SSL
)
```

**Security best practices:**
- Always use `sslmode="require"` for connections
- Use service principals (not personal tokens) for production
- Rotate credentials on a regular cadence (90 days recommended)
- Grant minimum required permissions on the online store

### Feature Views + Lakebase: What Can Be Materialized Online

Not all Feature View types support online materialization:

| Feature View Type | Offline Materialization | Online Materialization | Notes |
|---|---|---|---|
| `ColumnSelection` | ✅ | ✅ | Use `TableTrigger()` for online |
| `TumblingWindow` | ✅ | ✅ | Use `CronSchedule()` for both |
| `SlidingWindow` | ✅ | ✅ | Use `CronSchedule()` for both |
| `RollingWindow` (Sum/Avg/Count) | ❌ | ❌ | Not materializable (offline or online; only `Last` is supported online). Use `compute_features` or a `TumblingWindow` |

**Workaround for RollingWindow**: If you need rolling aggregations online, pre-compute them in a batch pipeline and store in a classic Feature Table, then `publish_table` to the online store.

### End-to-End Production Checklist

| Step | Action | Verified |
|---|---|---|
| 1 | Feature table has `enableChangeDataFeed = true` | ☐ |
| 2 | Online store created with appropriate CU sizing | ☐ |
| 3 | Autoscaling configured (min/max CU range ≤ 16) | ☐ |
| 4 | Features materialized with correct trigger (Cron/Table) | ☐ |
| 5 | FeatureSpec created bundling all needed features | ☐ |
| 6 | Feature Serving endpoint created and healthy | ☐ |
| 7 | Model logged with `fe.log_model()` for auto-lookup | ☐ |
| 8 | Online table sync mode matches latency SLO | ☐ |
| 9 | Credentials use service principal + SSL | ☐ |
| 10 | Monitoring/alerting on materialization failures | ☐ |

### Cost Optimization Tips

1. **Scale-to-zero** for dev/staging: `scale_to_zero_enabled=True` on Feature Serving endpoints
2. **Right-size CU**: Start small (CU_1), load test, then scale — each CU costs ~2 GB RAM worth of compute
3. **Triggered > Continuous** when possible: Continuous mode streams continuously; triggered syncs only when needed
4. **Share online stores**: Multiple Feature Serving endpoints can read from the same Lakebase online store
5. **Prune unused features**: Unmaterialized features don't cost online store resources
6. **Monitor utilization**: Track connection counts and query latency to avoid over-provisioning
