# Databricks notebook source
# MAGIC %md
# MAGIC # M16a · Train, register and serve a model (MLflow + Unity Catalog + Model Serving)
# MAGIC Predicts whether a Lakeshore customer will **buy again in the next 30 days**, using an honest time split
# MAGIC (features as of 30 days before the latest order date, label = purchase in the following 30 days).
# MAGIC Tracks the run in MLflow, registers the model in Unity Catalog, and serves it on a **scale-to-zero** CPU endpoint.
# MAGIC
# MAGIC **Cost & time box:** training < $1 on serverless; the endpoint costs ~$0.28/hour only while scaled up and is
# MAGIC registered with a **24-hour expiry** (evening cost guard / TEARDOWN delete it). Prices are list prices measured
# MAGIC in a test workspace (AWS us-east-1, Dec 2026); yours may differ.

# COMMAND ----------

%pip install -q "databricks-sdk==0.174.0" "mlflow>=2.20" "scikit-learn>=1.4"
dbutils.library.restartPython()

# COMMAND ----------


import os, sys, datetime as dt
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
REPO = os.path.dirname(os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb))
sys.path.insert(0, f"{REPO}/src")
from launchpad import api, state, log, naming
from launchpad.config import LaunchpadConfig
w = api.client()
me = api.current_user(w)
try:
    _cat = w.metastores.current().default_catalog_name or ""
except Exception:
    _cat = ""
dbutils.widgets.text("catalog", _cat, "Catalog")
dbutils.widgets.text("schema", naming.DEFAULT_SCHEMA, "Schema")
cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), schema=dbutils.widgets.get("schema"))
s = state.load(w, cfg.catalog, cfg.schema)
EXPIRES = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=24)).replace(microsecond=0).isoformat()
def register(rtype, rid, name, **extra):
    state.register(w, cfg.catalog, cfg.schema, rtype, rid, name, "mission:M16", extra)
    log.ok(f"registered {rtype} {rid} (TEARDOWN removes it)")

# COMMAND ----------

features_sql = f"""
WITH bounds AS (SELECT date_sub(max(order_date), 30) AS as_of FROM {cfg.table('silver_orders')}),
hist AS (
  SELECT o.customer_id, count(*) AS orders_before, sum(o.net_amount) AS revenue_before,
         datediff(max(b.as_of), max(o.order_date)) AS days_since_last, avg(o.net_amount) AS aov_before
  FROM {cfg.table('silver_orders')} o CROSS JOIN bounds b
  WHERE o.order_date <= b.as_of AND o.status <> 'cancelled' GROUP BY o.customer_id),
tix AS (
  SELECT t.customer_id, count(*) AS tickets_before, count_if(t.ai_sentiment = 'negative') AS negative_tickets_before
  FROM {cfg.table('silver_tickets')} t CROSS JOIN bounds b WHERE t.created_date <= b.as_of GROUP BY t.customer_id),
future AS (
  SELECT DISTINCT o.customer_id FROM {cfg.table('silver_orders')} o CROSS JOIN bounds b
  WHERE o.order_date > b.as_of AND o.order_date <= date_add(b.as_of, 30) AND o.status <> 'cancelled')
SELECT h.customer_id, h.orders_before, h.revenue_before, h.days_since_last, h.aov_before,
       coalesce(t.tickets_before, 0) AS tickets_before, coalesce(t.negative_tickets_before, 0) AS negative_tickets_before,
       CASE WHEN f.customer_id IS NOT NULL THEN 1 ELSE 0 END AS label
FROM hist h LEFT JOIN tix t USING (customer_id) LEFT JOIN future f USING (customer_id)"""
pdf = spark.sql(features_sql).toPandas()
FEATURES = ["orders_before", "revenue_before", "days_since_last", "aov_before", "tickets_before", "negative_tickets_before"]
log.ok(f"{len(pdf):,} customers · positive rate {pdf.label.mean():.1%}")

# COMMAND ----------

import mlflow
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

mlflow.set_registry_uri("databricks-uc")
exp_path = f"/Users/{me}/{naming.UI_FOLDER}/launchpad-repeat-buyer"
w.workspace.mkdirs(f"/Users/{me}/launchpad")
exp = mlflow.set_experiment(exp_path)
register("experiment", exp.experiment_id, exp_path)
model_name = cfg.table_plain("lakeshore_repeat_buyer")
X_train, X_test, y_train, y_test = train_test_split(pdf[FEATURES].astype(float), pdf.label, test_size=0.2, random_state=7)
with mlflow.start_run(run_name="repeat-buyer-hgb") as run:
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08).fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    mlflow.log_metric("test_auc", auc)
    info = mlflow.sklearn.log_model(model, name="model", input_example=X_test.head(3),
                                    signature=infer_signature(X_test, model.predict_proba(X_test)[:, 1]),
                                    registered_model_name=model_name)
register("registered_model", model_name, model_name)
version = info.registered_model_version
log.ok(f"test AUC {auc:.3f} · registered {model_name} v{version}")

# COMMAND ----------

import time
ep_name = "launchpad-repeat-buyer"
cfg_body = {"served_entities": [{"entity_name": model_name, "entity_version": str(version), "workload_size": "Small",
                                 "scale_to_zero_enabled": True}]}
if api.get_or_none(w, f"/api/2.0/serving-endpoints/{ep_name}"):
    api.call(w, "PUT", f"/api/2.0/serving-endpoints/{ep_name}/config", body=cfg_body)
else:
    api.call(w, "POST", "/api/2.0/serving-endpoints", body={"name": ep_name, "config": cfg_body,
             "tags": [{"key": k, "value": v} for k, v in cfg.tags("optional").items()]})
register("serving_endpoint", ep_name, ep_name, optional=True, expires_at=EXPIRES)
for _ in range(80):
    ep = api.call(w, "GET", f"/api/2.0/serving-endpoints/{ep_name}")
    ready = ep.get("state", {}).get("ready")
    log.info(f"ready={ready} config_update={ep.get('state', {}).get('config_update')}")
    if ready == "READY" and ep.get("state", {}).get("config_update") != "IN_PROGRESS":
        break
    time.sleep(30)
sample = X_test.head(3)
resp = api.call(w, "POST", f"/serving-endpoints/{ep_name}/invocations",
                body={"dataframe_split": {"columns": FEATURES, "data": sample.values.tolist()}})
print("predicted repeat-purchase probabilities:", resp)
