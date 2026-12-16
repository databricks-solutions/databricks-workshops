-- =============================================================================================
-- Bootstrap tables that must exist BEFORE the first medallion pipeline run (run by the launch job).
-- Both are regular managed Delta tables; the pipeline reads them (bronze_app_events is not read by the
-- pipeline in v1; lb_app_orders feeds silver_app_orders). Placeholders: {catalog}, {schema}.
-- =============================================================================================

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.bronze_app_events (
  event_id STRING,
  event_ts TIMESTAMP,
  event_type STRING,
  customer_id STRING,
  product_id STRING,
  quantity INT,
  amount DOUBLE,
  source STRING
)
USING DELTA
COMMENT 'Zerobus target for Ops Console events. Regular Delta table owned by the launch job.';

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.lb_app_orders (
  order_id STRING,
  customer_id STRING,
  product_id STRING,
  store_id STRING,
  quantity INT,
  amount DECIMAL(12, 2),
  status STRING,
  created_at TIMESTAMP
)
USING DELTA
COMMENT 'Snapshot of Lakebase app_orders. Regular Delta table owned by the daily job.';
