-- =============================================================================================
-- Launchpad medallion pipeline · BRONZE (CONTRACTS 6.2)
-- Auto Loader over the landing volume with EXPLICIT contract schemas (no inference: BYOD folders may be empty and
-- optional fields may be all-null). Raw columns + _source_file, _ingested_at, _rescued_data (anything off-contract).
-- Pipeline configuration: landing_root = /Volumes/<catalog>/<schema>/landing
-- =============================================================================================

CREATE OR REFRESH STREAMING TABLE bronze_customers
COMMENT 'Raw customer CDC events from landing (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/customers/', format => 'json',
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'customer_id STRING, first_name STRING, last_name STRING, email STRING, phone STRING, street STRING, city STRING, state STRING, postal_code STRING, region STRING, segment STRING, loyalty_tier STRING, signup_ts TIMESTAMP, marketing_opt_in BOOLEAN, updated_at TIMESTAMP, op STRING',
  rescuedDataColumn => '_rescued_data');

CREATE OR REFRESH STREAMING TABLE bronze_products
COMMENT 'Raw product catalog snapshots and price updates (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/products/', format => 'csv', header => true,
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'product_id STRING, sku STRING, product_name STRING, category STRING, subcategory STRING, brand STRING, unit_price DOUBLE, unit_cost DOUBLE, launch_date DATE, is_active BOOLEAN, updated_at TIMESTAMP',
  rescuedDataColumn => '_rescued_data');

CREATE OR REFRESH STREAMING TABLE bronze_stores
COMMENT 'Raw store master snapshot (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/stores/', format => 'csv', header => true,
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'store_id STRING, store_name STRING, store_type STRING, city STRING, state STRING, region STRING, latitude DOUBLE, longitude DOUBLE, open_date DATE, updated_at TIMESTAMP',
  rescuedDataColumn => '_rescued_data');

CREATE OR REFRESH STREAMING TABLE bronze_orders
COMMENT 'Raw order CDC events: every status change re-emits the order (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/orders/', format => 'json',
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'order_id STRING, customer_id STRING, store_id STRING, channel STRING, order_ts TIMESTAMP, status STRING, payment_method STRING, currency STRING, shipping_amount DOUBLE, discount_amount DOUBLE, items ARRAY<STRUCT<line_no: INT, product_id: STRING, quantity: INT, unit_price: DOUBLE, discount_pct: DOUBLE>>, updated_at TIMESTAMP',
  rescuedDataColumn => '_rescued_data');

CREATE OR REFRESH STREAMING TABLE bronze_clickstream
COMMENT 'Raw clickstream events (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/clickstream/', format => 'json',
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'event_id STRING, session_id STRING, customer_id STRING, event_ts TIMESTAMP, event_type STRING, page STRING, product_id STRING, search_term STRING, device STRING, channel STRING, referrer STRING, order_id STRING',
  rescuedDataColumn => '_rescued_data');

CREATE OR REFRESH STREAMING TABLE bronze_tickets
COMMENT 'Raw support tickets (Auto Loader).'
AS SELECT *, _metadata.file_path AS _source_file, current_timestamp() AS _ingested_at
FROM STREAM read_files(
  '${landing_root}/tickets/', format => 'json',
  
  -- explicit contract schema (CONTRACTS §6.1): empty folders and all-null fields still work
  schema => 'ticket_id STRING, customer_id STRING, order_id STRING, created_ts TIMESTAMP, channel STRING, priority STRING, subject STRING, body STRING, label_category STRING, label_sentiment STRING',
  rescuedDataColumn => '_rescued_data');
