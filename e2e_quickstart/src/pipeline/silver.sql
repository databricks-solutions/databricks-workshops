-- =============================================================================================
-- Launchpad medallion pipeline · SILVER (CONTRACTS 6.2)
-- AUTO CDC (SCD1) for customers / products / stores / orders / order items; expectations per table.
-- silver_tickets is enriched once per ticket with AI Functions (last ${ai_backfill_days} days only).
-- =============================================================================================

-- ---- customers -----------------------------------------------------------------------------
CREATE TEMPORARY VIEW v_customers_clean (
  CONSTRAINT valid_customer_id EXPECT (customer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT valid_email EXPECT (is_valid_email)
)
AS SELECT
  customer_id, first_name, last_name,
  concat_ws(' ', first_name, last_name) AS full_name,
  email, phone, street, city, state, postal_code, region, segment, loyalty_tier,
  CAST(signup_ts AS DATE) AS signup_date,
  coalesce(email RLIKE '^[^@ ]+@[^@ ]+\\.[A-Za-z]{2,}$', false) AS is_valid_email,
  marketing_opt_in,
  updated_at,
  op
FROM STREAM bronze_customers;

-- PII column masks are part of the table definition (functions created by bootstrap: src/sql/governance/pii_masks.sql).
-- Readers outside the account group launchpad_pii_readers see masked values; gold tables materialize masked values.
CREATE OR REFRESH STREAMING TABLE silver_customers (
  customer_id STRING,
  first_name STRING,
  last_name STRING,
  full_name STRING,
  email STRING MASK ${pii_mask_schema}.mask_email,
  phone STRING MASK ${pii_mask_schema}.mask_phone,
  street STRING MASK ${pii_mask_schema}.mask_street,
  city STRING,
  state STRING,
  postal_code STRING,
  region STRING,
  segment STRING,
  loyalty_tier STRING,
  signup_date DATE,
  is_valid_email BOOLEAN,
  marketing_opt_in BOOLEAN,
  updated_at TIMESTAMP
)
COMMENT 'Customers, SCD1 from CDC events. Raw PII (email, phone, street) is masked for non-members of launchpad_pii_readers.';

CREATE FLOW silver_customers_cdc AS AUTO CDC INTO silver_customers
FROM STREAM v_customers_clean
KEYS (customer_id)
APPLY AS DELETE WHEN op = 'DELETE'
SEQUENCE BY updated_at
COLUMNS * EXCEPT (op)
STORED AS SCD TYPE 1;

-- ---- products & stores ---------------------------------------------------------------------
CREATE OR REFRESH STREAMING TABLE silver_products (
  CONSTRAINT valid_product EXPECT (product_id IS NOT NULL) ON VIOLATION DROP ROW
)
COMMENT 'Product catalog, SCD1 on product_id by updated_at.';

CREATE FLOW silver_products_cdc AS AUTO CDC INTO silver_products
FROM STREAM bronze_products
KEYS (product_id)
SEQUENCE BY updated_at
COLUMNS * EXCEPT (_rescued_data, _source_file, _ingested_at)
STORED AS SCD TYPE 1;

CREATE OR REFRESH STREAMING TABLE silver_stores (
  CONSTRAINT valid_store EXPECT (store_id IS NOT NULL) ON VIOLATION DROP ROW
)
COMMENT 'Store master, SCD1 on store_id by updated_at.';

CREATE FLOW silver_stores_cdc AS AUTO CDC INTO silver_stores
FROM STREAM bronze_stores
KEYS (store_id)
SEQUENCE BY updated_at
COLUMNS * EXCEPT (_rescued_data, _source_file, _ingested_at)
STORED AS SCD TYPE 1;

-- ---- orders --------------------------------------------------------------------------------
CREATE TEMPORARY VIEW v_orders_clean (
  CONSTRAINT valid_order_id EXPECT (order_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_customer EXPECT (customer_id IS NOT NULL) ON VIOLATION DROP ROW
)
AS SELECT
  order_id, customer_id, store_id, channel,
  order_ts,
  CAST(order_ts AS DATE) AS order_date,
  status, payment_method,
  shipping_amount, discount_amount,
  size(items) AS item_count,
  aggregate(items, 0, (acc, x) -> acc + greatest(x.quantity, 0)) AS units,
  aggregate(items, CAST(0 AS DOUBLE), (acc, x) -> acc + greatest(x.quantity, 0) * x.unit_price) AS gross_amount,
  aggregate(items, CAST(0 AS DOUBLE), (acc, x) -> acc + greatest(x.quantity, 0) * x.unit_price * (1 - x.discount_pct)) AS net_amount,
  updated_at,
  items
FROM STREAM bronze_orders;

CREATE OR REFRESH STREAMING TABLE silver_orders
COMMENT 'Orders, SCD1 on order_id by updated_at (latest status).'
CLUSTER BY AUTO;

CREATE FLOW silver_orders_cdc AS AUTO CDC INTO silver_orders
FROM STREAM v_orders_clean
KEYS (order_id)
SEQUENCE BY updated_at
COLUMNS * EXCEPT (items)
STORED AS SCD TYPE 1;

CREATE TEMPORARY VIEW v_order_items_clean (
  CONSTRAINT positive_quantity EXPECT (quantity > 0) ON VIOLATION DROP ROW,
  CONSTRAINT valid_product_ref EXPECT (product_id IS NOT NULL) ON VIOLATION DROP ROW
)
AS SELECT
  o.order_id, i.line_no, i.product_id, i.quantity, i.unit_price, i.discount_pct,
  i.quantity * i.unit_price * (1 - i.discount_pct) AS line_amount,
  o.order_ts, CAST(o.order_ts AS DATE) AS order_date,
  o.channel, o.store_id, o.customer_id, o.status, o.updated_at
FROM STREAM v_orders_clean o
LATERAL VIEW explode(o.items) t AS i;

CREATE OR REFRESH STREAMING TABLE silver_order_items
COMMENT 'Order lines (order_id, line_no), SCD1 by updated_at.'
CLUSTER BY AUTO;

CREATE FLOW silver_order_items_cdc AS AUTO CDC INTO silver_order_items
FROM STREAM v_order_items_clean
KEYS (order_id, line_no)
SEQUENCE BY updated_at
STORED AS SCD TYPE 1;

-- ---- clickstream (append-only) -----------------------------------------------------------
CREATE OR REFRESH STREAMING TABLE silver_clickstream (
  CONSTRAINT valid_event EXPECT (event_id IS NOT NULL AND event_ts IS NOT NULL) ON VIOLATION DROP ROW
)
COMMENT 'Typed clickstream events.'
CLUSTER BY AUTO
AS SELECT
  event_id, session_id, customer_id, event_ts,
  CAST(event_ts AS DATE) AS event_date,
  event_type, page, product_id, search_term, device, channel, referrer, order_id
FROM STREAM bronze_clickstream;

-- ---- tickets: AI Functions, each ticket enriched once (streaming = append, never re-run) ---
CREATE OR REFRESH STREAMING TABLE silver_tickets (
  CONSTRAINT valid_ticket EXPECT (ticket_id IS NOT NULL AND body IS NOT NULL) ON VIOLATION DROP ROW
)
COMMENT 'Support tickets with AI sentiment and category (ai_* NULL for tickets older than ai_backfill_days).'
CLUSTER BY AUTO
AS SELECT
  ticket_id, customer_id, order_id, created_ts,
  CAST(created_ts AS DATE) AS created_date,
  channel, priority, subject, body, label_category, label_sentiment,
  -- ONE ai_analyze_sentiment call per ticket ('mixed' is folded into 'neutral'); calling it in both the WHEN and the
  -- ELSE branch would double the model calls, because AI functions are non-deterministic and aren't de-duplicated.
  CASE WHEN CAST(created_ts AS DATE) >= date_sub(current_date(), ${ai_backfill_days})
       THEN regexp_replace(lower(ai_analyze_sentiment(body)), '^mixed$', 'neutral')
  END AS ai_sentiment,
  CASE WHEN CAST(created_ts AS DATE) >= date_sub(current_date(), ${ai_backfill_days})
       THEN ai_classify(body, ARRAY('shipping', 'returns', 'product_quality', 'sizing', 'billing', 'account', 'other'))
  END AS ai_category
FROM STREAM bronze_tickets;

-- ---- app orders (regular Delta table owned by the daily job; batch read) -------------------
CREATE OR REFRESH MATERIALIZED VIEW silver_app_orders
COMMENT 'Orders placed in the Ops Console app (snapshot of Lakebase app_orders via lb_app_orders).'
AS SELECT order_id, customer_id, product_id, store_id, quantity, amount, status, created_at
FROM lb_app_orders;
