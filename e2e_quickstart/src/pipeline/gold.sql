-- =============================================================================================
-- Launchpad medallion pipeline · GOLD (CONTRACTS 6.2): materialized views.
-- gold_sales_lines is the single source of the metric view mv_lakeshore_sales (RT-compatible: no joins there).
-- =============================================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_sales_lines
COMMENT 'Denormalised sales lines (non-cancelled orders). Source of mv_lakeshore_sales.'
CLUSTER BY (order_id)
AS SELECT
  i.order_id,
  i.line_no,
  i.order_date,
  CAST(date_trunc('MONTH', i.order_date) AS DATE) AS order_month,
  i.channel,
  coalesce(c.region, 'Unknown') AS region,
  coalesce(c.segment, 'Unknown') AS segment,
  coalesce(c.loyalty_tier, 'none') AS loyalty_tier,
  p.category,
  p.subcategory,
  p.brand,
  i.product_id,
  p.product_name,
  i.store_id,
  coalesce(s.store_name, 'Online') AS store_name,
  i.quantity,
  i.line_amount AS net_amount,
  i.quantity * p.unit_cost AS cost_amount,
  i.status
FROM silver_order_items i
LEFT JOIN silver_customers c ON i.customer_id = c.customer_id
LEFT JOIN silver_products p ON i.product_id = p.product_id
LEFT JOIN silver_stores s ON i.store_id = s.store_id
WHERE i.status <> 'cancelled';

CREATE OR REFRESH MATERIALIZED VIEW gold_daily_sales
COMMENT 'Daily sales by channel, region and category.'
AS SELECT
  order_date, channel, region, category,
  count(DISTINCT order_id) AS orders,
  sum(quantity) AS units,
  sum(net_amount) AS net_revenue,
  sum(cost_amount) AS cogs,
  sum(net_amount) - sum(cost_amount) AS gross_margin
FROM gold_sales_lines
GROUP BY order_date, channel, region, category;

CREATE OR REFRESH MATERIALIZED VIEW gold_customer_360
COMMENT 'One row per customer: value, recency, support and engagement. No raw PII (email masked).'
CLUSTER BY (customer_id)
AS
WITH orders AS (
  SELECT customer_id,
         count(order_id) AS orders_count,
         sum(net_amount) AS lifetime_value,
         avg(net_amount) AS avg_order_value,
         min(order_date) AS first_order_date,
         max(order_date) AS last_order_date,
         sum(CASE WHEN status = 'returned' THEN 1 ELSE 0 END) AS returns_count
  FROM silver_orders
  WHERE status <> 'cancelled' AND customer_id IS NOT NULL
  GROUP BY customer_id
),
tickets AS (
  SELECT customer_id,
         count(*) AS tickets_count,
         sum(CASE WHEN ai_sentiment = 'negative' AND created_date >= date_sub(current_date(), 90) THEN 1 ELSE 0 END) AS negative_tickets_90d,
         max_by(ai_sentiment, created_ts) AS last_ticket_sentiment
  FROM silver_tickets
  WHERE customer_id IS NOT NULL
  GROUP BY customer_id
),
sessions AS (
  SELECT customer_id, count(DISTINCT session_id) AS sessions_30d
  FROM silver_clickstream
  WHERE customer_id IS NOT NULL AND event_date >= date_sub(current_date(), 30)
  GROUP BY customer_id
),
fav AS (
  SELECT customer_id, max_by(category, n) AS favorite_category
  FROM (SELECT o.customer_id, g.category, count(*) AS n
        FROM silver_orders o JOIN gold_sales_lines g ON o.order_id = g.order_id
        WHERE o.customer_id IS NOT NULL
        GROUP BY o.customer_id, g.category)
  GROUP BY customer_id
)
SELECT
  c.customer_id,
  concat_ws(' ', c.first_name, c.last_name) AS full_name,
  CASE WHEN c.email RLIKE '@' THEN concat(left(c.email, 2), '***@', split_part(c.email, '@', 2)) END AS email_masked,
  c.city, c.state, c.region, c.segment, c.loyalty_tier, c.signup_date,
  coalesce(o.orders_count, 0) AS orders_count,
  coalesce(o.lifetime_value, 0) AS lifetime_value,
  o.avg_order_value,
  o.first_order_date,
  o.last_order_date,
  datediff(current_date(), o.last_order_date) AS days_since_last_order,
  coalesce(o.returns_count, 0) AS returns_count,
  coalesce(t.tickets_count, 0) AS tickets_count,
  coalesce(t.negative_tickets_90d, 0) AS negative_tickets_90d,
  t.last_ticket_sentiment,
  coalesce(s.sessions_30d, 0) AS sessions_30d,
  f.favorite_category,
  CASE
    WHEN coalesce(datediff(current_date(), o.last_order_date), 9999) > 60 OR coalesce(t.negative_tickets_90d, 0) >= 2 THEN 'high'
    WHEN coalesce(datediff(current_date(), o.last_order_date), 9999) > 30 THEN 'medium'
    ELSE 'low'
  END AS churn_risk,
  current_timestamp() AS refreshed_at
FROM silver_customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id
LEFT JOIN tickets t ON c.customer_id = t.customer_id
LEFT JOIN sessions s ON c.customer_id = s.customer_id
LEFT JOIN fav f ON c.customer_id = f.customer_id;

CREATE OR REFRESH MATERIALIZED VIEW gold_product_performance
COMMENT 'Per-product 30-day demand, funnel and 90-day return rate.'
AS
WITH sales30 AS (
  SELECT product_id,
         any_value(product_name) AS product_name, any_value(category) AS category, any_value(brand) AS brand,
         sum(CASE WHEN order_date >= date_sub(current_date(), 30) THEN quantity ELSE 0 END) AS units_30d,
         sum(CASE WHEN order_date >= date_sub(current_date(), 30) THEN net_amount ELSE 0 END) AS revenue_30d,
         count(DISTINCT CASE WHEN order_date >= date_sub(current_date(), 30) THEN order_id END) AS purchases_30d
  FROM gold_sales_lines
  GROUP BY product_id
),
ret90 AS (
  SELECT product_id,
         sum(CASE WHEN status = 'returned' THEN quantity ELSE 0 END) * 1.0 / nullif(sum(quantity), 0) AS return_rate_90d
  FROM gold_sales_lines
  WHERE order_date >= date_sub(current_date(), 90)
  GROUP BY product_id
),
views AS (
  SELECT product_id,
         sum(CASE WHEN event_type = 'product_view' THEN 1 ELSE 0 END) AS views_30d,
         sum(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS add_to_cart_30d
  FROM silver_clickstream
  WHERE product_id IS NOT NULL AND event_date >= date_sub(current_date(), 30)
  GROUP BY product_id
)
SELECT
  p.product_id,
  p.product_name,
  p.category,
  p.brand,
  p.unit_price,
  coalesce(s.units_30d, 0) AS units_30d,
  coalesce(s.revenue_30d, 0) AS revenue_30d,
  coalesce(v.views_30d, 0) AS views_30d,
  coalesce(v.add_to_cart_30d, 0) AS add_to_cart_30d,
  coalesce(s.purchases_30d, 0) AS purchases_30d,
  coalesce(s.purchases_30d, 0) * 1.0 / nullif(v.views_30d, 0) AS view_to_purchase_rate,
  r.return_rate_90d
FROM silver_products p
LEFT JOIN sales30 s ON p.product_id = s.product_id
LEFT JOIN ret90 r ON p.product_id = r.product_id
LEFT JOIN views v ON p.product_id = v.product_id;

CREATE OR REFRESH MATERIALIZED VIEW gold_funnel_daily
COMMENT 'Session-level funnel by day, channel and device.'
AS SELECT
  event_date, channel, device,
  count(DISTINCT session_id) AS sessions,
  count(DISTINCT CASE WHEN event_type = 'product_view' THEN session_id END) AS product_views,
  count(DISTINCT CASE WHEN event_type = 'add_to_cart' THEN session_id END) AS add_to_carts,
  count(DISTINCT CASE WHEN event_type = 'checkout_start' THEN session_id END) AS checkouts,
  count(DISTINCT CASE WHEN event_type = 'purchase' THEN session_id END) AS purchases,
  count(DISTINCT CASE WHEN event_type = 'add_to_cart' THEN session_id END) * 1.0 / nullif(count(DISTINCT session_id), 0) AS cart_rate,
  count(DISTINCT CASE WHEN event_type = 'checkout_start' THEN session_id END) * 1.0 / nullif(count(DISTINCT session_id), 0) AS checkout_rate,
  count(DISTINCT CASE WHEN event_type = 'purchase' THEN session_id END) * 1.0 / nullif(count(DISTINCT session_id), 0) AS purchase_rate
FROM silver_clickstream
GROUP BY event_date, channel, device;

CREATE OR REFRESH MATERIALIZED VIEW gold_ticket_insights
COMMENT 'AI-classified ticket volumes and agreement with the labelled category.'
AS SELECT
  created_date, ai_category, ai_sentiment, channel, priority,
  count(*) AS tickets,
  avg(CASE WHEN ai_category = label_category THEN 1.0 WHEN ai_category IS NOT NULL THEN 0.0 END) AS label_category_match_rate
FROM silver_tickets
GROUP BY created_date, ai_category, ai_sentiment, channel, priority;

CREATE OR REFRESH MATERIALIZED VIEW gold_store_daily
COMMENT 'Daily orders and net revenue per store.'
AS SELECT
  o.order_date, o.store_id, coalesce(s.store_name, 'Online') AS store_name,
  coalesce(s.store_type, 'online') AS store_type, coalesce(s.region, 'Online') AS region,
  count(DISTINCT o.order_id) AS orders,
  sum(o.net_amount) AS net_revenue
FROM silver_orders o
LEFT JOIN silver_stores s ON o.store_id = s.store_id
WHERE o.status <> 'cancelled'
GROUP BY o.order_date, o.store_id, s.store_name, s.store_type, s.region;
