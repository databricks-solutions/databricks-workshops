-- Metric view over gold_sales_lines (single source, no joins, so Lakehouse//RT can query it).
-- Placeholders: {catalog}, {schema}. Query with: SELECT Channel, MEASURE(Revenue) FROM mv_lakeshore_sales GROUP BY Channel
CREATE OR REPLACE VIEW {catalog}.{schema}.mv_lakeshore_sales
WITH METRICS
LANGUAGE YAML
AS $$
version: 1.1
comment: "Lakeshore Outfitters sales at order-line grain. Cancelled orders are excluded upstream."
source: {catalog}.{schema}.gold_sales_lines
dimensions:
  - name: Order Date
    expr: order_date
  - name: Order Month
    expr: order_month
  - name: Channel
    expr: channel
  - name: Region
    expr: region
  - name: Segment
    expr: segment
  - name: Loyalty Tier
    expr: loyalty_tier
  - name: Category
    expr: category
  - name: Brand
    expr: brand
  - name: Store
    expr: store_name
measures:
  - name: Revenue
    expr: SUM(net_amount)
  - name: Units
    expr: SUM(quantity)
  - name: Orders
    expr: COUNT(DISTINCT order_id)
  - name: AOV
    expr: SUM(net_amount) / NULLIF(COUNT(DISTINCT order_id), 0)
  - name: Margin
    expr: SUM(net_amount) - SUM(cost_amount)
  - name: Margin %
    expr: (SUM(net_amount) - SUM(cost_amount)) / NULLIF(SUM(net_amount), 0)
$$
