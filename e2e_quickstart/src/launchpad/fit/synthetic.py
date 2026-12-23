"""Curated synthetic archetype suite over the demo tables (docs/CONTRACTS.md §6.2).

Every archetype is a function of (catalog, schema, rng-chosen keys). Keys are drawn from samples taken at the start
of the run and re-drawn for every repetition, so result caching cannot flatter either engine.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Archetype:
    name: str  # e.g. "point_customer_360"
    category: str  # point_lookup | selective_filter | dashboard_tile | metric_view | medium_join | large_scan | heavy_shuffle | heavy_window
    description: str
    build: Callable[[str, dict], str]  # (fqn_prefix, keys) -> SQL (without the nocache marker)
    keys: tuple[str, ...] = ()  # which sample keys it needs: customer_id, order_id, session_id, category


def _t(prefix: str, name: str) -> str:
    return f"{prefix}.{name}"


def build_suite(prefix: str) -> list[Archetype]:
    """`prefix` is `catalog.schema` (already validated identifiers)."""
    return [
        Archetype(
            "point_customer_360", "point_lookup", "Customer 360 by id",
            lambda pre, k: f"SELECT * FROM {_t(pre, 'gold_customer_360')} WHERE customer_id = '{k['customer_id']}'",
            ("customer_id",),
        ),
        Archetype(
            "point_order_by_id", "point_lookup", "Order header by id",
            lambda pre, k: f"SELECT * FROM {_t(pre, 'silver_orders')} WHERE order_id = '{k['order_id']}'",
            ("order_id",),
        ),
        Archetype(
            "selective_customer_orders_90d", "selective_filter", "A customer's orders, last 90 days",
            lambda pre, k: (
                f"SELECT order_id, order_ts, status, net_amount FROM {_t(pre, 'silver_orders')} "
                f"WHERE customer_id = '{k['customer_id']}' AND order_date >= date_sub(current_date(), 90) "
                "ORDER BY order_ts DESC"
            ),
            ("customer_id",),
        ),
        Archetype(
            "selective_session_events", "selective_filter", "One session's clickstream events",
            lambda pre, k: (
                f"SELECT event_ts, event_type, page, product_id FROM {_t(pre, 'silver_clickstream')} "
                f"WHERE session_id = '{k['session_id']}' ORDER BY event_ts"
            ),
            ("session_id",),
        ),
        Archetype(
            "dash_daily_sales_channel_30d", "dashboard_tile", "Daily net revenue by channel, 30 days",
            lambda pre, k: (
                f"SELECT order_date, channel, sum(net_revenue) AS net_revenue FROM {_t(pre, 'gold_daily_sales')} "
                "WHERE order_date >= date_sub(current_date(), 30) GROUP BY order_date, channel"
            ),
        ),
        Archetype(
            "dash_top10_products_category", "dashboard_tile", "Top-10 products in a category (30 days)",
            lambda pre, k: (
                f"SELECT product_name, revenue_30d FROM {_t(pre, 'gold_product_performance')} "
                f"WHERE category = '{k['category']}' ORDER BY revenue_30d DESC LIMIT 10"
            ),
            ("category",),
        ),
        Archetype(
            "dash_funnel_7d", "dashboard_tile", "7-day funnel by channel",
            lambda pre, k: (
                "SELECT channel, sum(sessions) AS sessions, sum(product_views) AS product_views, "
                "sum(add_to_carts) AS add_to_carts, sum(checkouts) AS checkouts, sum(purchases) AS purchases "
                f"FROM {_t(pre, 'gold_funnel_daily')} WHERE event_date >= date_sub(current_date(), 7) GROUP BY channel"
            ),
        ),
        Archetype(
            "metric_view_revenue_by_region", "metric_view", "MEASURE() query over the metric view",
            lambda pre, k: (
                "SELECT region, MEASURE(Revenue) AS revenue, MEASURE(Orders) AS orders "
                f"FROM {_t(pre, 'mv_lakeshore_sales')} GROUP BY region"
            ),
        ),
        Archetype(
            "medium_join_top_brands", "medium_join", "Medium join + top-N: revenue by brand, 30 days",
            lambda pre, k: (
                "SELECT p.category, p.brand, sum(i.line_amount) AS revenue "
                f"FROM {_t(pre, 'silver_order_items')} i JOIN {_t(pre, 'silver_products')} p "
                "ON i.product_id = p.product_id WHERE i.order_date >= date_sub(current_date(), 30) "
                "GROUP BY p.category, p.brand ORDER BY revenue DESC LIMIT 10"
            ),
        ),
        Archetype(
            "large_scan_monthly_revenue_category", "large_scan", "Monthly revenue by category, all order lines",
            lambda pre, k: (
                "SELECT date_trunc('MONTH', order_date) AS month, category, sum(net_amount) AS revenue "
                f"FROM {_t(pre, 'gold_sales_lines')} GROUP BY 1, 2"
            ),
        ),
        Archetype(
            "large_scan_daily_distinct_sessions", "large_scan", "Daily distinct sessions over all clickstream",
            lambda pre, k: (
                "SELECT event_date, count(DISTINCT session_id) AS sessions "
                f"FROM {_t(pre, 'silver_clickstream')} GROUP BY event_date"
            ),
        ),
        Archetype(
            "heavy_shuffle_attribution", "heavy_shuffle",
            "Clickstream x orders x order items x products attribution",
            lambda pre, k: (
                "SELECT p.category, c.channel, c.referrer, count(DISTINCT o.order_id) AS orders, "
                "sum(i.line_amount) AS revenue "
                f"FROM {_t(pre, 'silver_clickstream')} c JOIN {_t(pre, 'silver_orders')} o "
                "ON c.order_id = o.order_id "
                f"JOIN {_t(pre, 'silver_order_items')} i ON o.order_id = i.order_id "
                f"JOIN {_t(pre, 'silver_products')} p ON i.product_id = p.product_id "
                "GROUP BY p.category, c.channel, c.referrer"
            ),
        ),
        Archetype(
            "heavy_window_running_ltv", "heavy_window", "Running lifetime value per customer (window)",
            lambda pre, k: (
                "SELECT customer_id, max(running_ltv) AS ltv FROM ("
                "SELECT customer_id, sum(net_amount) OVER (PARTITION BY customer_id ORDER BY order_ts "
                "ROWS UNBOUNDED PRECEDING) AS running_ltv "
                f"FROM {_t(pre, 'silver_orders')} WHERE status <> 'cancelled') x GROUP BY customer_id"
            ),
        ),
    ]


SAMPLE_SQL = {
    "customer_id": "SELECT customer_id FROM {p}.gold_customer_360 LIMIT 2000",
    "order_id": "SELECT order_id FROM {p}.silver_orders LIMIT 2000",
    "session_id": "SELECT DISTINCT session_id FROM {p}.silver_clickstream LIMIT 2000",
    "category": "SELECT DISTINCT category FROM {p}.gold_product_performance",
}


def draw_keys(samples: dict[str, list[str]], rng: random.Random, needed: tuple[str, ...]) -> dict:
    return {k: rng.choice(samples[k]) for k in needed}


def sample_keys(prefix: str, run_sql: Callable[[str], list[list]]) -> dict[str, list[str]]:
    """Pull key samples through `run_sql(sql) -> rows` (warehouse-agnostic)."""
    out: dict[str, list[str]] = {}
    for name, template in SAMPLE_SQL.items():
        rows = run_sql(template.format(p=prefix))
        vals = [str(r[0]) for r in rows if r and r[0] is not None]
        if not vals:
            raise RuntimeError(f"no sample values for {name} in {prefix}; are the demo tables populated?")
        out[name] = vals
    return out
