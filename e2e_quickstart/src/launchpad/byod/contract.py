"""The Quickstart landing-file contract (docs/CONTRACTS.md §6.1) as data, for BYOD mapping and validation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    name: str
    type: str  # Spark SQL type used for try_cast checks
    required: bool = False  # must be mapped (no default)
    default: str = "NULL"  # SQL expression used when not mapped
    allowed: tuple[str, ...] = ()  # allowed values (WARN when violated)
    pii: bool = False


@dataclass(frozen=True)
class Entity:
    name: str
    required: bool
    keys: tuple[str, ...]
    time_column: str | None  # used to slice facts into daily landing folders
    columns: tuple[Column, ...] = field(default_factory=tuple)

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


REGIONS = ("West", "Mountain", "Midwest", "South", "Northeast")
CATEGORIES = ("Camping", "Hiking", "Climbing", "Water Sports", "Winter Sports", "Cycling", "Apparel", "Footwear",
              "Accessories")

ENTITIES: dict[str, Entity] = {
    "customers": Entity("customers", True, ("customer_id",), "updated_at", (
        Column("customer_id", "STRING", required=True),
        Column("first_name", "STRING", pii=True),
        Column("last_name", "STRING", pii=True),
        Column("email", "STRING", pii=True),
        Column("phone", "STRING", pii=True),
        Column("street", "STRING", pii=True),
        Column("city", "STRING"),
        Column("state", "STRING"),
        Column("postal_code", "STRING"),
        Column("region", "STRING", default="'Unknown'", allowed=REGIONS + ("Unknown",)),
        Column("segment", "STRING", default="'Unknown'"),
        Column("loyalty_tier", "STRING", default="'none'", allowed=("none", "silver", "gold", "platinum")),
        Column("signup_ts", "TIMESTAMP"),
        Column("marketing_opt_in", "BOOLEAN", default="false"),
        Column("updated_at", "TIMESTAMP", default="current_timestamp()"),
        Column("op", "STRING", default="'UPSERT'", allowed=("UPSERT", "DELETE")),
    )),
    "products": Entity("products", True, ("product_id",), None, (
        Column("product_id", "STRING", required=True),
        Column("sku", "STRING"),
        Column("product_name", "STRING", required=True),
        Column("category", "STRING", default="'Accessories'"),
        Column("subcategory", "STRING"),
        Column("brand", "STRING", default="'Unknown'"),
        Column("unit_price", "DOUBLE", required=True),
        Column("unit_cost", "DOUBLE"),
        Column("launch_date", "DATE"),
        Column("is_active", "BOOLEAN", default="true"),
        Column("updated_at", "TIMESTAMP", default="current_timestamp()"),
    )),
    "stores": Entity("stores", False, ("store_id",), None, (
        Column("store_id", "STRING", required=True),
        Column("store_name", "STRING", required=True),
        Column("store_type", "STRING", default="'standard'", allowed=("flagship", "standard", "outlet", "online")),
        Column("city", "STRING"),
        Column("state", "STRING"),
        Column("region", "STRING", default="'Unknown'"),
        Column("latitude", "DOUBLE"),
        Column("longitude", "DOUBLE"),
        Column("open_date", "DATE"),
        Column("updated_at", "TIMESTAMP", default="current_timestamp()"),
    )),
    "orders": Entity("orders", True, ("order_id",), "order_ts", (
        Column("order_id", "STRING", required=True),
        Column("customer_id", "STRING", required=True),
        Column("store_id", "STRING", default="'S000'"),
        Column("channel", "STRING", default="'web'", allowed=("web", "app", "store")),
        Column("order_ts", "TIMESTAMP", required=True),
        Column("status", "STRING", default="'delivered'",
               allowed=("placed", "shipped", "delivered", "returned", "cancelled")),
        Column("payment_method", "STRING", default="'card'"),
        Column("currency", "STRING", default="'USD'"),
        Column("shipping_amount", "DOUBLE", default="0.0"),
        Column("discount_amount", "DOUBLE", default="0.0"),
        Column("updated_at", "TIMESTAMP", default="order_ts"),
    )),
    "order_items": Entity("order_items", True, ("order_id", "line_no"), None, (
        Column("order_id", "STRING", required=True),
        Column("line_no", "INT", required=True),
        Column("product_id", "STRING", required=True),
        Column("quantity", "INT", required=True),
        Column("unit_price", "DOUBLE", required=True),
        Column("discount_pct", "DOUBLE", default="0.0"),
    )),
    "clickstream": Entity("clickstream", False, ("event_id",), "event_ts", (
        Column("event_id", "STRING", required=True),
        Column("session_id", "STRING", required=True),
        Column("customer_id", "STRING"),
        Column("event_ts", "TIMESTAMP", required=True),
        Column("event_type", "STRING", required=True,
               allowed=("page_view", "search", "product_view", "add_to_cart", "checkout_start", "purchase")),
        Column("page", "STRING"),
        Column("product_id", "STRING"),
        Column("search_term", "STRING"),
        Column("device", "STRING", default="'desktop'", allowed=("mobile", "desktop", "tablet")),
        Column("channel", "STRING", default="'web'", allowed=("web", "app")),
        Column("referrer", "STRING", default="'direct'"),
        Column("order_id", "STRING"),
    )),
    "tickets": Entity("tickets", False, ("ticket_id",), "created_ts", (
        Column("ticket_id", "STRING", required=True),
        Column("customer_id", "STRING"),
        Column("order_id", "STRING"),
        Column("created_ts", "TIMESTAMP", required=True),
        Column("channel", "STRING", default="'email'"),
        Column("priority", "STRING", default="'medium'"),
        Column("subject", "STRING", default="''"),
        Column("body", "STRING", required=True),
        Column("label_category", "STRING"),
        Column("label_sentiment", "STRING"),
    )),
}

# Facts are windowed (window_days) and capped per day (max_rows_per_day); dimensions are exported whole, because
# orders/lines/tickets must be able to reference customers and products that haven't changed recently.
FACT_ENTITIES = ("orders", "order_items", "clickstream", "tickets")

# landing entity → BYOD entities that feed it (orders are written with their items nested)
LANDING_SOURCES = {
    "customers": ("customers",),
    "products": ("products",),
    "stores": ("stores",),
    "orders": ("orders", "order_items"),
    "clickstream": ("clickstream",),
    "tickets": ("tickets",),
}

# referential checks: (child entity, child column, parent entity, parent column, warn_below, fail_below)
REFERENCES = (
    ("orders", "customer_id", "customers", "customer_id", 0.90, 0.50),
    ("order_items", "order_id", "orders", "order_id", 0.95, 0.70),
    ("order_items", "product_id", "products", "product_id", 0.90, 0.50),
    ("orders", "store_id", "stores", "store_id", 0.90, 0.50),
    ("tickets", "customer_id", "customers", "customer_id", 0.80, 0.30),
)
