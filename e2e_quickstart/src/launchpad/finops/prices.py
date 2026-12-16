"""List prices for the FinOps math (DEMO.md §5, docs/CONTRACTS.md §8).

Prices come from `system.billing.list_prices` (current row per SKU, `pricing.effective_list.default`) joined to
usage rows by exact `sku_name`, so region/cloud are handled by the SKU itself. Fallback constants (AWS us-east-1
Enterprise list, $/unit) are used only for SKUs missing from the price table; every fallback is counted so the
dashboard can show "unpriced" usage instead of silently pricing it at zero.
"""

from __future__ import annotations

# AWS us-east-1 Enterprise list prices, USD per unit (DBU unless noted). Used only when a SKU is not in list_prices.
FALLBACK_BY_PRODUCT = {
    "SQL": 0.70,
    "LAKEHOUSE_REAL_TIME": 0.70,
    "JOBS": 0.45,
    "DLT": 0.45,
    "APPS": 0.95,
    "INTERACTIVE": 0.95,
    "LAKEBASE": 0.52,
    "MODEL_SERVING": 0.07,
    "AI_GATEWAY": 0.07,
    "AI_FUNCTIONS": 0.07,
    "VECTOR_SEARCH": 0.45,
    "GENIE": 0.70,
    "PREDICTIVE_OPTIMIZATION": 0.45,
    "DEFAULT_STORAGE": 0.023,
    "NETWORKING": 0.0,
}
FALLBACK_STORAGE_DSU = 0.023  # $/DSU (storage SKUs are priced per DSU, not per DBU)
FALLBACK_UNKNOWN = 0.0  # unknown product: counted as unpriced, never guessed higher


def fallback_price(billing_origin_product: str | None, sku_name: str | None) -> float:
    sku = (sku_name or "").upper()
    if "FREE" in sku:
        return 0.0
    if "STORAGE" in sku:
        return FALLBACK_STORAGE_DSU
    return FALLBACK_BY_PRODUCT.get((billing_origin_product or "").upper(), FALLBACK_UNKNOWN)


def cloud_of_workspace_sql(workspace_id_literal: str) -> str:
    """SQL scalar subquery: the cloud this workspace bills under (AWS/AZURE/GCP)."""
    return (
        "(SELECT max(cloud) FROM system.billing.usage "
        f"WHERE workspace_id = {workspace_id_literal})"
    )


def price_cte_sql(workspace_id_literal: str) -> str:
    """CTE `prices(sku_name, unit_price)` with current list prices for this workspace's cloud, USD."""
    return (
        "prices AS (\n"
        "  SELECT sku_name, max(pricing.effective_list.default) AS unit_price\n"
        "  FROM system.billing.list_prices\n"
        "  WHERE price_end_time IS NULL AND currency_code = 'USD'\n"
        f"    AND cloud = {cloud_of_workspace_sql(workspace_id_literal)}\n"
        "  GROUP BY sku_name\n"
        ")"
    )


def unit_price_sql(alias: str = "p", product_col: str = "u.billing_origin_product", sku_col: str = "u.sku_name") -> str:
    """SQL expression: list price for the row's SKU, else the product fallback. Use with price_cte_sql().

    The fallback CASE is generated from the same constants as fallback_price(), so the two cannot drift.
    """
    prod_whens = " ".join(
        f"WHEN upper({product_col}) = '{prod}' THEN {price}"
        for prod, price in FALLBACK_BY_PRODUCT.items()
        if price
    )
    fb = (
        f"CASE WHEN upper({sku_col}) LIKE '%FREE%' THEN 0.0 "
        f"WHEN upper({sku_col}) LIKE '%STORAGE%' THEN {FALLBACK_STORAGE_DSU} "
        f"{prod_whens} ELSE {FALLBACK_UNKNOWN} END"
    )
    return f"coalesce({alias}.unit_price, {fb})"
