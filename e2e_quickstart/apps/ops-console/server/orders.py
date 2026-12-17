"""Live Orders: OLTP writes to Lakebase (app_orders + inventory) with an optional Zerobus event per order."""

from __future__ import annotations

import logging
import random
import threading
import time
import uuid
from decimal import Decimal
from typing import Any

from psycopg.rows import dict_row

from . import lakebase, mock, race, zerobus
from .config import settings
from .sqlwh import SqlError, execute
from .tasks import Task

log = logging.getLogger("launchpad.orders")

# One atomic statement = one transaction and one network round trip. The row lock taken by the UPDATE serializes
# concurrent orders for the same store/product, and `on_hand >= qty` is re-checked after the lock (no overselling).
ORDER_SQL = """WITH inv AS (
  UPDATE inventory
     SET on_hand = on_hand - %(qty)s, reserved = reserved + %(qty)s, updated_at = now()
   WHERE store_id = %(store)s AND product_id = %(product)s AND on_hand >= %(qty)s
  RETURNING on_hand, reserved
), ord AS (
  INSERT INTO app_orders
    (order_id, customer_id, product_id, store_id, quantity, amount, status, created_at)
  SELECT %(id)s, %(customer)s, %(product)s, %(store)s, %(qty)s, %(amount)s, 'placed', now()
    FROM inv
  RETURNING created_at
)
SELECT inv.on_hand, inv.reserved, ord.created_at FROM inv CROSS JOIN ord"""
ORDER_SQL_DISPLAY = ORDER_SQL.replace("%(", ":").replace(")s", "")

DEFAULT_STOCK = 100  # used only for store/product pairs the launch job didn't seed

_catalog_lock = threading.Lock()
_catalog: tuple[float, dict] | None = None


class OrderError(ValueError):
    pass


def _num(v: Any) -> Any:
    return float(v) if isinstance(v, Decimal) else v


CATALOG_TTL_S = 86400  # products/stores change at most daily; with steady pace the app runs all day, and a shorter
                       # TTL would wake the Lakehouse//RT warehouse every hour just for this list


def catalog(force: bool = False) -> dict:
    """Products + stores from the lakehouse via Lakehouse//RT (cached a day; failures 10 minutes)."""
    global _catalog
    s = settings()
    if s.mock:
        return mock.catalog()
    with _catalog_lock:  # single-flight; failures are cached too (10 min) so errors never re-query per page load
        if _catalog and not force:
            ttl = CATALOG_TTL_S if _catalog[1].get("products") else 600
            if time.time() - _catalog[0] < ttl:
                return _catalog[1]
        return _load_catalog()


def _load_catalog() -> dict:
    global _catalog
    s = settings()
    out: dict[str, Any] = {"products": [], "stores": [], "source": None, "error": None}
    if s.rt_warehouse_id and s.has_schema:
        try:
            p = execute(s.rt_warehouse_id,
                        f"SELECT product_id, product_name, category, brand, unit_price FROM "
                        f"{s.fq('gold_product_performance')} ORDER BY revenue_30d DESC NULLS LAST LIMIT 300",
                        timeout_s=55)
            st = execute(s.rt_warehouse_id,
                         f"SELECT store_id, max(store_name) AS store_name, max(store_type) AS store_type, "
                         f"max(region) AS region FROM {s.fq('gold_store_daily')} GROUP BY store_id ORDER BY store_id",
                         timeout_s=55)
            out.update(products=p.dicts(), stores=st.dicts(), source="Lakehouse//RT")
        except SqlError as exc:
            out["error"] = str(exc)[:300]
            log.info("catalog via RT failed: %s", exc)
    if not out["products"] and lakebase.configured():
        try:
            rows = lakebase.fetch("SELECT DISTINCT product_id FROM inventory ORDER BY product_id LIMIT 300")
            stores = lakebase.fetch("SELECT DISTINCT store_id FROM inventory ORDER BY store_id")
            out.update(products=[{"product_id": r["product_id"], "product_name": r["product_id"]} for r in rows],
                       stores=[{"store_id": r["store_id"], "store_name": r["store_id"]} for r in stores],
                       source="Lakebase inventory")
        except Exception as exc:
            out["error"] = out["error"] or str(exc)[:300]
    _catalog = (time.time(), out)
    return out


def _price(product_id: str) -> float | None:
    for p in catalog().get("products", []):
        if p.get("product_id") == product_id and p.get("unit_price") is not None:
            return float(p["unit_price"])
    return None


def place(customer_id: str, product_id: str, store_id: str, quantity: int) -> dict:
    s = settings()
    customer_id = race.valid_id(customer_id)
    product_id = race.valid_id(product_id)
    store_id = race.valid_id(store_id)
    quantity = int(quantity)
    if quantity < 1 or quantity > 20:
        raise OrderError("quantity must be between 1 and 20")
    if s.mock:
        return mock.place_order(customer_id, product_id, store_id, quantity)
    st = lakebase.status
    if not st.get("ops_ready") or (not st.get("can_write_orders") and time.time() - (st.get("checked_at") or 0) > 30):
        lakebase.bootstrap()  # re-check after a grant without restarting the app
    if not lakebase.status.get("can_write_orders"):
        raise OrderError(lakebase.status.get("error") or "Lakebase app tables are not writable by the app")
    cat = catalog()
    if cat.get("products") and product_id not in {p.get("product_id") for p in cat["products"]}:
        raise OrderError(f"Unknown product {product_id}")
    if cat.get("stores") and store_id not in {st.get("store_id") for st in cat["stores"]}:
        raise OrderError(f"Unknown store {store_id}")
    price = _price(product_id)
    amount = round(price * quantity, 2) if price is not None else None
    order_id = str(uuid.uuid4())
    params = {"id": order_id, "customer": customer_id, "product": product_id, "store": store_id, "qty": quantity,
              "amount": amount}
    seeded = False
    t_conn = time.perf_counter()
    with lakebase.connection() as conn:  # autocommit: each statement is its own transaction
        connect_ms = (time.perf_counter() - t_conn) * 1000
        with conn.cursor(row_factory=dict_row) as cur:
            t0 = time.perf_counter()
            cur.execute(ORDER_SQL, params)
            row = cur.fetchone()
            txn_ms = (time.perf_counter() - t0) * 1000
            if row is None:  # not seeded for this store/product, or not enough stock
                cur.execute("SELECT on_hand FROM inventory WHERE store_id = %(store)s AND product_id = %(product)s",
                            params)
                inv = cur.fetchone()
                if inv is None:
                    cur.execute("INSERT INTO inventory (store_id, product_id, on_hand, reserved, updated_at) "
                                "VALUES (%(store)s, %(product)s, %(stock)s, 0, now()) ON CONFLICT DO NOTHING",
                                {**params, "stock": DEFAULT_STOCK})
                    seeded = True
                    t0 = time.perf_counter()
                    cur.execute(ORDER_SQL, params)
                    row = cur.fetchone()
                    txn_ms = (time.perf_counter() - t0) * 1000
                if row is None:
                    raise OrderError(f"Out of stock: {(inv or {}).get('on_hand', 0)} on hand at {store_id} "
                                     f"for {product_id}")
    after = {"on_hand": row["on_hand"], "reserved": row["reserved"]}
    inv_before = {"on_hand": row["on_hand"] + quantity, "reserved": row["reserved"] - quantity}
    created = row["created_at"]
    order = {"order_id": order_id, "customer_id": customer_id, "product_id": product_id, "store_id": store_id,
             "quantity": quantity, "amount": amount, "status": "placed", "created_at": created.isoformat()}
    zb = zerobus.submit_order_event(order)
    return {
        "order": order,
        "inventory": {"before": inv_before, "after": after, "seeded_by_app": seeded},
        "timing_ms": {"transaction": round(txn_ms, 2), "connect": round(connect_ms, 1)},
        "zerobus": zb,
        "sql": ORDER_SQL_DISPLAY,
    }


def recent(limit: int = 20) -> dict:
    s = settings()
    if s.mock:
        return mock.recent_orders(limit)
    if not lakebase.configured():
        return {"available": False, "error": "Lakebase is not configured", "orders": [], "stats": {}}
    st = lakebase.status
    if not st.get("bootstrapped") or (not st.get("ops_ready") and time.time() - (st.get("checked_at") or 0) > 30):
        lakebase.bootstrap()
    if not lakebase.status.get("ops_ready"):
        return {"available": False, "error": lakebase.status.get("error") or "app tables not ready", "orders": [],
                "stats": {}}
    try:
        with lakebase.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            t0 = time.perf_counter()
            cur.execute("SELECT order_id::text AS order_id, customer_id, product_id, store_id, quantity, amount, "
                        "status, created_at FROM app_orders ORDER BY created_at DESC NULLS LAST LIMIT %s",
                        (int(limit),))
            orders = cur.fetchall()
            cur.execute("SELECT count(*) AS orders, coalesce(sum(quantity),0) AS units, "
                        "coalesce(sum(amount),0) AS revenue, "
                        "count(*) FILTER (WHERE created_at > now() - interval '1 hour') AS last_hour "
                        "FROM app_orders")
            stats = cur.fetchone()
            query_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:
        return {"available": False, "error": str(exc)[:300], "orders": [], "stats": {}}
    names = {p["product_id"]: p.get("product_name") for p in (_catalog[1]["products"] if _catalog else [])}
    out = []
    for o in orders:
        o = {k: (v.isoformat() if hasattr(v, "isoformat") else _num(v)) for k, v in o.items()}
        o["product_name"] = names.get(o["product_id"])
        o["zerobus"] = zerobus.delivery(o["order_id"])
        out.append(o)
    return {"available": True, "orders": out, "stats": {k: _num(v) for k, v in stats.items()},
            "query_ms": round(query_ms, 2), "zerobus": zerobus.describe()}


def simulate(task: Task, count: int, seconds: float) -> dict:
    cat = catalog()
    products = [p for p in cat.get("products", []) if p.get("product_id")][:120]
    stores = [st for st in cat.get("stores", []) if st.get("store_id")]
    if not products or not stores:
        raise OrderError("No products/stores available to simulate orders (lakehouse catalog unavailable)")
    customers = race.sample_ids(min(count, 50))
    placed, failed, revenue = 0, 0, 0.0
    lat: list[float] = []
    last: list[dict] = []
    interval = seconds / max(count, 1)
    t_start = time.time()
    for i in range(count):
        target = t_start + i * interval
        if time.time() < target:
            time.sleep(target - time.time())
        prod = random.choice(products)
        store = random.choice(stores)
        try:
            r = place(random.choice(customers), prod["product_id"], store["store_id"], random.choice((1, 1, 1, 2, 3)))
            placed += 1
            revenue += float(r["order"].get("amount") or 0)
            lat.append(r["timing_ms"]["transaction"])
            last = ([{"order_id": r["order"]["order_id"], "product": prod.get("product_name"),
                      "store": store.get("store_name"), "amount": r["order"].get("amount")}] + last)[:5]
        except Exception as exc:
            failed += 1
            last = ([{"error": str(exc)[:160]}] + last)[:5]
        task.update(placed=placed, failed=failed, total=count, revenue=round(revenue, 2), last=last,
                    p50_ms=race._pct(lat, 0.5))
    return {"placed": placed, "failed": failed, "revenue": round(revenue, 2), "p50_ms": race._pct(lat, 0.5),
            "p95_ms": race._pct(lat, 0.95), "seconds": round(time.time() - t_start, 1)}
