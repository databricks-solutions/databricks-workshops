"""Mock data layer (LP_MOCK=1): realistic, deterministic-ish data so the UI can be built and tested offline."""

from __future__ import annotations

import datetime as dt
import random
import threading
import time
import uuid

_rng = random.Random(42)
_FIRST = ["Avery", "Jordan", "Riley", "Casey", "Morgan", "Quinn", "Harper", "Rowan", "Sage", "Emerson", "Kai",
          "Finley", "Reese", "Skyler", "Dakota", "Hayden", "Parker", "Elliot", "Logan", "Marlowe"]
_LAST = ["Lindqvist", "Okafor", "Brennan", "Castillo", "Whitaker", "Nakamura", "Delgado", "Fitzgerald", "Haas",
         "Moreau", "Patel", "Sorensen", "Vance", "Yamada", "Abernathy", "Kowalski", "Reyes", "Thornton"]
_CITIES = [("Portland", "OR", "West"), ("Denver", "CO", "Mountain"), ("Chicago", "IL", "Midwest"),
           ("Austin", "TX", "South"), ("Burlington", "VT", "Northeast"), ("Boise", "ID", "Mountain"),
           ("Seattle", "WA", "West"), ("Asheville", "NC", "South"), ("Madison", "WI", "Midwest")]
_SEGMENTS = ["Outdoor Enthusiast", "Weekend Explorer", "Urban Commuter", "Bargain Hunter", "Premium Adventurer"]
_TIERS = ["none", "silver", "gold", "platinum"]
_CATS = ["Camping", "Hiking", "Climbing", "Water Sports", "Winter Sports", "Cycling", "Apparel", "Footwear",
         "Accessories"]
_PRODUCTS = [
    ("P00012", "Summit 2P Ultralight Tent", "Camping", "Northline", 349.0),
    ("P00047", "Ridgeback 45L Pack", "Hiking", "Trailcraft", 189.0),
    ("P00103", "Granite Pro Harness", "Climbing", "Verticore", 79.0),
    ("P00151", "Lakeside 12' Touring Kayak", "Water Sports", "Driftwood", 899.0),
    ("P00208", "Powder Hound Ski Shell", "Winter Sports", "Alpenglow", 279.0),
    ("P00266", "Gravel King Bike Helmet", "Cycling", "Spoke & Co", 119.0),
    ("P00314", "Merino Base Layer Crew", "Apparel", "Woolridge", 69.0),
    ("P00377", "Trailrunner Pro Shoe", "Footwear", "Stridewell", 159.0),
    ("P00402", "Insulated Steel Bottle 1L", "Accessories", "Lodgepole Goods", 34.0),
    ("P00455", "Down Sleeping Bag 20°F", "Camping", "Northline", 259.0),
    ("P00513", "Carbon Trekking Poles", "Hiking", "Trailcraft", 129.0),
    ("P00570", "Rain Shell Jacket", "Apparel", "Woolridge", 149.0),
]
_STORES = [("S000", "Online", "online", "West"), ("S001", "Portland Flagship", "flagship", "West"),
           ("S002", "Denver Union Station", "standard", "Mountain"), ("S003", "Chicago Loop", "standard", "Midwest"),
           ("S004", "Austin Outlet", "outlet", "South"), ("S005", "Burlington Lakeside", "standard", "Northeast")]

DASHBOARD_IDS = {"executive": "01f0mockexec", "finops": "01f0mockfinops", "warehouse_fit": "01f0mockfit"}

_lock = threading.Lock()
_orders: list[dict] = []
_inventory: dict[tuple[str, str], dict] = {}
_fit_runs: dict[int, float] = {}


def _customer(cid: str) -> dict:
    r = random.Random(cid)
    first, last = r.choice(_FIRST), r.choice(_LAST)
    city, st, region = r.choice(_CITIES)
    orders = r.randint(1, 38)
    ltv = round(orders * r.uniform(45, 210), 2)
    days = r.randint(0, 120)
    today = dt.date.today()
    return {
        "customer_id": cid, "full_name": f"{first} {last}", "email_masked": f"{first[:2].lower()}***@example.com",
        "city": city, "state": st, "region": region, "segment": r.choice(_SEGMENTS), "loyalty_tier": r.choice(_TIERS),
        "orders_count": orders, "lifetime_value": ltv, "avg_order_value": round(ltv / orders, 2),
        "first_order_date": str(today - dt.timedelta(days=days + r.randint(30, 400))),
        "last_order_date": str(today - dt.timedelta(days=days)), "days_since_last_order": days,
        "returns_count": r.randint(0, 4), "tickets_count": r.randint(0, 6), "negative_tickets_90d": r.randint(0, 2),
        "last_ticket_sentiment": r.choice(["positive", "neutral", "negative", None]),
        "sessions_30d": r.randint(0, 40), "favorite_category": r.choice(_CATS),
        "churn_risk": "high" if days > 75 else ("medium" if days > 35 else "low"),
        "refreshed_at": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3)).replace(microsecond=0).isoformat(),
    }


def state() -> dict:
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    missions = {}
    for i, status in enumerate(["done", "done", "done", "pending", "done", "done", "done", "pending", "pending",
                                "done", "pending"]):
        missions[f"M{i}"] = {"status": status, "verified_at": (now - dt.timedelta(days=11 - i)).isoformat(),
                             "detail": "verified by launch job" if status == "done" else ""}
    return {
        "_missing": False, "version": 1, "demo_id": "e2e_quickstart", "catalog": "main", "schema": "e2e_quickstart_launchpad",
        "workspace_host": "https://example.cloud.databricks.com", "workspace_id": "1234567890",
        "owner": "owner@example.invalid", "created_at": (now - dt.timedelta(days=11)).isoformat(),
        "updated_at": now.isoformat(),
        "resources": {"sql_warehouse_id": "mocksql01", "rt_warehouse_id": "mockrt01", "pipeline_id": "mock-pipeline",
                      "jobs": {"launch": 101, "daily": 102, "warehouse_fit": 103, "evening_guard": 104, "pulse": 105},
                      "dashboards": DASHBOARD_IDS, "genie_space_id": "mock-space",
                      "app": {"name": "e2e-quickstart-ops",
                              "url": "https://e2e-quickstart-ops.example.cloud.databricks.com"},
                      "lakebase": {"project": "e2e-quickstart-db", "branch": "production", "endpoint": "primary",
                                   "database": "databricks_postgres"}},
        "registry": [{"type": "synced_table", "id": "main.launchpad.gold_customer_360_synced",
                      "pg_table": "launchpad.gold_customer_360_synced"}],
        "missions": missions,
    }


def links() -> list[dict]:
    base = "https://example.cloud.databricks.com"
    items = [("Data", "Schema main.e2e_quickstart_launchpad", "/explore/data/main/launchpad", "schema"),
             ("Data", "Pipeline · launchpad-medallion", "/pipelines/mock-pipeline", "pipeline"),
             ("Jobs", "Job · launch", "/jobs/101", "job"), ("Jobs", "Job · daily", "/jobs/102", "job"),
             ("Jobs", "Job · warehouse fit", "/jobs/103", "job"), ("Jobs", "Job · evening guard", "/jobs/104", "job"),
             ("Warehousing", "Serverless SQL warehouse", "/sql/warehouses/mocksql01", "warehouse"),
             ("Warehousing", "Lakehouse//RT warehouse", "/sql/warehouses/mockrt01", "warehouse"),
             ("BI & AI", "Dashboard · Executive Overview", "/dashboardsv3/01f0mockexec/published", "dashboard"),
             ("BI & AI", "Dashboard · FinOps & Spend", "/dashboardsv3/01f0mockfinops/published", "dashboard"),
             ("BI & AI", "Dashboard · Warehouse Fit", "/dashboardsv3/01f0mockfit/published", "dashboard"),
             ("BI & AI", "Genie Agent · Lakeshore Analyst", "/genie/rooms/mock-space", "genie"),
             ("Lakebase", "Lakebase project · e2e-quickstart-db", "/lakebase/projects/e2e-quickstart-db", "lakebase"),
             ("Apps", "Apps list (start/stop)", "/apps/e2e-quickstart-ops", "app")]
    return [{"group": g, "label": lbl, "url": base + p, "id": None, "kind": k} for g, lbl, p, k in items]


def spend() -> dict:
    today = dt.date.today()
    modules = {"warehousing": 9.5, "realtime": 3.2, "pipeline": 2.4, "jobs": 1.6, "app": 2.1, "lakebase": 1.1,
               "ai": 3.9, "genie": 1.4}
    by_day, by_mod, total = [], {}, 0.0
    for i in range(11, -1, -1):
        d = today - dt.timedelta(days=i)
        boost = 4.2 if i == 11 else 1.0  # launch day
        day_total = 0.0
        for m, base in modules.items():
            v = round(base * boost * _rng.uniform(0.6, 1.4) / 3, 2)
            by_mod[m] = by_mod.get(m, 0) + v
            day_total += v
        by_day.append({"date": str(d), "usd": round(day_total, 2)})
        total += day_total
    run_rate = sum(x["usd"] for x in by_day[-7:]) / 7
    return {"available": True, "total_usd": round(total, 2), "dbus": round(total / 0.62, 1), "budget_usd": 1000.0,
            "pct": round(total / 10, 1), "first_date": by_day[0]["date"], "last_date": by_day[-1]["date"],
            "days_elapsed": 12, "run_rate_usd_per_day": round(run_rate, 2),
            "projected_30d_usd": round(total + run_rate * 18, 2),
            "by_module": [{"module": k, "usd": round(v, 2)} for k, v in sorted(by_mod.items(), key=lambda x: -x[1])],
            "by_day": by_day, "query_ms": 812}


def engines_status() -> dict:
    return {"lakebase": {"engine": "lakebase", "configured": True, "state": "ACTIVE",
                         "table": "launchpad.gold_customer_360_synced", "min_cu": 0.5, "max_cu": 2},
            "rt": {"engine": "rt", "configured": True, "state": "RUNNING", "name": "Quickstart Lakehouse RT",
                   "type": "REALTIME", "size": "Small"},
            "sql": {"engine": "sql", "configured": True, "state": "STOPPED", "name": "Quickstart Serverless SQL",
                    "type": "PRO", "size": "Small"},
            "table": "main.launchpad.gold_customer_360"}


_LAT = {"lakebase": (1.2, 4.5), "rt": (95, 260), "sql": (420, 1150)}


def lane(engine: str, cid: str) -> dict:
    lo, hi = _LAT[engine]
    ms = random.uniform(lo, hi) * (3.5 if random.random() < 0.04 else 1.0)
    time.sleep(ms / 1000)
    found = not cid.upper().startswith("X")
    return {"engine": engine, "ok": True, "latency_ms": round(ms, 2), "cold": False, "found": found,
            "row": _customer(cid) if found else None,
            "source": "launchpad.gold_customer_360_synced" if engine == "lakebase" else "main.launchpad.gold_customer_360"}


def sample_ids(n: int) -> list[str]:
    return [f"C{random.randint(1, 100000):07d}" for _ in range(n)]


def search(q: str) -> list[dict]:
    if q.upper().startswith("C") and q[1:].isdigit():
        return [{k: v for k, v in _customer(q.upper()).items() if k in ("customer_id", "full_name", "city", "state",
                                                                          "segment", "loyalty_tier")}]
    out = []
    for i in range(1, 400):
        c = _customer(f"C{i * 173:07d}")
        if q.lower() in c["full_name"].lower():
            out.append({k: c[k] for k in ("customer_id", "full_name", "city", "state", "segment", "loyalty_tier")})
        if len(out) >= 8:
            break
    return out


def catalog() -> dict:
    return {"products": [{"product_id": p, "product_name": n, "category": c, "brand": b, "unit_price": pr}
                         for p, n, c, b, pr in _PRODUCTS],
            "stores": [{"store_id": s, "store_name": n, "store_type": t, "region": r} for s, n, t, r in _STORES],
            "source": "mock", "error": None}


def place_order(customer_id: str, product_id: str, store_id: str, quantity: int) -> dict:
    price = next((pr for p, _, _, _, pr in _PRODUCTS if p == product_id), 50.0)
    with _lock:
        inv = _inventory.setdefault((store_id, product_id), {"on_hand": random.randint(20, 90), "reserved": 0})
        before = dict(inv)
        if inv["on_hand"] < quantity:
            raise ValueError(f"Out of stock: {inv['on_hand']} on hand at {store_id} for {product_id}")
        inv["on_hand"] -= quantity
        inv["reserved"] += quantity
        order = {"order_id": str(uuid.uuid4()), "customer_id": customer_id, "product_id": product_id,
                 "store_id": store_id, "quantity": quantity, "amount": round(price * quantity, 2), "status": "placed",
                 "created_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        _orders.insert(0, order)
    time.sleep(0.004)
    from .orders import ORDER_SQL_DISPLAY
    return {"order": order, "inventory": {"before": before, "after": dict(inv), "seeded_by_app": False},
            "timing_ms": {"transaction": round(random.uniform(2.1, 6.5), 2), "connect": 0.1}, "zerobus": "sent",
            "sql": ORDER_SQL_DISPLAY}


def recent_orders(limit: int) -> dict:
    names = {p: n for p, n, *_ in _PRODUCTS}
    with _lock:
        rows = [dict(o, product_name=names.get(o["product_id"]), zerobus="sent") for o in _orders[:limit]]
        stats = {"orders": len(_orders), "units": sum(o["quantity"] for o in _orders),
                 "revenue": round(sum(o["amount"] for o in _orders), 2), "last_hour": len(_orders)}
    return {"available": True, "orders": rows, "stats": stats, "query_ms": 1.4,
            "zerobus": {"state": "ready", "detail": "mock mode", "sent": len(_orders), "failed": 0,
                        "table": "main.launchpad.bronze_app_events"}}


def assistant_answer(task, question: str) -> dict:
    steps = [{"tool": "run_sql", "status": "running",
              "sql": "SELECT region, round(sum(net_revenue), 0) AS revenue\nFROM gold_daily_sales\n"
                     "WHERE order_date >= date_sub((SELECT max(order_date) FROM gold_daily_sales), 30)\n"
                     "GROUP BY region\nORDER BY revenue DESC\nLIMIT 200"}]
    task.update(phase="thinking", steps=[])
    time.sleep(1.0)
    task.update(phase="running_sql", steps=steps)
    time.sleep(0.6)
    rows = [["West", 1840233], ["Mountain", 1211874], ["Midwest", 1002342], ["South", 954210], ["Northeast", 790144]]
    steps[0].update(status="ok", columns=["region", "revenue"], rows=rows, row_count=5, sql_ms=214)
    task.update(phase="thinking", steps=steps)
    time.sleep(0.8)
    return {"answer": f"_Mock mode: canned answer (you asked: “{question[:120]}”)._\n\nOver the last 30 days of data, **West** leads with **$1.84M** in net revenue, followed by "
                      "Mountain ($1.21M) and Midwest ($1.00M). Northeast is smallest at $0.79M.\n\n"
                      "| Region | Revenue |\n|---|---:|\n| West | $1,840,233 |\n| Mountain | $1,211,874 |\n"
                      "| Midwest | $1,002,342 |\n| South | $954,210 |\n| Northeast | $790,144 |",
            "steps": steps, "model": "databricks-claude-sonnet-5-5", "route": "mock",
            "usage": {"prompt_tokens": 1832, "completion_tokens": 164, "total_tokens": 1996},
            "latency_ms": {"total": 2400, "llm": 2150, "sql": 214}}


def genie_answer(task, question: str) -> dict:
    for ph in ("FILTERING_CONTEXT", "ASKING_AI", "EXECUTING_QUERY"):
        task.update(phase=ph)
        time.sleep(0.7)
    return {"conversation_id": "mock-conv", "message_id": uuid.uuid4().hex, "status": "COMPLETED",
            "text": "Here are the top categories by net revenue over the last 30 days.",
            "description": "Net revenue by category, last 30 days",
            "sql": "SELECT category, SUM(net_revenue) AS net_revenue\nFROM main.launchpad.gold_daily_sales\n"
                   "WHERE order_date >= DATE_SUB(CURRENT_DATE(), 30)\nGROUP BY category\nORDER BY net_revenue DESC",
            "columns": ["category", "net_revenue"],
            "rows": [["Camping", "912345.12"], ["Hiking", "801223.55"], ["Apparel", "640981.02"],
                     ["Footwear", "512004.87"], ["Winter Sports", "455120.11"]],
            "row_count": 5, "suggested": ["Which stores grew fastest?", "Show margin by category"],
            "error": None, "latency_ms": 2900}


def fit_overview() -> dict:
    recs = [
        ("point_lookup", "app_serving", 812, 118, 1150, 210, 6.9, "Lakehouse//RT", "Selective point reads by key"),
        ("dashboard_tile", "bi", 640, 190, 980, 310, 3.4, "Lakehouse//RT", "Small aggregates over gold MVs"),
        ("top_n", "bi", 720, 260, 1300, 420, 2.8, "Lakehouse//RT", "Sorted top-N over a few columns"),
        ("wide_aggregation", "analytics", 1900, 2400, 3300, 4100, 0.8, "Serverless SQL", "Large scans prefer SQL"),
        ("multi_join", "analytics", 2600, 3900, 4400, 6100, 0.67, "Serverless SQL", "Shuffle-heavy joins"),
        ("etl_like", "batch", 5200, None, 7800, None, None, "Serverless SQL", "Not RT-compatible (writes)"),
    ]
    cols = ["run_id", "archetype", "category", "sql_p50_ms", "rt_p50_ms", "sql_p90_ms", "rt_p90_ms", "speedup_p50",
            "recommendation", "reason"]
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    return {"available": True,
            "runs": [{"run_id": "fit-20261209-0612", "mode": "synthetic", "started_at": (now - dt.timedelta(hours=20)).isoformat(),
                      "finished_at": (now - dt.timedelta(hours=19, minutes=41)).isoformat(),
                      "verdict": "Use Lakehouse//RT for app serving and BI tiles; keep Serverless SQL for heavy analytics.",
                      "summary": "6 archetypes · 240 queries · RT faster on 3/6"}],
            "recommendations": [dict(zip(cols, ["fit-20261209-0612", *r], strict=True)) for r in recs],
            "latest": None}


def fit_run_now() -> dict:
    rid = random.randint(10**6, 10**7)
    _fit_runs[rid] = time.time()
    return {"already_running": False, "run_id": rid, "life_cycle_state": "PENDING", "result_state": None,
            "message": "", "url": f"https://example.cloud.databricks.com/jobs/103/runs/{rid}"}


def fit_run_status(run_id: int) -> dict:
    started = _fit_runs.get(run_id, time.time() - 100)
    el = time.time() - started
    lcs = "PENDING" if el < 4 else ("RUNNING" if el < 25 else "TERMINATED")
    return {"run_id": run_id, "life_cycle_state": lcs, "result_state": "SUCCESS" if lcs == "TERMINATED" else None,
            "message": "", "url": f"https://example.cloud.databricks.com/jobs/103/runs/{run_id}"}
