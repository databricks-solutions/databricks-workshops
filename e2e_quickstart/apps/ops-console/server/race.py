"""Latency Race: the same customer-360 point lookup on Lakebase, Lakehouse//RT and Serverless SQL."""

from __future__ import annotations

import logging
import random
import re
import statistics
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import psycopg
from psycopg import sql as pgsql
from psycopg.rows import dict_row

from . import lakebase, mock, state
from .config import settings
from .sqlwh import SqlError, execute, forget_state, nocache_comment, warehouse_info
from .tasks import Task

log = logging.getLogger("launchpad.race")

COLUMNS = [
    "customer_id", "full_name", "email_masked", "city", "state", "region", "segment", "loyalty_tier",
    "orders_count", "lifetime_value", "avg_order_value", "first_order_date", "last_order_date",
    "days_since_last_order", "returns_count", "tickets_count", "negative_tickets_90d", "last_ticket_sentiment",
    "sessions_30d", "favorite_category", "churn_risk", "refreshed_at",
]
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
ENGINES = ("lakebase", "rt", "sql")

_sample_lock = threading.Lock()
_sample: tuple[float, list[str], str] | None = None


def valid_id(cid: str) -> str:
    cid = (cid or "").strip()
    if not ID_RE.match(cid):
        raise ValueError("customer id must be 1-40 letters, digits, '_' or '-'")
    return cid


def _jsonable(row: dict | None) -> dict | None:
    if row is None:
        return None
    out = {}
    for k, v in row.items():
        if hasattr(v, "isoformat"):
            v = v.isoformat()
        elif v is not None and v.__class__.__name__ == "Decimal":
            v = float(v)
        out[k] = v
    return out


# ---- engine status (metadata only: never runs a query) ------------------------------------------------------
def engines_status() -> dict:
    s = settings()
    if s.mock:
        return mock.engines_status()
    synced = state.synced_table()
    lb: dict[str, Any] = {"engine": "lakebase", "configured": lakebase.configured(), "table": synced}
    if lb["configured"]:
        ep = lakebase.endpoint_info()
        lb.update(state=ep.get("state"), endpoint=ep.get("name"), min_cu=ep.get("min_cu"), max_cu=ep.get("max_cu"))
    out = {"lakebase": lb}
    for key, wid in (("rt", s.rt_warehouse_id), ("sql", s.sql_warehouse_id)):
        out[key] = {"engine": key, "configured": bool(wid), **(warehouse_info(wid) if wid else {})}
    out["table"] = s.plain("gold_customer_360") if s.has_schema else None
    return out


# ---- lanes --------------------------------------------------------------------------------------------------
def lane_lakebase(cid: str, on_update: Callable[[dict], None] | None = None) -> dict:
    s = settings()
    if s.mock:
        return mock.lane("lakebase", cid)
    table = state.synced_table()
    if not table:
        return {"engine": "lakebase", "ok": False, "error": "The synced table isn't registered yet",
                "hint": "The launch job syncs gold_customer_360 into Lakebase and records it in the state file."}
    if not lakebase.configured():
        return {"engine": "lakebase", "ok": False, "error": "Lakebase is not configured for this app"}
    before = None
    if on_update:
        before = lakebase.endpoint_info(max_age_s=2.0).get("state")
        if before not in (None, "ACTIVE", "UNKNOWN"):
            on_update({"status": "warming", "message": f"Waking Lakebase compute (was {before})…"})
    res = _lakebase_lookup(cid, table, retry=True)
    if res.get("ok") and before not in (None, "ACTIVE", "UNKNOWN"):
        # scale-to-zero resume: label it as a cold lookup even when the wake-up was quick
        res.update(cold=True, state_before=before,
                   cold_ms=round((res.get("connect_ms") or 0) + (res.get("latency_ms") or 0), 1))
    return res


def _lakebase_lookup(cid: str, table: str, retry: bool) -> dict:
    try:
        cm, conn, acquire_ms = lakebase.timed_connection()
    except Exception as exc:
        return {"engine": "lakebase", "ok": False, "error": f"Could not connect: {str(exc)[:300]}"}
    try:
        query = pgsql.SQL("SELECT {cols} FROM {table} WHERE customer_id = %s").format(
            cols=pgsql.SQL(", ").join(pgsql.Identifier(c) for c in COLUMNS), table=lakebase.table_ident(table))
        with conn.cursor(row_factory=dict_row) as cur:
            t0 = time.perf_counter()
            cur.execute(query, (cid,))
            row = cur.fetchone()
            ms = (time.perf_counter() - t0) * 1000
        cm.__exit__(None, None, None)
    except Exception as exc:
        cm.__exit__(type(exc), exc, exc.__traceback__)
        if retry and isinstance(exc, psycopg.OperationalError):  # connection dropped (e.g. scale-to-zero): once more
            res = _lakebase_lookup(cid, table, retry=False)
            if res.get("ok"):
                res["cold"] = True
                res["cold_ms"] = res.get("connect_ms")
            return res
        msg = str(exc).strip().splitlines()[0][:300]
        hint = None
        if "permission denied" in msg.lower():
            hint = f"Grant the app role SELECT on {table} (see the app README)."
        elif "does not exist" in msg.lower():
            hint = "The synced table hasn't been created yet (launch job)."
        return {"engine": "lakebase", "ok": False, "error": msg, "hint": hint}
    cold = acquire_ms > 1500
    return {
        "engine": "lakebase", "ok": True, "latency_ms": round(ms, 2), "connect_ms": round(acquire_ms, 1),
        "cold": cold, "cold_ms": round(acquire_ms + ms, 1) if cold else None, "found": row is not None,
        "row": _jsonable(row), "source": table,
    }


_rt_params_ok = True


def lane_warehouse(engine: str, cid: str, on_update: Callable[[dict], None] | None = None) -> dict:
    global _rt_params_ok
    s = settings()
    if s.mock:
        return mock.lane(engine, cid)
    wid = s.rt_warehouse_id if engine == "rt" else s.sql_warehouse_id
    if not wid:
        return {"engine": engine, "ok": False, "error": "No warehouse configured"}
    if not s.has_schema:
        return {"engine": engine, "ok": False, "error": "LP_CATALOG / LP_SCHEMA not configured"}
    before = warehouse_info(wid, max_age_s=2.0).get("state", "UNKNOWN")
    cold = before not in ("RUNNING",)
    if cold and on_update:
        on_update({"status": "warming", "message": f"Warehouse is {before} — the first query wakes it up…"})
    cols = ", ".join(COLUMNS)
    table = s.fq("gold_customer_360")
    use_params = _rt_params_ok or engine != "rt"
    if use_params:
        stmt = f"SELECT {cols} FROM {table} WHERE customer_id = :cid {nocache_comment()}"
        params = [{"name": "cid", "value": cid, "type": "STRING"}]
    else:
        stmt = f"SELECT {cols} FROM {table} WHERE customer_id = '{cid}' {nocache_comment()}"
        params = None

    def progress(st: str) -> None:
        if on_update and cold:
            on_update({"status": "warming", "message": f"Warehouse starting ({st.lower()})…"})

    try:
        res = execute(wid, stmt, parameters=params, timeout_s=55 if cold else 30, on_progress=progress)
    except SqlError as exc:
        if use_params and engine == "rt" and "parameter" in str(exc).lower():
            _rt_params_ok = False
            return lane_warehouse(engine, cid, on_update)
        forget_state(wid)
        if exc.code == "TIMEOUT":
            return {"engine": engine, "ok": False, "warming": True,
                    "error": "The warehouse is still starting. Give it a few seconds and race again."}
        hint = None
        if exc.missing_table:
            hint = "gold_customer_360 doesn't exist yet: the pipeline builds it during launch."
        elif exc.permission:
            hint = "Grant the app service principal SELECT on the schema (see the app README)."
        return {"engine": engine, "ok": False, "error": str(exc)[:300], "hint": hint}
    forget_state(wid)
    rows = res.dicts()
    return {
        "engine": engine, "ok": True, "latency_ms": round(res.elapsed_ms, 1), "cold": cold, "state_before": before,
        "cold_ms": round(res.elapsed_ms, 1) if cold else None, "found": bool(rows), "row": rows[0] if rows else None,
        "source": s.plain("gold_customer_360"),
    }


def run_lane(engine: str, cid: str, on_update=None) -> dict:
    try:
        if engine == "lakebase":
            return lane_lakebase(cid, on_update)
        return lane_warehouse(engine, cid, on_update)
    except Exception as exc:  # a lane must never take the race down
        log.warning("lane %s failed: %s", engine, exc)
        return {"engine": engine, "ok": False, "error": str(exc)[:300]}


# ---- tasks --------------------------------------------------------------------------------------------------
def run_race(task: Task, cid: str) -> dict:
    lanes: dict[str, dict] = {e: {"engine": e, "status": "running"} for e in ENGINES}
    lock = threading.Lock()
    task.update(customer_id=cid, lanes={k: dict(v) for k, v in lanes.items()})

    def updater(engine: str):
        def _u(patch: dict) -> None:
            with lock:
                lanes[engine].update(patch)
                task.update(lanes={k: dict(v) for k, v in lanes.items()})
        return _u

    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = {ex.submit(run_lane, e, cid, updater(e)): e for e in ENGINES}
        for fut in as_completed(futures):
            e = futures[fut]
            res = fut.result()
            with lock:
                lanes[e] = {**res, "status": "done" if res.get("ok") else "error"}
                task.update(lanes={k: dict(v) for k, v in lanes.items()})
    profile = next((lanes[e].get("row") for e in ENGINES if lanes[e].get("row")), None)
    return {"customer_id": cid, "lanes": lanes, "profile": profile}


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    k = (len(vs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vs) - 1)
    return round(vs[lo] + (vs[hi] - vs[lo]) * (k - lo), 2)


def run_bench(task: Task, n: int) -> dict:
    ids = sample_ids(n)
    stats: dict[str, dict] = {e: {"engine": e, "done": 0, "errors": 0, "latencies": [], "cold": 0} for e in ENGINES}
    lock = threading.Lock()
    task.update(total=len(ids), engines={k: {kk: vv for kk, vv in v.items() if kk != "latencies"}
                                         for k, v in stats.items()})

    def publish() -> None:
        snap = {}
        for k, v in stats.items():
            lat = v["latencies"]
            snap[k] = {"engine": k, "done": v["done"], "errors": v["errors"], "cold": v["cold"],
                       "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95), "last_error": v.get("last_error")}
        task.update(engines=snap)

    def bench_engine(engine: str) -> None:
        for i, cid in enumerate(ids):
            res = run_lane(engine, cid)
            with lock:
                st = stats[engine]
                st["done"] += 1
                if res.get("ok"):
                    if res.get("cold") and i == 0:
                        st["cold"] += 1  # first lookup woke the engine: report separately, keep stats warm
                        st["cold_ms"] = res.get("cold_ms")
                    else:
                        st["latencies"].append(float(res["latency_ms"]))
                else:
                    st["errors"] += 1
                    st["last_error"] = res.get("error")
                publish()
            if not res.get("ok") and st["errors"] >= 3 and not st["latencies"]:
                break  # engine unavailable: don't hammer it

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(bench_engine, ENGINES))
    out = {}
    for k, v in stats.items():
        lat = v["latencies"]
        out[k] = {
            "engine": k, "n": len(lat), "errors": v["errors"], "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95),
            "min": round(min(lat), 2) if lat else None, "max": round(max(lat), 2) if lat else None,
            "mean": round(statistics.fmean(lat), 2) if lat else None, "cold_ms": v.get("cold_ms"),
            "last_error": v.get("last_error"),
        }
    return {"n": len(ids), "engines": out}


# ---- customers ----------------------------------------------------------------------------------------------
def sample_ids(n: int = 1) -> list[str]:
    """Random customer ids: sampled from the Lakebase copy (cheap), else from RT, else the id pattern."""
    global _sample
    s = settings()
    if s.mock:
        return mock.sample_ids(n)
    with _sample_lock:  # single-flight refresh; the result (even the id-pattern fallback) is cached 10 minutes
        return _sample_ids_locked(n)


def _sample_ids_locked(n: int) -> list[str]:
    global _sample
    s = settings()
    cached = _sample
    if not cached or time.time() - cached[0] > 600 or len(cached[1]) < 5:
        ids: list[str] = []
        source = "pattern"
        table = state.synced_table()
        if table and lakebase.configured():
            try:
                # ~100K rows: a full scan + top-N sort is a few ms in Postgres; cached for 10 minutes.
                q = pgsql.SQL("SELECT customer_id FROM {t} ORDER BY random() LIMIT 400").format(
                    t=lakebase.table_ident(table))
                ids = [r["customer_id"] for r in lakebase.fetch(q)]
                source = "lakebase"
            except Exception as exc:
                log.info("Lakebase sampling failed: %s", exc)
        if not ids and s.rt_warehouse_id and s.has_schema:
            try:
                res = execute(s.rt_warehouse_id, f"SELECT customer_id FROM {s.fq('gold_customer_360')} LIMIT 400",
                              timeout_s=40)
                ids = [r[0] for r in res.rows]
                source = "rt"
            except SqlError as exc:
                log.info("RT sampling failed: %s", exc)
        if not ids:
            ids = [f"C{random.randint(1, 100000):07d}" for _ in range(400)]
        cached = (time.time(), ids, source)
        _sample = cached
    pool = cached[1]
    return random.sample(pool, min(n, len(pool))) if len(pool) >= n else [random.choice(pool) for _ in range(n)]


def search(q: str) -> list[dict]:
    s = settings()
    q = (q or "").strip()
    if not q:
        return []
    if s.mock:
        return mock.search(q)
    table = state.synced_table()
    if table and lakebase.configured():
        try:
            query = pgsql.SQL(
                "SELECT customer_id, full_name, city, state, segment, loyalty_tier FROM {t} "
                "WHERE customer_id = %s OR full_name ILIKE %s ORDER BY customer_id LIMIT 8").format(
                t=lakebase.table_ident(table))
            return [_jsonable(r) for r in lakebase.fetch(query, (q.upper(), f"%{q}%"))]
        except Exception as exc:
            log.info("Lakebase search failed: %s", exc)
    if s.rt_warehouse_id and s.has_schema:
        res = execute(
            s.rt_warehouse_id,
            f"SELECT customer_id, full_name, city, state, segment, loyalty_tier FROM {s.fq('gold_customer_360')} "
            "WHERE customer_id = :id OR lower(full_name) LIKE :pat ORDER BY customer_id LIMIT 8",
            parameters=[{"name": "id", "value": q.upper(), "type": "STRING"},
                        {"name": "pat", "value": f"%{q.lower()}%", "type": "STRING"}], timeout_s=40)
        return res.dicts()
    return []
