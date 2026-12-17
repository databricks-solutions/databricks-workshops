"""Mission Control (state, missions, links, spend meter), dashboards and Warehouse Fit.

Warehouse queries here run ONLY when a page is opened (or on an explicit refresh) and are cached server-side for
≥ 10 minutes, so an open browser tab never keeps a warehouse awake.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import activity, lakebase, mock, state, zerobus
from .config import settings
from .dbx import DbxError, api, host, ui_url, workspace_id
from .sqlwh import SqlError, execute, warehouse_info

log = logging.getLogger("launchpad.insights")

MISSIONS = [
    ("M0", 0, "Launch & tour", False),
    ("M1", 1, "Ingestion: Auto Loader, Zerobus, Lakebase → UC", False),
    ("M2", 1, "Medallion pipeline & expectations", False),
    ("M3", 1, "Extend the pipeline with Genie Code", True),
    ("M4", 1, "Jobs orchestration & repair", False),
    ("M5", 2, "Serverless SQL + metric views", False),
    ("M6", 2, "AI/BI dashboard", False),
    ("M7", 2, "Genie Agent + alerts", False),
    ("M8", 2, "Lakehouse//RT vs Serverless SQL (Warehouse Fit)", True),
    ("M9", 3, "Lakebase: OLTP, synced tables, branching", False),
    ("M10", 3, "Ops Console app", False),
    ("M11", 3, "Genie Code job task: daily ops brief", True),
    ("M12", 3, "AI Functions, FMAPI & coding agents via Unity Gateway", False),
    ("M13", 4, "Governance: tags, masks/ABAC, lineage, classification", False),
    ("M14", 4, "FinOps: budgets, usage policies, cost guard", False),
    ("M15", 4, "Bring your own data", True),
    ("M16", 4, "Double-clicks: model serving, Delta Sharing", False),
    ("M17", 4, "Teardown", False),
]
WEEKS = {0: "Launch", 1: "Data engineering", 2: "Warehousing & BI", 3: "Apps, Lakebase & AI", 4: "Govern & operate"}

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, Any]] = {}
_key_locks: dict[str, threading.Lock] = {}


def _cached(key: str, ttl: float, fn, force: bool = False):
    """Process-wide cache (the app runs ONE uvicorn worker) with single-flight per key.

    * Concurrent page loads share one in-flight query (per-key lock), so a cold cache never fans out.
    * Every outcome is cached for `ttl`, including "table missing", empty results and unexpected errors, so a broken
      or missing table can't cause a query per page load. Only an explicit refresh (force=True) bypasses the cache.
    """
    with _cache_lock:
        lock = _key_locks.setdefault(key, threading.Lock())
    with lock:
        now = time.time()
        with _cache_lock:
            hit = _cache.get(key)
        # explicit refreshes are honoured at most once a minute (no hammering via repeated clicks)
        if hit and now - hit[0] < (60 if force else ttl):
            return hit[1], hit[0]
        try:
            val = fn()
        except Exception as exc:  # negative-cache unexpected failures too
            log.warning("cached query %s failed: %s", key, exc)
            val = {"available": False, "message": f"Query failed: {str(exc)[:200]}"}
        with _cache_lock:
            _cache[key] = (now, val)
        return val, now


def invalidate(key: str) -> None:
    with _cache_lock:
        _cache.pop(key, None)


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).replace(microsecond=0).isoformat()


# ---- Mission Control ----------------------------------------------------------------------------------------
def mission(force: bool = False) -> dict:
    s = settings()
    st = state.load(force=force)
    res = state.resources(st)
    st_missions = st.get("missions") or {}
    missions = []
    for mid, week, title, genie_code in MISSIONS:
        m = st_missions.get(mid) or {}
        missions.append({"id": mid, "week": week, "week_title": WEEKS[week], "title": title, "genie_code": genie_code,
                         "status": m.get("status", "pending"), "verified_at": m.get("verified_at"),
                         "detail": m.get("detail")})
    done = sum(1 for m in missions if m["status"] == "done")
    m0 = (st_missions.get("M0") or {}).get("status")
    if st.get("_missing"):
        launch = {"status": "not_found", "label": "State file not found",
                  "detail": st.get("_error") or "Run START_HERE to launch the demo."}
    elif m0 == "done":
        launch = {"status": "launched", "label": "Launched", "detail": f"Launched {st.get('created_at', '')[:10]}"}
    elif m0 == "failed":
        launch = {"status": "failed", "label": "Launch failed", "detail": (st_missions.get("M0") or {}).get("detail")}
    else:
        launch = {"status": "in_progress", "label": "Launch in progress",
                  "detail": "The launch job is building the demo; this page updates as missions are verified."}
    return {
        "launch": launch,
        "missions": missions,
        "missions_done": done,
        "missions_total": len(missions),
        "links": links(st),
        "state": {"path": s.state_path, "updated_at": st.get("updated_at"), "created_at": st.get("created_at"),
                  "owner": st.get("owner"), "demo_id": st.get("demo_id") or s.demo_id,
                  "missing": bool(st.get("_missing"))},
        "lakebase": {"project": (res.get("lakebase") or {}).get("project") or s.lakebase_project,
                     "database": s.pg_database, "synced_table": state.synced_table(),
                     "ops": {k: lakebase.status.get(k) for k in ("ops_ready", "can_write_orders", "error", "role")}},
    }


def links(st: dict | None = None) -> list[dict]:
    s = settings()
    if s.mock:
        return mock.links()
    st = st if st is not None else state.load()
    res = state.resources(st)
    out: list[dict] = []

    def add(group: str, label: str, path: str | None, ident: str | None = None, kind: str = "link") -> None:
        if path:
            out.append({"group": group, "label": label, "url": ui_url(path), "id": ident, "kind": kind})

    if s.has_schema:
        add("Data", f"Schema {s.catalog}.{s.schema}", f"/explore/data/{s.catalog}/{s.schema}", s.plain(""), "schema")
    pid = s.pipeline_id or res.get("pipeline_id")
    add("Data", "Pipeline · launchpad-medallion", f"/pipelines/{pid}" if pid else None, pid, "pipeline")
    for key, label in (("launch", "Job · launch"), ("daily", "Job · daily"), ("warehouse_fit", "Job · warehouse fit"),
                       ("evening_guard", "Job · evening guard"), ("pulse", "Job · pulse (steady pace)")):
        jid = state.job_id(key) if key in ("daily", "warehouse_fit") else (res.get("jobs") or {}).get(key)
        add("Jobs", label, f"/jobs/{jid}" if jid else None, str(jid) if jid else None, "job")
    sql_id = s.sql_warehouse_id or res.get("sql_warehouse_id")
    rt_id = s.rt_warehouse_id or res.get("rt_warehouse_id")
    add("Warehousing", "Serverless SQL warehouse", f"/sql/warehouses/{sql_id}" if sql_id else None, sql_id,
        "warehouse")
    add("Warehousing", "Lakehouse//RT warehouse", f"/sql/warehouses/{rt_id}" if rt_id else None, rt_id, "warehouse")
    for key, label in (("executive", "Dashboard · Executive Overview"), ("finops", "Dashboard · FinOps & Spend"),
                       ("warehouse_fit", "Dashboard · Warehouse Fit")):
        did = state.dashboard_id(key)
        add("BI & AI", label, f"/dashboardsv3/{did}/published" if did else None, did, "dashboard")
    gid = state.genie_space_id()
    add("BI & AI", "Genie Agent · Lakeshore Analyst",f"/genie/rooms/{gid}" if gid else None, gid, "genie")
    project = (res.get("lakebase") or {}).get("project") or s.lakebase_project
    add("Lakebase", f"Lakebase project · {project}", f"/lakebase/projects/{project}", project, "lakebase")
    app = res.get("app") or {}
    if app.get("url"):
        out.append({"group": "Apps", "label": f"App · {app.get('name') or s.app_name}", "url": app["url"],
                    "id": app.get("name"), "kind": "app"})
    add("Apps", "Apps list (start/stop)", f"/apps/{s.app_name}", s.app_name, "app")
    return out


# ---- Spend meter (Serverless SQL, page load only, cached ≥ 10 min) -----------------------------------------
def _spend_query() -> dict:
    s = settings()
    if s.mock:
        return mock.spend()
    if not (s.sql_warehouse_id and s.has_schema):
        return {"available": False, "message": "No Serverless SQL warehouse configured"}

    def usage():
        # fin_usage_daily holds ALL workspace usage; demo spend = attributed rows only (CONTRACTS, FinOps).
        return execute(
            s.sql_warehouse_id,
            f"SELECT usage_date, module, sum(usd) AS usd, sum(dbus) AS dbus FROM {s.fq('fin_usage_daily')} "
            "WHERE attributed_by <> 'none' GROUP BY usage_date, module ORDER BY usage_date",
            timeout_s=55,
        )

    def plan():
        try:
            return execute(s.sql_warehouse_id,
                           f"SELECT day_index, planned_cumulative_usd FROM {s.fq('fin_budget_plan')} "
                           "WHERE bucket = 'TOTAL' ORDER BY day_index", timeout_s=55).rows
        except SqlError:
            return []

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_usage, f_plan = ex.submit(usage), ex.submit(plan)
        try:
            res = f_usage.result()
        except SqlError as exc:
            if exc.missing_table:
                return {"available": False, "message": "Cost data appears after the first daily run"}
            return {"available": False, "message": f"Spend query failed: {str(exc)[:200]}",
                    "permission": exc.permission}
        plan_rows = f_plan.result()
    rows = res.dicts()
    if not rows:
        return {"available": False, "message": "Cost data appears after the first daily run"}
    by_day: dict[str, float] = {}
    by_module: dict[str, float] = {}
    total = dbus = 0.0
    for r in rows:
        usd = float(r.get("usd") or 0)
        day = str(r.get("usage_date"))[:10]
        mod = r.get("module") or "other"
        by_day[day] = by_day.get(day, 0.0) + usd
        by_module[mod] = by_module.get(mod, 0.0) + usd
        total += usd
        dbus += float(r.get("dbus") or 0)
    days = sorted(by_day)
    today = dt.datetime.now(dt.timezone.utc).date()
    launch = None
    created = (state.load() or {}).get("created_at")
    try:
        launch = dt.date.fromisoformat(str(created)[:10]) if created else None
    except ValueError:
        launch = None
    start = min([d for d in (launch, dt.date.fromisoformat(days[0])) if d])
    elapsed = max(1, (today - start).days + 1)
    recent = [by_day.get(str(today - dt.timedelta(days=i)), 0.0) for i in range(1, 8)]
    recent = [v for v in recent if v] or [by_day[d] for d in days[-7:]]
    run_rate = sum(recent) / len(recent) if recent else 0.0
    projected = total + run_rate * max(0, 30 - elapsed)
    plan_map = {int(r[0]): float(r[1] or 0) for r in plan_rows if r and r[0] is not None}
    plan_to_date = plan_map.get(min(elapsed, max(plan_map) if plan_map else 0)) if plan_map else None
    return {
        "available": True,
        "total_usd": round(total, 2),
        "dbus": round(dbus, 1),
        "budget_usd": s.budget_usd,
        "pct": round(100 * total / s.budget_usd, 1) if s.budget_usd else None,
        "first_date": days[0],
        "last_date": days[-1],
        "days_elapsed": elapsed,
        "run_rate_usd_per_day": round(run_rate, 2),
        "projected_30d_usd": round(projected, 2),
        "plan_to_date_usd": round(plan_to_date, 2) if plan_to_date is not None else None,
        "by_module": [{"module": k, "usd": round(v, 2)} for k, v in sorted(by_module.items(), key=lambda kv: -kv[1])],
        "by_day": [{"date": d, "usd": round(by_day[d], 2)} for d in days[-30:]],
        "query_ms": round(res.elapsed_ms),
    }


def spend(force: bool = False) -> dict:
    s = settings()
    val, at = _cached("spend", s.spend_cache_s, _spend_query, force=force)
    return {**val, "cached_at": _iso(at), "cache_minutes": s.spend_cache_s // 60}


# ---- Dashboards ---------------------------------------------------------------------------------------------
DASHBOARDS = (("executive", "Executive Overview"), ("finops", "FinOps & Spend"), ("warehouse_fit", "Warehouse Fit"))


def _published(did: str) -> bool | None:
    def check():
        try:
            api("GET", f"/api/2.0/lakeview/dashboards/{did}/published", timeout=15, retries=0)
            return True
        except DbxError as exc:
            if exc.not_found:
                return False
            return None  # unknown (e.g. the app SP can't read it; the viewer may still be able to)
    val, _ = _cached(f"published:{did}", 300, check)
    return val if isinstance(val, bool) else None


def dashboards() -> list[dict]:
    s = settings()
    out = []
    wsid = workspace_id() if not s.mock else "1234567890"
    h = host() if not s.mock else "https://example.cloud.databricks.com"
    for key, title in DASHBOARDS:
        did = state.dashboard_id(key) if not s.mock else mock.DASHBOARD_IDS.get(key)
        item: dict[str, Any] = {"key": key, "title": f"Launchpad · {title}", "id": did}
        if did:
            item.update(
                embed_url=f"{h}/embed/dashboardsv3/{did}?o={wsid}",
                open_url=f"{h}/dashboardsv3/{did}/published?o={wsid}",
                published=None if s.mock else _published(did),
            )
        out.append(item)
    return out


# ---- Warehouse Fit ------------------------------------------------------------------------------------------
REC_COLS = ("run_id, archetype, category, sql_p50_ms, rt_p50_ms, sql_p90_ms, rt_p90_ms, speedup_p50, "
            "recommendation, reason")


def _fit_query() -> dict:
    s = settings()
    if s.mock:
        return mock.fit_overview()
    if not (s.sql_warehouse_id and s.has_schema):
        return {"available": False, "message": "No Serverless SQL warehouse configured"}

    def runs():
        return execute(s.sql_warehouse_id,
                       f"SELECT run_id, mode, started_at, finished_at, verdict, summary FROM {s.fq('fit_runs')} "
                       "ORDER BY started_at DESC NULLS LAST LIMIT 5", timeout_s=55).dicts()

    def recs():
        return execute(s.sql_warehouse_id,
                       f"SELECT {REC_COLS} FROM {s.fq('fit_recommendations')} WHERE run_id = "
                       f"(SELECT max_by(run_id, started_at) FROM {s.fq('fit_runs')}) "
                       "ORDER BY speedup_p50 DESC NULLS LAST LIMIT 200", timeout_s=55).dicts()

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_runs, f_recs = ex.submit(runs), ex.submit(recs)
        try:
            run_rows = f_runs.result()
        except SqlError as exc:
            if exc.missing_table:
                return {"available": False, "message": "No benchmark yet"}
            return {"available": False, "message": f"Query failed: {str(exc)[:200]}"}
        try:
            rec_rows = f_recs.result()
        except SqlError as exc:
            rec_rows = []
            if not exc.missing_table:
                log.info("fit recommendations query failed: %s", exc)
    if not run_rows and not rec_rows:
        return {"available": False, "message": "No benchmark yet"}
    return {"available": True, "runs": run_rows, "recommendations": rec_rows,
            "latest": run_rows[0] if run_rows else None}


def fit(force: bool = False) -> dict:
    s = settings()
    val, at = _cached("fit", s.fit_cache_s, _fit_query, force=force)
    out = {**val, "cached_at": _iso(at)}
    jid = state.job_id("warehouse_fit") if not s.mock else "999"
    out["job"] = {"id": jid, "url": ui_url(f"/jobs/{jid}") if (jid and not s.mock) else None}
    did = state.dashboard_id("warehouse_fit") if not s.mock else mock.DASHBOARD_IDS["warehouse_fit"]
    out["dashboard_url"] = ui_url(f"/dashboardsv3/{did}/published") if (did and not s.mock) else None
    return out


def _run_view(r: dict) -> dict:
    st = r.get("state") or {}
    status = r.get("status") or {}
    return {
        "run_id": r.get("run_id"),
        "life_cycle_state": st.get("life_cycle_state") or status.get("state"),
        "result_state": st.get("result_state") or (status.get("termination_details") or {}).get("code"),
        "message": st.get("state_message") or (status.get("termination_details") or {}).get("message"),
        "url": r.get("run_page_url"),
        "start_time": r.get("start_time"),
        "end_time": r.get("end_time"),
    }


def fit_run_now() -> dict:
    s = settings()
    if s.mock:
        return mock.fit_run_now()
    jid = state.job_id("warehouse_fit")
    if not jid:
        raise ValueError("The Warehouse Fit job isn't configured (LP_FIT_JOB_ID)")
    active = api("GET", "/api/2.2/jobs/runs/list", params={"job_id": jid, "active_only": "true", "limit": 1})
    if active.get("runs"):
        return {"already_running": True, **_run_view(active["runs"][0])}
    d = api("POST", "/api/2.2/jobs/run-now", body={"job_id": int(jid)}, timeout=30)
    invalidate("fit")
    r = api("GET", "/api/2.2/jobs/runs/get", params={"run_id": d["run_id"]})
    return {"already_running": False, **_run_view(r)}


def fit_run_status(run_id: int) -> dict:
    s = settings()
    if s.mock:
        return mock.fit_run_status(run_id)
    r = _run_view(api("GET", "/api/2.2/jobs/runs/get", params={"run_id": run_id}))
    if r.get("life_cycle_state") in ("TERMINATED", "INTERNAL_ERROR", "SKIPPED"):
        invalidate("fit")
    return r


def fit_active_run() -> dict | None:
    s = settings()
    if s.mock:
        return None
    jid = state.job_id("warehouse_fit")
    if not jid:
        return None
    try:
        d = api("GET", "/api/2.2/jobs/runs/list", params={"job_id": jid, "active_only": "true", "limit": 1})
    except DbxError:
        return None
    runs = d.get("runs") or []
    return _run_view(runs[0]) if runs else None


# ---- config for the UI --------------------------------------------------------------------------------------
def ui_config(user: dict) -> dict:
    s = settings()
    gid = state.genie_space_id() if not s.mock else "mock-space"
    return {
        "app_name": s.app_name,
        "title": "Lakeshore Outfitters · Launchpad Ops Console",
        "mock": s.mock,
        "in_app": s.in_app,
        "workspace_host": host() if not s.mock else "https://example.cloud.databricks.com",
        "workspace_id": workspace_id() if not s.mock else "1234567890",
        "catalog": s.catalog, "schema": s.schema, "demo_id": s.demo_id,
        "budget_usd": s.budget_usd,
        "idle_stop_minutes": activity.idle_limit_minutes(),
        "self_stop": s.self_stop,
        "chat_model": s.chat_model, "fast_model": s.fast_model,
        "genie_space_id": gid,
        "warehouses": {"sql": s.sql_warehouse_id, "rt": s.rt_warehouse_id},
        "zerobus": zerobus.describe(),
        "lakebase": {"configured": lakebase.configured(), "endpoint": s.endpoint_name, "database": s.pg_database},
        "user": user,
    }


def warehouses_summary() -> dict:
    s = settings()
    if s.mock:
        return mock.engines_status()
    return {k: (warehouse_info(w) if w else None) for k, w in (("sql", s.sql_warehouse_id), ("rt", s.rt_warehouse_id))}
