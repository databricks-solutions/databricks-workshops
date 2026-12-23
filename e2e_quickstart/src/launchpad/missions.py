"""Checkpoints for missions M1–M16 (docs/MISSIONS.md). Registered into launchpad.verify's REGISTRY on import.

Every check is read-only and defensive: an unexpected API shape yields WARN with a hint, never a crash.
M17 (teardown) is verified by the TEARDOWN notebook itself (the state file is gone afterwards).
"""

from __future__ import annotations

import datetime as dt
import json
import os

from . import api, naming
from .verify import CheckResult, Ctx, _fail, _ok, _warn, check


def _count(ctx: Ctx, sql: str) -> int | None:
    r = ctx.sql(sql)
    if not r.ok:
        return None
    try:
        return int(r.scalar() or 0)
    except (TypeError, ValueError):
        return None


def _table_exists(ctx: Ctx, name: str) -> bool:
    try:
        ctx.w.tables.get(ctx.table(name))
        return True
    except Exception:
        return False


def _recent(ts: str | None, days: int) -> bool:
    if not ts:
        return False
    try:
        t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return False
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return (dt.datetime.now(dt.timezone.utc) - t).days <= days


def _ws(ctx: Ctx) -> str:
    return str(ctx.state.get("workspace_id") or api.workspace_id(ctx.w) or "")


def _me(ctx: Ctx) -> str:
    if "me" not in ctx.cache:
        ctx.cache["me"] = api.current_user(ctx.w)
    return ctx.cache["me"]


# ---------------------------------------------------------------- Week 1
@check("M1", "app_ingestion", "Orders/events from the app reached the lakehouse (Lakebase export or Zerobus)")
def _m1(ctx: Ctx) -> CheckResult:
    events = _count(ctx, f"SELECT count(*) FROM {ctx.table('bronze_app_events')}") or 0
    orders = _count(ctx, f"SELECT count(*) FROM {ctx.table('lb_app_orders')}") or 0
    if events or orders:
        return _ok(f"{events} Zerobus events, {orders} Lakebase orders exported")
    return _fail("no app orders/events yet — place orders in the app (Live Orders), then run the daily job")


@check("M2", "pipeline_recent_update", "A pipeline update completed in the last 24 hours with data-quality metrics")
def _m2(ctx: Ctx) -> CheckResult:
    pid = ctx.res.get("pipeline_id")
    if not pid:
        return _fail("pipeline_id missing from state")
    resp = api.get_or_none(ctx.w, f"/api/2.0/pipelines/{pid}/updates", {"max_results": 10}) or {}
    recent = [u for u in resp.get("updates", []) if u.get("state") == "COMPLETED"
              and _recent(u.get("creation_time") and dt.datetime.fromtimestamp(
                  int(u["creation_time"]) / 1000, dt.timezone.utc).isoformat(), 1)]
    if not recent:
        return _fail("no COMPLETED update in the last 24 h — run the daily job (Run now)")
    dropped = _count(ctx, f"SELECT coalesce(sum(details:flow_progress.data_quality.dropped_records::bigint), 0) "
                          f"FROM event_log(TABLE({ctx.table('silver_orders')}))")
    return _ok(f"update {recent[0].get('update_id', '')[:8]} completed; {dropped or 0} rows dropped by expectations so far")


@check("M3", "genie_code_gold_table", "Genie Code added gold_customer_cohorts with rows")
def _m3(ctx: Ctx) -> CheckResult:
    if not _table_exists(ctx, "gold_customer_cohorts"):
        return _fail("gold_customer_cohorts not found — run prompt P3 with Genie Code")
    n = _count(ctx, f"SELECT count(*) FROM {ctx.table('gold_customer_cohorts')}")
    return _ok(f"{n} cohort rows") if n else _fail("gold_customer_cohorts is empty")


@check("M4", "daily_run_repaired", "A failed daily run was diagnosed and repaired")
def _m4(ctx: Ctx) -> CheckResult:
    job_id = (ctx.res.get("jobs") or {}).get("daily")
    if not job_id:
        return _fail("daily job id missing from state")
    runs = (api.get_or_none(ctx.w, "/api/2.2/jobs/runs/list", {"job_id": job_id, "limit": 25}) or {}).get("runs") or []
    for r in runs:
        # repair_history is only returned with include_history=true
        full = api.get_or_none(ctx.w, "/api/2.2/jobs/runs/get", {"run_id": r["run_id"], "include_history": "true"}) or {}
        if len(full.get("repair_history") or []) > 1:
            return _ok(f"run {r['run_id']} was repaired ({len(full['repair_history']) - 1} repair(s))")
    return _fail("no repaired daily run yet — run the daily job with scenario=outage, then Repair run")


# ---------------------------------------------------------------- Week 2
@check("M5", "metric_view_query", "You queried the metric view with MEASURE() on a SQL warehouse")
def _m5(ctx: Ctx) -> CheckResult:
    n = _count(ctx, f"""SELECT count(*) FROM system.query.history
        WHERE workspace_id = '{_ws(ctx)}' AND executed_by = '{_me(ctx)}'
          AND start_time >= current_timestamp() - INTERVAL 30 DAYS
          AND statement_text ILIKE '%measure(%' AND statement_text ILIKE '%mv_lakeshore_sales%'
          AND statement_text NOT ILIKE '%launchpad:%'""")
    if n is None:
        return _warn("couldn't read system.query.history (needs SELECT on system tables)")
    return _ok(f"{n} MEASURE() queries") if n else _fail("run a MEASURE() query on mv_lakeshore_sales in the SQL editor")


def _baseline_pages(ctx: Ctx) -> int:
    """Pages in the repo's executive dashboard (what launch deployed). Read from the workspace files (FUSE inside the
    workspace, the Workspace API elsewhere)."""
    root = (ctx.state.get("config") or {}).get("files_root") or ""
    path = os.path.join(root, "src", "dashboards", "executive.lvdash.json")
    try:
        with open(path) as fh:
            return len(json.load(fh).get("pages", []))
    except Exception:
        pass
    try:
        raw = ctx.w.workspace.download(path).read()
        return len(json.loads(raw).get("pages", []))
    except Exception:
        return 0


def _new_launchpad_dashboards(ctx: Ctx) -> list[str]:
    """`Quickstart · …` dashboards the user created (not the three the bundle deploys)."""
    ours = set((ctx.res.get("dashboards") or {}).values())
    names, token = [], None
    for _ in range(10):
        resp = api.get_or_none(ctx.w, "/api/2.0/lakeview/dashboards",
                               {"page_size": 100, **({"page_token": token} if token else {})}) or {}
        for d in resp.get("dashboards", []) or []:
            if (d.get("display_name") or "").startswith("Quickstart ·") and d.get("dashboard_id") not in ours \
                    and d.get("lifecycle_state") != "TRASHED":
                names.append(d["display_name"])
        token = resp.get("next_page_token")
        if not token:
            break
    return names


@check("M6", "dashboard_extended", "The executive dashboard was extended (or a new Quickstart dashboard exists)")
def _m6(ctx: Ctx) -> CheckResult:
    did = (ctx.res.get("dashboards") or {}).get("executive")
    if not did:
        return _fail("executive dashboard id missing from state")
    d = api.get_or_none(ctx.w, f"/api/2.0/lakeview/dashboards/{did}") or {}
    pages = len(json.loads(d.get("serialized_dashboard") or "{}").get("pages", []))
    base = _baseline_pages(ctx)
    if base and pages > base:
        return _ok(f"{pages} pages (was {base})")
    created = _new_launchpad_dashboards(ctx)
    if created:
        return _ok(f"new dashboard(s): {', '.join(created[:3])}")
    return _fail(f"{pages} pages — add a page with Genie Code (prompt P6) or create a `Quickstart · …` dashboard")


def _alert_triggered_in_daily(ctx: Ctx, task_key: str, runs: int = 25) -> bool:
    job_id = (ctx.res.get("jobs") or {}).get("daily")
    if not job_id:
        return False
    listing = api.get_or_none(ctx.w, "/api/2.2/jobs/runs/list",
                              {"job_id": job_id, "limit": runs, "expand_tasks": "true"}) or {}
    for r in listing.get("runs") or []:
        for t in r.get("tasks") or []:
            if t.get("task_key") == task_key and (t.get("state") or {}).get("result_state") == "SUCCESS":
                out = api.get_or_none(ctx.w, "/api/2.2/jobs/runs/get-output", {"run_id": t["run_id"]}) or {}
                if (out.get("alert_output") or {}).get("alert_state") == "TRIGGERED":
                    return True
    return False


@check("M7", "alert_and_genie", "The revenue-drop alert fired and the Genie space has conversations")
def _m7(ctx: Ctx) -> CheckResult:
    sid = ctx.res.get("genie_space_id")
    convs = (api.get_or_none(ctx.w, f"/api/2.0/genie/spaces/{sid}/conversations", {"page_size": 5}) or {}) if sid else {}
    has_conv = bool(convs.get("conversations"))
    fired = False
    token = None
    for _ in range(10):  # page through alerts looking for ours
        resp = api.get_or_none(ctx.w, "/api/2.0/alerts", {"page_size": 100, **({"page_token": token} if token else {})}) or {}
        for a in resp.get("results", []) or resp.get("alerts", []) or []:
            if (a.get("display_name") or "").startswith(naming.alert_name("Revenue drop")):
                ev = a.get("evaluation") or {}
                fired = fired or ev.get("state") == "TRIGGERED" or bool(ev.get("last_triggered_time") or
                                                                         a.get("trigger_time"))
        token = resp.get("next_page_token")
        if not token:
            break
    # The daily job evaluates the alerts with alert_task (their own schedules are paused); those evaluations are
    # recorded on the task run (alert_output.alert_state), not on the alert object.
    fired = fired or _alert_triggered_in_daily(ctx, "alert_revenue_drop")
    if fired and has_conv:
        return _ok("alert triggered; Genie space has conversations")
    missing = [m for m, ok in (("alert never triggered (run daily with scenario=revenue_dip)", fired),
                               ("no Genie conversations yet", has_conv)) if not ok]
    return _fail("; ".join(missing))


@check("M8", "warehouse_fit_runs", "A full synthetic Warehouse Fit run and a history run exist")
def _m8(ctx: Ctx) -> CheckResult:
    r = ctx.sql(f"SELECT mode, params_json FROM {ctx.table('fit_runs')}")
    if not r.ok:
        return _fail("fit_runs not found — run the Warehouse Fit job")
    full_syn = hist = False
    for mode, params in r.rows:
        try:
            quick = str(json.loads(params or "{}").get("quick", "false")).lower() == "true"
        except ValueError:
            quick = False
        full_syn |= mode in ("synthetic", "both") and not quick
        hist |= mode in ("history", "both")
    if full_syn and hist:
        return _ok("full synthetic + history runs present")
    return _fail(", ".join(x for x, ok in (("no full synthetic run (P8a)", full_syn), ("no history run (P8b)", hist))
                           if not ok))


# ---------------------------------------------------------------- Week 3
@check("M9", "lakebase_branch", "A Lakebase dev branch was created")
def _m9(ctx: Ctx) -> CheckResult:
    if any(e.get("type") == "lakebase_branch" for e in ctx.state.get("registry", [])):
        return _ok("branch registered in state")
    proj = (ctx.res.get("lakebase") or {}).get("project") or ctx.cfg.lakebase_project
    resp = api.get_or_none(ctx.w, f"/api/2.0/postgres/projects/{proj}/branches") or {}
    names = [b.get("name", "") for b in resp.get("branches", [])]
    others = [n for n in names if not n.endswith("/production")]
    return _ok(f"branches: {others}") if others else _fail("only the production branch exists — run prompt P9")


@check("M10", "app_used", "The Ops Console app was used in the last 7 days")
def _m10(ctx: Ctx) -> CheckResult:
    try:
        raw = ctx.w.files.download(f"{ctx.cfg.state_dir}/app_heartbeat.json").contents.read()
        hb = json.loads(raw)
    except Exception:
        return _fail("no app heartbeat yet — open the app")
    return _ok(f"last activity {hb.get('last_activity')}") if _recent(hb.get("last_activity"), 7) \
        else _fail(f"app last used {hb.get('last_activity')}")


@check("M11", "genie_code_job_task", "A Genie Code job task wrote the daily ops brief")
def _m11(ctx: Ctx) -> CheckResult:
    n = _count(ctx, f"SELECT count(*) FROM {ctx.table('ops_daily_brief')} WHERE source = 'genie_code_job_task'")
    if n is None:
        return _fail("ops_daily_brief not found")
    return _ok(f"{n} brief(s) from the job task") if n else _fail("add the Genie Code task to the daily job (P11)")


@check("M12", "ai_everywhere", "AI Functions enriched tickets; Foundation Model APIs were called")
def _m12(ctx: Ctx) -> CheckResult:
    enriched = _count(ctx, f"SELECT count(*) FROM {ctx.table('silver_tickets')} WHERE ai_sentiment IS NOT NULL") or 0
    if not enriched:
        return _fail("silver_tickets has no AI-enriched rows")
    # only the demo's own callers (you and the app's service principal) — the model endpoints are shared
    callers = [p for p in (_me(ctx), (ctx.res.get("app") or {}).get("sp_client_id")) if p]
    in_list = ", ".join("'" + p.replace("'", "") + "'" for p in callers)
    calls = _count(ctx, f"""SELECT count(*) FROM system.serving.endpoint_usage u
        JOIN system.serving.served_entities e USING (served_entity_id)
        WHERE u.request_time >= current_timestamp() - INTERVAL 30 DAYS
          AND e.endpoint_name IN ('{ctx.cfg.chat_model}', '{ctx.cfg.fast_model}')
          AND u.requester IN ({in_list})""")
    if calls is None:
        return _warn(f"{enriched} tickets enriched; couldn't read system.serving.* to confirm FMAPI calls")
    return _ok(f"{enriched} tickets enriched; {calls} FMAPI requests") if calls else \
        _warn(f"{enriched} tickets enriched; no FMAPI requests yet — try Ask AI in the app")


# ---------------------------------------------------------------- Week 4
@check("M13", "governance", "PII masks in place and classification/quality monitoring enabled")
def _m13(ctx: Ctx) -> CheckResult:
    masked = _count(ctx, f"""SELECT count(*) FROM system.information_schema.column_masks
        WHERE table_catalog = '{ctx.cfg.catalog}' AND table_schema = '{ctx.cfg.schema}'""")
    schema_full = f"{ctx.cfg.catalog}.{ctx.cfg.schema}"
    # Data Quality Monitoring (anomaly detection) is looked up per object: /monitors/schema/<schema uuid>
    sch = api.get_or_none(ctx.w, f"/api/2.1/unity-catalog/schemas/{schema_full}") or {}
    has_monitor = False
    if sch.get("schema_id"):
        try:
            has_monitor = api.get_or_none(ctx.w, f"/api/data-quality/v1/monitors/schema/{sch['schema_id']}") is not None
        except api.ApiError:
            has_monitor = False
    if masked and has_monitor:
        return _ok(f"{masked} masked columns; quality monitoring enabled")
    if masked:
        return _fail(f"{masked} masked columns; enable Data Quality Monitoring (or classification) on {schema_full}")
    return _warn("couldn't confirm column masks (needs information_schema access)")


@check("M14", "finops_history", "At least 7 days of attributed spend data")
def _m14(ctx: Ctx) -> CheckResult:
    days = _count(ctx, f"SELECT count(DISTINCT usage_date) FROM {ctx.table('fin_usage_daily')} WHERE attributed_by <> 'none'")
    if days is None:
        return _fail("fin_usage_daily not found — the daily cost guard hasn't run")
    return _ok(f"{days} days of spend data") if days >= 7 else _fail(f"{days} day(s) so far — come back after a week")


@check("M15", "byod_active", "Bring-your-own-data mode is active")
def _m15(ctx: Ctx) -> CheckResult:
    mode = (ctx.state.get("config") or {}).get("data_mode")
    return _ok("data_mode = byod") if mode == "byod" else _fail("still on synthetic data — run prompt P15 + byod_activate")


@check("M16", "double_click", "An optional-extras mission created its resource (model serving or Delta Sharing)")
def _m16(ctx: Ctx) -> CheckResult:
    done = sorted({e.get("type") for e in ctx.state.get("registry", []) if e.get("created_by") == "mission:M16"})
    return _ok(f"created: {', '.join(done)}") if done else _fail("run missions/M16a_model_serving.py or missions/M16b_delta_sharing.py")
