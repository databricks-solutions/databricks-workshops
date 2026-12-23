"""Mission verification: checkpoint framework, M0 checks, state recording and the Launch card.

Adding a mission later (M1..M17) is one decorator per check:

    @check("M1", "pipeline_has_bronze", "Bronze tables have rows")
    def _(ctx: Ctx) -> CheckResult: ...

Checks must be read-only. The runner records PASS/WARN/FAIL per check into state `missions`
(`done` when every check passed, `failed` when any failed, `pending` otherwise) and prints a Launch card.
"""

from __future__ import annotations

import concurrent.futures as cf
import html
from collections.abc import Callable
from dataclasses import dataclass, field

from . import api, log, naming
from . import state as state_mod

PASS, WARN, FAIL = "pass", "warn", "fail"


@dataclass
class CheckResult:
    status: str  # pass | warn | fail
    detail: str = ""


@dataclass
class Check:
    id: str
    mission: str
    description: str
    fn: Callable[[Ctx], CheckResult]


@dataclass
class Ctx:
    w: object
    cfg: object
    state: dict
    host: str = ""
    cache: dict = field(default_factory=dict)

    @property
    def res(self) -> dict:
        return self.state.get("resources", {}) or {}

    def table(self, name: str) -> str:
        return self.cfg.table_plain(name)

    def sql(self, statement: str):
        wid = getattr(self.cfg, "sql_warehouse_id", "") or self.res.get("sql_warehouse_id")
        return api.run_sql(self.w, wid, statement, raise_on_error=False)


REGISTRY: dict[str, list[Check]] = {}


def check(mission: str, check_id: str, description: str):
    def deco(fn: Callable[[Ctx], CheckResult]):
        REGISTRY.setdefault(mission, []).append(Check(check_id, mission, description, fn))
        return fn

    return deco


def _ok(detail: str = "") -> CheckResult:
    return CheckResult(PASS, detail)


def _warn(detail: str) -> CheckResult:
    return CheckResult(WARN, detail)


def _fail(detail: str) -> CheckResult:
    return CheckResult(FAIL, detail)


# ---------------------------------------------------------------- M0 launch checks --------------------------------------
M0_TABLES_MUST_HAVE_ROWS = (
    "bronze_customers", "bronze_products", "bronze_stores", "bronze_orders", "bronze_clickstream", "bronze_tickets",
    "silver_customers", "silver_products", "silver_stores", "silver_orders", "silver_order_items",
    "silver_clickstream", "silver_tickets",
    "gold_sales_lines", "gold_daily_sales", "gold_customer_360", "gold_product_performance", "gold_funnel_daily",
    "gold_ticket_insights", "gold_store_daily",
)
M0_TABLES_MAY_BE_EMPTY = ("bronze_app_events", "silver_app_orders", "lb_app_orders", "ops_daily_brief")
M0_VOLUMES = ("landing", "reports", "state")
M0_JOBS = ("setup", "launch", "daily", "warehouse_fit", "evening_guard", "pulse")
M0_DASHBOARDS = ("executive", "finops", "warehouse_fit")
M0_ALERTS = ("Spend 50%", "Spend 80%", "Spend 100%", "Revenue drop", "Sentiment spike", "Data quality")


@check("M0", "schema_and_volumes", "Schema and volumes exist")
def _m0_schema(ctx: Ctx) -> CheckResult:
    try:
        ctx.w.schemas.get(f"{ctx.cfg.catalog}.{ctx.cfg.schema}")
    except Exception as exc:
        return _fail(f"schema missing: {exc}")
    missing = []
    for v in M0_VOLUMES:
        try:
            ctx.w.volumes.read(f"{ctx.cfg.catalog}.{ctx.cfg.schema}.{v}")
        except Exception:
            missing.append(v)
    return _fail(f"volumes missing: {missing}") if missing else _ok("landing, reports, state")


@check("M0", "contract_tables", "Every contract table exists and has rows")
def _m0_tables(ctx: Ctx) -> CheckResult:
    rows = ctx.sql(
        "SELECT table_name FROM system.information_schema.tables "
        f"WHERE table_catalog = '{ctx.cfg.catalog}' AND table_schema = '{ctx.cfg.schema}'"
    )
    if not rows.ok:
        return _fail(f"information_schema query failed: {rows.error}")
    present = {r[0] for r in rows.rows}
    missing = [t for t in M0_TABLES_MUST_HAVE_ROWS if t not in present]
    if missing:
        return _fail(f"missing tables: {', '.join(missing)}")
    empty = []
    for t in M0_TABLES_MUST_HAVE_ROWS:
        res = ctx.sql(f"SELECT count(*) FROM {ctx.table(t)} LIMIT 1")
        if not res.ok or not res.scalar():
            empty.append(t)
    return _fail(f"empty tables: {', '.join(empty)}") if empty else _ok(f"{len(M0_TABLES_MUST_HAVE_ROWS)} tables with rows")


@check("M0", "pipeline_last_update", "Pipeline last update COMPLETED")
def _m0_pipeline(ctx: Ctx) -> CheckResult:
    pid = ctx.res.get("pipeline_id")
    if not pid:
        return _fail("pipeline_id not in state")
    try:
        updates = list(ctx.w.pipelines.list_updates(pid, max_results=1).updates or [])
    except Exception as exc:
        return _fail(f"list_updates failed: {exc}")
    if not updates:
        return _fail("pipeline has never run")
    st = str(updates[0].state.value if updates[0].state else "UNKNOWN")
    return _ok(f"update {updates[0].update_id} {st}") if st == "COMPLETED" else _fail(f"last update {st}")


@check("M0", "warehouses", "Serverless SQL and Lakehouse//RT warehouses exist (RT is REALTIME)")
def _m0_warehouses(ctx: Ctx) -> CheckResult:
    out = []
    for key, label in (("sql_warehouse_id", "sql"), ("rt_warehouse_id", "rt")):
        wid = ctx.res.get(key)
        if not wid:
            return _fail(f"{label} warehouse missing from state")
        try:
            wh = ctx.w.warehouses.get(wid)
        except Exception as exc:
            return _fail(f"{label} warehouse {wid}: {exc}")
        out.append(f"{label}={wh.name}:{wh.warehouse_type.value if wh.warehouse_type else '?'}")
        if label == "rt" and (not wh.warehouse_type or wh.warehouse_type.value != "REALTIME"):
            return _fail(f"RT warehouse is {wh.warehouse_type}")
    return _ok(", ".join(out))


@check("M0", "jobs_exist", "All five jobs exist")
def _m0_jobs(ctx: Ctx) -> CheckResult:
    missing = []
    for key in M0_JOBS:
        jid = (ctx.res.get("jobs") or {}).get(key)
        if not jid:
            missing.append(key)
            continue
        try:
            ctx.w.jobs.get(int(jid))
        except Exception:
            missing.append(key)
    return _fail(f"missing jobs: {missing}") if missing else _ok(", ".join(M0_JOBS))


@check("M0", "app_running", "App exists, RUNNING and has a URL")
def _m0_app(ctx: Ctx) -> CheckResult:
    name = (ctx.res.get("app") or {}).get("name") or ctx.cfg.app_name
    app = api.get_or_none(ctx.w, f"/api/2.0/apps/{name}")
    if not app:
        return _fail(f"app {name} not found")
    state = str(((app.get("compute_status") or {}).get("state")) or "").upper()
    if not app.get("url"):
        return _fail("app has no URL yet")
    deploy = str(((app.get("active_deployment") or {}).get("status") or {}).get("state") or "").upper()
    if deploy and deploy != "SUCCEEDED":
        return _fail(f"app deployment {deploy}")
    if state == "ACTIVE":
        return _ok(app["url"])
    if state in ("STOPPED", "STOPPING", "STARTING"):  # the app sleeps after LP_IDLE_STOP_MINUTES idle (by design)
        return _ok(f"{app['url']} (sleeping to save cost — Start it from Compute → Apps)")
    return _fail(f"app compute {state or 'UNKNOWN'}")


@check("M0", "dashboards_published", "Executive, FinOps and Warehouse Fit dashboards exist and are published")
def _m0_dashboards(ctx: Ctx) -> CheckResult:
    missing = []
    for key in M0_DASHBOARDS:
        did = (ctx.res.get("dashboards") or {}).get(key)
        if not did or not api.get_or_none(ctx.w, f"/api/2.0/lakeview/dashboards/{did}"):
            missing.append(key)
            continue
        if not api.get_or_none(ctx.w, f"/api/2.0/lakeview/dashboards/{did}/published"):
            missing.append(f"{key}(unpublished)")
    return _fail(f"dashboards: {missing}") if missing else _ok("3 dashboards published")


@check("M0", "genie_space", "Genie Agent exists (created by the deploy)")
def _m0_genie(ctx: Ctx) -> CheckResult:
    sid = ctx.res.get("genie_space_id")
    if not sid:
        return _fail("genie_space_id not in state")
    return _ok(sid) if api.get_or_none(ctx.w, f"/api/2.0/genie/spaces/{sid}") else _fail("genie space not found")


@check("M0", "alerts", "Spend alerts exist")
def _m0_alerts(ctx: Ctx) -> CheckResult:
    names = set()
    token = None
    for _ in range(50):
        resp = api.call(ctx.w, "GET", "/api/2.0/alerts", query={"page_token": token} if token else None) or {}
        names |= {a.get("display_name", "") for a in resp.get("alerts", []) or []}
        token = resp.get("next_page_token")
        if not token:
            break
    # match on the prefix: a deployed alert is "[e2e_quickstart] Quickstart · <what>"
    missing = [a for a in M0_ALERTS if not any(n.startswith(naming.alert_name(a)) for n in names)]
    return _warn(f"missing alerts: {missing}") if missing else _ok(f"{len(M0_ALERTS)} alerts present")


@check("M0", "lakebase", "Lakebase project, branch and endpoint exist; synced table registered")
def _m0_lakebase(ctx: Ctx) -> CheckResult:
    lb = ctx.res.get("lakebase") or {}
    project = lb.get("project") or ctx.cfg.lakebase_project
    if not api.get_or_none(ctx.w, f"/api/2.0/postgres/projects/{project}"):
        return _fail(f"project {project} not found")
    branch = lb.get("branch") or naming.LAKEBASE_BRANCH
    if not api.get_or_none(ctx.w, f"/api/2.0/postgres/projects/{project}/branches/{branch}"):
        return _fail(f"branch {branch} not found")
    synced = [e for e in ctx.state.get("registry", []) if e.get("type") == "synced_table"]
    if not synced:
        return _fail("no synced_table in registry")
    try:
        ctx.w.tables.get(synced[0]["id"])
    except Exception as exc:
        return _fail(f"synced table {synced[0]['id']} missing: {exc}")
    return _ok(f"{project}/{branch}, synced {synced[0]['id']}")


@check("M0", "genie_code_skills", "The launchpad-* Genie Code skills are in the deployed files")
def _m0_skills(ctx: Ctx) -> CheckResult:
    # Nothing is installed: Genie Code loads the skills straight from the Git folder (Customizations → Skills → Add
    # from workspace folder → <git folder>/e2e_quickstart/.agents/skills). Registered folders are a per-user setting
    # that the API doesn't expose, so this only checks that the skills shipped with the deployment.
    root = f"{ctx.cfg.files_root}/.agents/skills" if ctx.cfg.files_root else ""
    if not root:
        return _warn("files_root unknown: can't list the skills")
    try:
        names = {o.path.rsplit("/", 1)[-1] for o in ctx.w.workspace.list(root)}
    except Exception as exc:
        return _warn(f"{root} not readable: {exc}")
    found = sorted(n for n in names if n.startswith(naming.SKILL_PREFIX))
    if not found:
        return _fail(f"no launchpad-* skills in {root}")
    return _ok(f"{len(found)} skills; add your Git folder's e2e_quickstart/.agents/skills in Genie Code → "
               "Customizations → Skills")


@check("M0", "state_complete", "State file has every M0 resource")
def _m0_state(ctx: Ctx) -> CheckResult:
    res = ctx.res
    need = {
        "sql_warehouse_id": res.get("sql_warehouse_id"),
        "rt_warehouse_id": res.get("rt_warehouse_id"),
        "pipeline_id": res.get("pipeline_id"),
        "genie_space_id": res.get("genie_space_id"),
        "app.url": (res.get("app") or {}).get("url"),
        "lakebase.project": (res.get("lakebase") or {}).get("project"),
    }
    need.update({f"jobs.{k}": (res.get("jobs") or {}).get(k) for k in M0_JOBS})
    need.update({f"dashboards.{k}": (res.get("dashboards") or {}).get(k) for k in M0_DASHBOARDS})
    missing = [k for k, v in need.items() if not v]
    return _fail(f"state missing: {missing}") if missing else _ok("complete")


# ---------------------------------------------------------------- runner -------------------------------------------------
def evaluate_checks(checks: list[Check], ctx: Ctx, parallel: int = 6) -> list[dict]:
    """Run checks (in parallel). A check that raises is recorded as a failure, never a silent pass."""

    def _run(c: Check) -> dict:
        try:
            res = c.fn(ctx)
        except Exception as exc:
            res = _fail(f"{type(exc).__name__}: {str(exc)[:200]}")
        return {"id": c.id, "description": c.description, "status": res.status, "detail": res.detail}

    if not checks:
        return []
    with cf.ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(_run, checks))


def mission_status(rows: list[dict]) -> tuple[str, str]:
    """(status, detail) for the state `missions` entry."""
    failed = [r for r in rows if r["status"] == FAIL]
    status = "failed" if failed else ("done" if rows else "pending")
    passed = sum(r["status"] == PASS for r in rows)
    return status, f"{passed}/{len(rows)} pass; {len(failed)} fail"


def merge_mission_result(s: dict, mission: str, status: str, detail: str, rows: list[dict]) -> str:
    """Record a checkpoint result in the state dict; returns the mission's effective status.
    M0 is a live health check. M1+ are achievements: once a checkpoint passed it stays done (e.g. the revenue alert
    is TRIGGERED only until the next normal day), and later results are kept under `last_check`."""
    prev = (s.get("missions") or {}).get(mission) or {}
    if mission != "M0" and prev.get("status") == "done" and status != "done":
        prev["last_check"] = {"status": status, "detail": detail, "at": state_mod.now_iso()}
        s["missions"][mission] = prev
        return "done"
    state_mod.set_mission(s, mission, status, detail)
    s["missions"][mission]["checks"] = rows
    if mission == "M0" and status == "done" and not s.get("launch_complete_at"):
        s["launch_complete_at"] = s["missions"][mission]["verified_at"]   # the daily job's gate opens from here
    if prev.get("status") == "done" and prev.get("first_done_at"):
        s["missions"][mission]["first_done_at"] = prev["first_done_at"]
    elif status == "done":
        s["missions"][mission]["first_done_at"] = s["missions"][mission]["verified_at"]
    return status


def run_mission(w, cfg, mission: str = "M0", *, host: str = "", save: bool = True, parallel: int = 6) -> dict:
    st = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    ctx = Ctx(w=w, cfg=cfg, state=st, host=host or (w.config.host or ""))
    checks = REGISTRY.get(mission, [])
    rows = evaluate_checks(checks, ctx, parallel)
    status, detail = mission_status(rows)
    if save:
        out: dict = {}
        state_mod.update(w, cfg.catalog, cfg.schema,
                         lambda s: out.update(status=merge_mission_result(s, mission, status, detail, rows)))
        status = out.get("status", status)
    return {"mission": mission, "status": status, "detail": detail, "checks": rows,
            "card_html": launch_card_html(ctx, host or (w.config.host or ""))}


MISSION_IDS = tuple(f"M{i}" for i in range(1, 17))


def track_missions(w, cfg, missions=MISSION_IDS, *, host: str = "", parallel: int = 6) -> dict[str, dict]:
    """Daily progress tracker for Mission Control: re-check M1–M16 in one pass and tick off the ones that pass.
    Missions that don't pass yet are left as they are (never marked failed — the user may not have started them)."""
    st = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    ctx = Ctx(w=w, cfg=cfg, state=st, host=host or (w.config.host or ""))
    flat = [(m, c) for m in missions for c in REGISTRY.get(m, [])]
    rows = evaluate_checks([c for _, c in flat], ctx, parallel)
    by_mission: dict[str, list[dict]] = {}
    for (m, _), row in zip(flat, rows):
        by_mission.setdefault(m, []).append(row)
    out: dict[str, dict] = {}

    def _apply(st2: dict) -> None:
        for m, mrows in by_mission.items():
            status, detail = mission_status(mrows)
            if status == "done":
                status = merge_mission_result(st2, m, status, detail, mrows)
            else:
                status = ((st2.get("missions") or {}).get(m) or {}).get("status", "todo")
            out[m] = {"status": status, "detail": "; ".join(r["detail"] for r in mrows)}

    state_mod.update(w, cfg.catalog, cfg.schema, _apply)
    return out


def launch_card_html(ctx: Ctx, host: str) -> str:
    res = ctx.res
    host = host.rstrip("/")
    app = (res.get("app") or {})
    links = []
    if app.get("url"):
        links.append(("Mission Control (app)", app["url"]))
    for key, did in (res.get("dashboards") or {}).items():
        links.append((f"Dashboard: {key}", f"{host}/dashboardsv3/{did}"))
    if res.get("genie_space_id"):
        links.append(("Genie space", f"{host}/genie/rooms/{res['genie_space_id']}"))
    for key, jid in (res.get("jobs") or {}).items():
        if jid:
            links.append((f"Job: {key}", f"{host}/#job/{jid}"))
    if res.get("pipeline_id"):
        links.append(("Pipeline", f"{host}/#joblist/pipelines/{res['pipeline_id']}"))
    for key in ("sql_warehouse_id", "rt_warehouse_id"):
        if res.get(key):
            links.append((f"Warehouse: {key.split('_')[0]}", f"{host}/sql/warehouses/{res[key]}"))
    state_path = state_mod.state_path(ctx.cfg.catalog, ctx.cfg.schema)
    links.append(("State file", f"{host}/explore/data/volumes/{ctx.cfg.catalog}/{ctx.cfg.schema}/state"))
    items = "".join(f'<li><a href="{html.escape(u)}" target="_blank">{html.escape(t)}</a></li>' for t, u in links)
    return (
        "<div style='font-family:sans-serif'>"
        f"<h2>Lakeshore Outfitters · Quickstart launch card</h2>"
        f"<p>demo <b>{html.escape(ctx.cfg.demo_id)}</b> · schema <code>{html.escape(ctx.cfg.catalog)}.{html.escape(ctx.cfg.schema)}</code>"
        f" · state <code>{html.escape(state_path)}</code></p>"
        f"<ul>{items}</ul>"
        "<p>Docs: README.md, docs/MISSIONS.md, docs/TEARDOWN.md</p></div>"
    )


def print_report(report: dict) -> None:
    log.banner(f"{report['mission']} · {report['status']} · {report['detail']}")
    for r in report["checks"]:
        sym = {"pass": "✔", "warn": "⚠", "fail": "✖"}.get(r["status"], "?")
        print(f"{sym} {r['id']:<24} {r['description']}\n    {r['detail']}")


# Mission checks M1–M16 register themselves on import (kept in a separate module for readability).
from . import missions as _missions  # noqa: E402,F401
