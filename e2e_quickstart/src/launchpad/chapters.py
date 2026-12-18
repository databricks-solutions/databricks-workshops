"""The guided build: the launch job in five chapters, run one at a time from START_HERE (docs/CONTRACTS.md §12).

Genie Code (skill `launchpad-start`) or the user runs a chapter's cell in START_HERE; `run(w, n)` starts that
chapter's tasks of `[e2e_quickstart] launchpad-01-launch` as a task subset (run-now `only`), waits, runs the chapter's
checkpoint and records the result in the state file under `chapters`. Running the whole launch job (Open in
Databricks, `bundle run launch`, the terminal CLI) still does all five in one go; chapters then report "already built".

`run` is idempotent: a chapter that's done is skipped (unless rerun=True), a run that's still going is attached to,
and a run that finished while nobody was watching is evaluated. Chapters run in order.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from . import context, launcher, naming
from . import state as state_mod
from . import verify
from .config import LaunchpadConfig

PRICE_NOTE = "list prices measured in a test workspace on AWS us-east-1, Dec 2026; yours may differ"


@dataclass(frozen=True)
class Chapter:
    n: int
    title: str
    tasks: tuple[str, ...]          # task keys of the launch job (resources/jobs.yml)
    minutes: str
    cost: str
    builds: str
    tour: tuple[str, ...]           # what to click and what to notice; {placeholders} come from links()
    checks: tuple[str, ...]         # check ids: M0's (verify.py) and the chapter checks below
    explore: tuple[str, ...]        # prompts/explore/<area>.md


CHAPTERS: tuple[Chapter, ...] = (
    Chapter(
        1, "Land the data", ("preflight", "bootstrap", "generate_history"), "≈ 8–10 min", "≈ $0.50",
        "Checks the workspace again (and turns on the safe previews if you're an admin), creates the ops tables, "
        "column masks and tags, then writes 90 days of synthetic Lakeshore Outfitters data — customers, products, "
        "stores, orders, clickstream and support tickets — as JSON/CSV files into the `landing` volume, one folder "
        "per entity and day. Nothing reads them yet: Auto Loader picks them up in chapter 2.",
        ("Open the landing volume ({landing}): one folder per entity, one sub-folder per day.",
         "Open a day of `orders`: raw JSON with nested line items — what a web shop or POS would export.",
         "`bronze_orders` ({bronze_orders}) already has today's rows from the deploy's setup run: note the "
         "`_source_file`, `_ingested_at` and `_rescued_data` columns (schema drift lands there, not in errors).",
         "The launch job run ({run}): three tasks of the launch job, run as a task subset."),
        ("schema_and_volumes", "history_landed"), ("01_ingestion",),
    ),
    Chapter(
        2, "Build the medallion", ("pipeline_full_refresh",), "≈ 17 min",
        "≈ $29 (≈ $28 of it is AI Functions enriching the last 7 days of support tickets in one batch; the bundle "
        "variable `ai_backfill_days=0` skips that)",
        "A full refresh of the Lakeflow Spark Declarative Pipeline `launchpad-medallion`: bronze (Auto Loader on the "
        "landing files) → silver (AUTO CDC, data-quality expectations, AI Functions on support tickets) → gold "
        "materialized views, over all 90 days.",
        ("Open the pipeline ({pipeline}): the graph from landing files to gold, and the run's timeline.",
         "The **Data quality** tab: rows dropped by `EXPECT … ON VIOLATION DROP ROW`.",
         "`silver_tickets`: `ai_sentiment` and `ai_category`, written by AI Functions once per ticket.",
         "`gold_daily_sales` ({gold_daily_sales}) now covers 90 days; open its **Lineage** tab."),
        ("pipeline_last_update", "contract_tables", "history_in_gold"), ("02_pipelines", "03_jobs"),
    ),
    Chapter(
        3, "Serve it: Lakebase and the app", ("provision", "lakebase_setup", "lakebase_sync"), "≈ 4–5 min", "< $1",
        "Creates the app's tables (`app_orders`, `inventory`) in the Lakebase Autoscaling Postgres project, syncs "
        "`gold_customer_360` into Postgres as a synced table for millisecond lookups, grants the app's service "
        "principal what it needs (tables, warehouses, the Genie Agent) and, if you're an admin, allows the dashboard "
        "to be embedded in the app (recorded, and restored by TEARDOWN).",
        ("Open the Ops Console app ({app}) → **Mission Control**: missions, spend and links.",
         "**Live Orders**: place an order — it's written to Lakebase and streamed through Zerobus Ingest into "
         "`bronze_app_events`.",
         "**Latency Race**: the same customer lookup on Lakebase, Lakehouse//RT and Serverless SQL.",
         "The Lakebase project `{lakebase_project}` (Compute → Lakebase): branches, scale-to-zero compute."),
        ("lakebase", "app_running"), ("09_lakebase", "10_apps"),
    ),
    Chapter(
        4, "Analyze: dashboards, Genie Agent and alerts", (), "≈ 10–15 min of your time",
        "≈ $1–2 of Serverless SQL warehouse time while you browse ($8.40/h while it runs; it stops after 5 idle "
        "minutes)",
        "Nothing to run: the deploy created the three AI/BI dashboards, the Genie Agent and six alerts, and they now "
        "read 90 days of data. This chapter checks them and shows you around.",
        ("**Executive Overview** ({dashboard_executive}): filters, cross-filtering, and *Ask Genie* on the dashboard.",
         "The Genie Agent ({genie}): ask one of its sample questions, then open the SQL it wrote.",
         "The alert *Launchpad · Revenue drop*: its query and threshold. The daily job evaluates all six alerts once "
         "a day, so they never keep a warehouse awake.",
         "The Serverless SQL warehouse ({sql_warehouse}): a `MEASURE()` query on the metric view `mv_lakeshore_sales`, "
         "then the query profile."),
        ("dashboards_published", "genie_space", "alerts", "warehouses"),
        ("06_dashboards", "07_genie_agent", "08_alerts", "04_sql_warehousing"),
    ),
    Chapter(
        5, "Optimize and verify", ("cost_snapshot", "fit_baseline", "verify"), "≈ 8 min",
        "≈ $2–3 (mostly the quick Warehouse Fit benchmark on both warehouses)",
        "The first cost snapshot (spend attributed to the demo, against your spend limit), a quick Warehouse Fit benchmark "
        "of Lakehouse//RT against Serverless SQL on the demo's queries, and the launch verification (mission M0). "
        "From the next morning the daily job adds a day of data, refreshes everything and evaluates the alerts.",
        ("**FinOps & Spend** ({dashboard_finops}): spend so far, by module and product, against the typical curve.",
         "**Warehouse Fit** ({dashboard_warehouse_fit}): which query shapes are faster on Lakehouse//RT, and why.",
         "Mission Control in the app ({app}): M0 is ticked; missions M1–M16 come next."),
        tuple(c.id for c in verify.REGISTRY.get("M0", [])), ("05_lakehouse_rt", "13_finops", "12_governance"),
    ),
)

ALL_TASKS = tuple(t for c in CHAPTERS for t in c.tasks)


class ChapterError(RuntimeError):
    """A chapter can't start or didn't finish; the message says what to do."""


def get(n: int | str) -> Chapter:
    for c in CHAPTERS:
        if c.n == int(n):
            return c
    raise ChapterError(f"there is no chapter {n}: chapters are 1–{len(CHAPTERS)}")


# ------------------------------------------------------------------------- chapter checks (read-only)
@verify.check("C1", "history_landed", "The landing volume holds the 90-day history")
def _c1_history(ctx: verify.Ctx) -> verify.CheckResult:
    root = f"/Volumes/{ctx.cfg.catalog}/{ctx.cfg.schema}/{naming.VOLUME_LANDING}/orders"
    try:
        days = [e for e in ctx.w.files.list_directory_contents(root) if getattr(e, "is_directory", False)]
    except Exception as exc:
        return verify._fail(f"{root} not readable: {exc}")
    need = int(getattr(ctx.cfg, "history_days", 90) or 90)
    if len(days) < need:
        return verify._fail(f"{len(days)} days of orders in {root}, expected at least {need}")
    return verify._ok(f"{len(days)} days of orders landed")


@verify.check("C2", "history_in_gold", "gold_daily_sales covers the 90-day history")
def _c2_history(ctx: verify.Ctx) -> verify.CheckResult:
    res = ctx.sql(f"SELECT count(DISTINCT order_date) FROM {ctx.table('gold_daily_sales')}")
    if not res.ok:
        return verify._fail(f"query failed: {res.error}")
    need = int(getattr(ctx.cfg, "history_days", 90) or 90)
    days = int(res.scalar() or 0)
    return verify._ok(f"{days} days") if days >= need else verify._fail(f"{days} days, expected at least {need}")


def _check_objects() -> dict[str, verify.Check]:
    out: dict[str, verify.Check] = {}
    for mission in ("M0", "C1", "C2"):
        for c in verify.REGISTRY.get(mission, []):
            out.setdefault(c.id, c)
    return out


# ------------------------------------------------------------------------- helpers
def config_from_job(job: dict) -> LaunchpadConfig:
    return LaunchpadConfig.from_params(context.job_values(job))


def _host(w) -> str:
    return (getattr(w.config, "host", "") or "").rstrip("/")


def run_url(host: str, job_id: int | str, run_id: int | str) -> str:
    return f"{host}/jobs/{job_id}/runs/{run_id}"


def links(host: str, cfg: LaunchpadConfig, s: dict, job_id=None, run_id=None) -> dict[str, str]:
    """URLs the chapter tours refer to ({name} in Chapter.tour)."""
    res = s.get("resources") or {}
    dash = res.get("dashboards") or {}
    c, sc = cfg.catalog, cfg.schema
    return {
        "landing": f"{host}/explore/data/volumes/{c}/{sc}/{naming.VOLUME_LANDING}",
        "bronze_orders": f"{host}/explore/data/{c}/{sc}/bronze_orders",
        "gold_daily_sales": f"{host}/explore/data/{c}/{sc}/gold_daily_sales",
        "pipeline": f"{host}/#joblist/pipelines/{res.get('pipeline_id') or cfg.pipeline_id or ''}",
        "app": (res.get("app") or {}).get("url") or f"{host}/apps/{cfg.app_name}",
        "lakebase_project": cfg.lakebase_project,
        "dashboard_executive": f"{host}/dashboardsv3/{dash.get('executive', '')}",
        "dashboard_finops": f"{host}/dashboardsv3/{dash.get('finops', '')}",
        "dashboard_warehouse_fit": f"{host}/dashboardsv3/{dash.get('warehouse_fit', '')}",
        "genie": f"{host}/genie/rooms/{res.get('genie_space_id', '')}",
        "sql_warehouse": f"{host}/sql/warehouses/{res.get('sql_warehouse_id') or cfg.sql_warehouse_id or ''}",
        "run": run_url(host, job_id, run_id) if job_id and run_id else f"{host}/jobs/{job_id or ''}",
    }


def tour(ch: Chapter, link_map: dict[str, str]) -> list[str]:
    return [t.format(**link_map) for t in ch.tour]


def checkpoint(w, cfg: LaunchpadConfig, n: int, s: dict | None = None) -> list[dict]:
    """Run chapter n's checks (read-only). Chapter 5 runs the whole of M0 and records it (that's the launch
    verification, and it opens the daily job's gate)."""
    ch = get(n)
    if ch.n == CHAPTERS[-1].n:
        return verify.run_mission(w, cfg, "M0", save=True)["checks"]
    s = s if s is not None else state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    objs = _check_objects()
    checks = [objs[i] for i in ch.checks if i in objs]
    return verify.evaluate_checks(checks, verify.Ctx(w=w, cfg=cfg, state=s, host=_host(w)))


def _failed_tasks(run: dict) -> list[str]:
    bad = []
    for t in run.get("tasks") or []:
        rs = ((t.get("state") or {}).get("result_state")) or ""
        if rs and rs not in ("SUCCESS", "EXCLUDED", "SKIPPED"):
            bad.append(f"{t.get('task_key')} ({rs})")
    return bad


def _result(ch: Chapter, status: str, link_map: dict, **extra) -> dict:
    out = {"chapter": ch.n, "title": ch.title, "status": status, "minutes": ch.minutes, "cost": ch.cost,
           "builds": ch.builds, "tour": tour(ch, link_map), "explore": list(ch.explore),
           "run_id": None, "run_url": None, "checks": [], "note": ""}
    out.update(extra)
    return out


# ------------------------------------------------------------------------- run / status
def status(w, n: int | str | None = None) -> dict:
    """Progress of the guided build (all chapters, or chapter n), with the live state of a running chapter."""
    job = context.find_launch_job(w)
    if not job:
        raise ChapterError(context.NOT_DEPLOYED)
    cfg = config_from_job(job)
    s = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    recs = s.get("chapters") or {}
    complete = state_mod.launch_complete(s)
    out = {}
    for ch in CHAPTERS if n is None else (get(n),):
        rec = dict(recs.get(str(ch.n)) or {})
        if not rec and complete:
            rec = {"status": "done", "note": "built by the launch job"}
        if rec.get("status") == "running" and rec.get("run_id"):
            run = launcher.get_run(w, int(rec["run_id"]))
            rec["live"] = (run.get("state") or {}).get("result_state") or (run.get("state") or {}).get("life_cycle_state")
        rec.setdefault("status", "todo")
        out[ch.n] = {"title": ch.title, **rec}
    return out


def run(w, n: int | str, wait: bool = True, rerun: bool = False, on_update=None, poll_s: float = 15) -> dict:
    """Build chapter n: start its tasks of the launch job (or attach to its run), wait, check, record.
    Raises ChapterError when it can't start (order, another run going) or when the run or its checkpoint fails."""
    ch = get(n)
    job = context.find_launch_job(w)
    if not job:
        raise ChapterError(context.NOT_DEPLOYED)
    job_id = int(job["job_id"])
    cfg = config_from_job(job)
    host = _host(w)
    s = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    recs = s.get("chapters") or {}
    rec = recs.get(str(ch.n)) or {}
    complete = state_mod.launch_complete(s)

    if not rerun and (rec.get("status") == "done" or (complete and not rec)):
        note = "already built by the launch job" if not rec else "already done"
        return _result(ch, "done", links(host, cfg, s, job_id, rec.get("run_id")), note=note,
                       run_id=rec.get("run_id"),
                       run_url=run_url(host, job_id, rec["run_id"]) if rec.get("run_id") else None,
                       checks=rec.get("checks") or [])
    if not complete:
        missing = [m.n for m in CHAPTERS if m.n < ch.n and (recs.get(str(m.n)) or {}).get("status") != "done"]
        if missing:
            raise ChapterError(f"Chapter {ch.n} builds on chapter {missing[0]}, which isn't done yet: run chapter "
                               f"{missing[0]} first.")

    run_id = None
    if ch.tasks:
        active = launcher.find_active_run(w, job_id)
        mine = rec.get("run_id") and rec.get("status") == "running"
        if active and mine and int(rec["run_id"]) == int(active):
            run_id = int(active)                      # still going: attach
        elif active:
            raise ChapterError(f"Another run of the launch job is in progress ({run_url(host, job_id, active)}). "
                               "Wait for it to finish, then run this chapter again.")
        elif mine and not rerun:
            run_id = int(rec["run_id"])               # finished while nobody watched: evaluate it below
        if run_id is None:
            run_id = launcher.run_job(w, job_id, only=list(ch.tasks))
            state_mod.update(w, cfg.catalog, cfg.schema, lambda st: state_mod.set_chapter(
                st, ch.n, "running", run_id=run_id, started_at=state_mod.now_iso(), tasks=list(ch.tasks)))
        url = run_url(host, job_id, run_id)
        if not wait:
            return _result(ch, "running", links(host, cfg, s, job_id, run_id), run_id=run_id, run_url=url)
        r = launcher.wait(w, run_id, on_update=on_update, poll_s=poll_s)
        if not launcher.succeeded(r):
            bad = _failed_tasks(r) or [str((r.get("state") or {}).get("result_state"))]
            state_mod.update(w, cfg.catalog, cfg.schema, lambda st: state_mod.set_chapter(
                st, ch.n, "failed", run_id=run_id, finished_at=state_mod.now_iso(), failed_tasks=bad))
            raise ChapterError(f"Chapter {ch.n} ({ch.title}) failed in {', '.join(bad)}. Open the run ({url}), "
                               "click the failed task and **Diagnose Error**; fix the cause, then **Repair run** or "
                               "run this chapter again.")

    s = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    rows = checkpoint(w, cfg, ch.n, s)
    failed = [r for r in rows if r["status"] == verify.FAIL]
    st_ = "failed" if failed else "done"
    state_mod.update(w, cfg.catalog, cfg.schema, lambda st: state_mod.set_chapter(
        st, ch.n, st_, run_id=run_id, finished_at=state_mod.now_iso(), checks=rows))
    s = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    result = _result(ch, st_, links(host, cfg, s, job_id, run_id), run_id=run_id,
                     run_url=run_url(host, job_id, run_id) if run_id else None, checks=rows)
    if failed:
        raise ChapterError(f"Chapter {ch.n} ran, but its checkpoint failed: "
                           + "; ".join(f"{r['id']}: {r['detail']}" for r in failed))
    return result


# ------------------------------------------------------------------------- display
def intro_markdown(n: int) -> str:
    ch = get(n)
    tasks = ", ".join(f"`{t}`" for t in ch.tasks) or "none (nothing to run)"
    return (f"### Chapter {ch.n} · {ch.title}\n{ch.builds}\n\n"
            f"**Launch-job tasks:** {tasks} · **Time:** {ch.minutes} · **Cost:** {ch.cost} ({PRICE_NOTE}).\n"
            "Safe to re-run: a chapter that's done is skipped, and a run that's still going is picked up again.")


def summary_html(result: dict) -> str:
    icon = {"done": "✅", "running": "⏳", "failed": "❌"}.get(result["status"], "·")
    sym = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    checks = "".join(f"<tr><td>{sym.get(r['status'], '·')}</td><td><code>{html.escape(r['id'])}</code></td>"
                     f"<td>{html.escape(str(r.get('detail', ''))[:200])}</td></tr>" for r in result.get("checks") or [])
    tour_items = "".join(f"<li>{html.escape(t)}</li>" for t in result.get("tour") or [])
    explore = ", ".join(f"<code>prompts/explore/{html.escape(a)}.md</code>" for a in result.get("explore") or [])
    run = (f"<p><a href='{html.escape(result['run_url'])}' target='_blank'>Open the job run ↗</a></p>"
           if result.get("run_url") else "")
    note = f" <i>({html.escape(result['note'])})</i>" if result.get("note") else ""
    nxt = (f"Next: chapter {result['chapter'] + 1}." if result["chapter"] < len(CHAPTERS)
           else "Next: the missions in docs/MISSIONS.md.")
    return ("<div style='font-family:system-ui,sans-serif'>"
            f"<h3 style='margin:4px 0'>{icon} Chapter {result['chapter']} · {html.escape(result['title'])} — "
            f"{html.escape(result['status'])}{note}</h3>{run}"
            + (f"<table style='border-collapse:collapse'>{checks}</table>" if checks else "")
            + f"<p><b>Have a look:</b></p><ul>{tour_items}</ul>"
            + f"<p>Go deeper: {explore} (or ask Genie Code: <code>@launchpad-explore</code>). {nxt}</p></div>")
