"""Warehouse Fit orchestration: bring-up, synthetic benchmark, history analysis, replay, verdict, outputs.

Called from `src/notebooks/fit/warehouse_fit.py`. Decision logic lives in the sibling modules (classify, history,
rt_rules, cost); this module only sequences the work and talks to the workspace.
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import random
import time
import uuid
from dataclasses import asdict, dataclass, field

from .. import api, log
from ..config import LaunchpadConfig
from . import classify as C
from . import cost
from . import engines as E
from . import history as H
from . import persist
from . import report as R
from . import sqltext as Q
from . import stats as ST
from . import synthetic as S

MODES = ("synthetic", "history", "both")
ERROR_KINDS = ("error", "unsupported", "guardrail", "timeout")
MAX_STORED_PATTERNS = 200
REPLAY_DEADLINE_S = 60.0  # required 60 s replay timeout
SYNTH_DEADLINE_S = 600.0
ENGINE_LABEL = {"sql": "Serverless SQL", "rt": "Lakehouse//RT"}


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def _iso(dt: _dt.datetime) -> str:
    return dt.isoformat()


def _bool(v, default: bool) -> bool:
    if v is None or (isinstance(v, str) and not v.strip()):
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass
class FitParams:
    mode: str = "synthetic"
    quick: bool = False
    lookback_days: int = 14
    max_patterns: int = 25
    replays_per_pattern: int = 5
    concurrency: int = 8
    concurrency_seconds: float = 45.0
    max_replay_usd: float = 10.0
    replay: bool = True
    source_warehouse_ids: list = field(default_factory=list)
    synthetic_reps: int = 7

    @classmethod
    def from_widgets(cls, values: dict) -> FitParams:
        def get(k, d):
            v = values.get(k)
            return d if v is None or (isinstance(v, str) and not v.strip()) else v

        p = cls(
            mode=str(get("mode", "synthetic")).strip().lower(),
            quick=_bool(get("quick", False), False),
            lookback_days=int(get("lookback_days", 14)),
            max_patterns=int(get("max_patterns", 25)),
            replays_per_pattern=int(get("replays_per_pattern", 5)),
            concurrency=int(get("concurrency", 8)),
            concurrency_seconds=float(get("concurrency_seconds", 45)),
            max_replay_usd=float(get("max_replay_usd", 10)),
            replay=_bool(get("replay", True), True),
            source_warehouse_ids=[x.strip() for x in str(get("source_warehouse_ids", "")).split(",") if x.strip()],
        )
        p.validate()
        return p

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 1 <= self.lookback_days <= 90:
            raise ValueError("lookback_days must be 1..90")
        if not 1 <= self.concurrency <= 64:
            raise ValueError("concurrency must be 1..64")
        if self.replays_per_pattern < 1:
            raise ValueError("replays_per_pattern must be >= 1")
        if self.max_replay_usd < 0:
            raise ValueError("max_replay_usd must be >= 0")

    @property
    def reps(self) -> int:
        return 3 if self.quick else self.synthetic_reps

    @property
    def conc_seconds(self) -> float:
        return min(15.0, self.concurrency_seconds) if self.quick else self.concurrency_seconds


def _jsonish(v):
    """Array columns come back from the JSON_ARRAY format as JSON text. Decode them."""
    if isinstance(v, str) and v.strip()[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _ensure_running(w, wid: str, ledger: cost.UptimeLedger, name: str) -> None:
    state = E.wait_for_state(w, wid, ("RUNNING", "STOPPED"))
    if state == "RUNNING":
        ledger.up(name, time.time())
        return
    t = time.time()
    E.start_warehouse(w, wid)
    ledger.up(name, t)
    E.wait_for_state(w, wid, ("RUNNING",))


def cold_start_plan(state_at_run_start: str | None) -> tuple[bool, str | None]:
    """Decide whether a warehouse's first start in this run is a measured cold start.

    Only a warehouse that was STOPPED when the run began is measured: its first start is the cold-start
    measurement. A warehouse that was already running (a customer may be using it) is never stopped to measure
    anything; a note explains why the cold start was skipped.
    Returns (measure, note).
    """
    if state_at_run_start == "STOPPED":
        return True, None
    return False, f"already running at run start (state {state_at_run_start}) — cold start not measured"


def _start_measured(w, wid: str, ledger: cost.UptimeLedger, name: str, first_query) -> dict:
    """First start of a warehouse that was STOPPED at run start: time start -> RUNNING -> first result."""
    t0 = time.time()
    E.start_warehouse(w, wid)
    ledger.up(name, t0)
    E.wait_for_state(w, wid, ("RUNNING",))
    t_ready = time.time()
    ok, detail = first_query()
    t_first = time.time()
    return {"ready_ms": (t_ready - t0) * 1000, "first_result_ms": (t_first - t0) * 1000, "first_ok": ok,
            "detail": detail}


def _err_text(ex: E.Exec) -> str | None:
    if ex.ok:
        return None
    return f"{ex.kind}: {ex.error_code or ''} {ex.error or ''}".strip()[:500]


def _vals(recs: list[dict], metric: str) -> list[float]:
    out = []
    for r in recs:
        if not r["ex"].ok:
            continue
        if metric == "server":
            if r["server_ms"] is not None:
                out.append(float(r["server_ms"]))
        else:
            out.append(float(r["ex"].client_ms))
    return out


def _result_row(run_id: str, r: dict) -> dict:
    ex = r["ex"]
    return {"run_id": run_id, "query_id": r["archetype"], "archetype": r["archetype"], "category": r["category"],
            "engine": r["engine"], "rep": r["rep"], "client_ms": ex.client_ms, "server_ms": r.get("server_ms"),
            "status": ex.status, "error": _err_text(ex), "rows": ex.rows}


def _engine_stat_rows(run_id: str, concurrency: list[dict], cold: dict) -> list[dict]:
    rows = []
    for c in concurrency:
        eng = c["engine"]
        rows.append({"run_id": run_id, "engine": eng, "metric": "qps", "value": c["qps"], "unit": "queries/s",
                     "detail": f"{c['threads']} threads x {c['seconds']:.0f}s, errors={c['errors']}"})
        for k in ("p50", "p95", "p99"):
            rows.append({"run_id": run_id, "engine": eng, "metric": f"{k}_ms", "value": c[k], "unit": "ms",
                         "detail": "client-side point lookup"})
    for eng, cs in cold.items():
        rows.append({"run_id": run_id, "engine": eng, "metric": "cold_ready_ms", "value": cs["ready_ms"],
                     "unit": "ms", "detail": "STOPPED -> RUNNING"})
        rows.append({"run_id": run_id, "engine": eng, "metric": "cold_first_result_ms",
                     "value": cs["first_result_ms"], "unit": "ms", "detail": "STOPPED -> first result"})
    return rows


# ---- main entry --------------------------------------------------------------------------------------------
def run_fit(w, cfg: LaunchpadConfig, params: FitParams) -> dict:
    run_started = _utc_now()
    run_id = uuid.uuid4().hex[:12]
    t_run0 = time.time()
    sql_id, rt_id = cfg.sql_warehouse_id, cfg.rt_warehouse_id
    if not sql_id or not rt_id:
        raise ValueError("sql_warehouse_id and rt_warehouse_id are required")
    sql_info = E.get_warehouse(w, sql_id)
    rt_info = E.get_warehouse(w, rt_id)
    if (sql_info.get("warehouse_type") or "").upper() == "REALTIME":
        raise ValueError("sql_warehouse_id is a REALTIME warehouse; pass a serverless SQL warehouse")
    if (rt_info.get("warehouse_type") or "").upper() != "REALTIME":
        raise ValueError("rt_warehouse_id must be a REALTIME (Lakehouse//RT) warehouse")

    ws = api.workspace_id(w)
    rates = {
        "sql": cost.effective_dbu_per_hour("sql", sql_info.get("cluster_size") or "Small"),
        "rt": cost.effective_dbu_per_hour("rt", rt_info.get("cluster_size") or "Small"),
    }
    ledger = cost.UptimeLedger(rates=rates)
    before = {"sql": sql_info.get("state"), "rt": rt_info.get("state")}
    wh = {"sql": sql_id, "rt": rt_id}
    eng = {"sql": E.Engine(w, sql_id, "sql"), "rt": E.Engine(w, rt_id, "rt")}
    prefix = f"`{cfg.catalog}`.`{cfg.schema}`"
    notes: list[str] = []
    auth_type = str(getattr(getattr(w, "config", None), "auth_type", "") or "")
    if "pat" in auth_type.lower():
        notes.append("Authenticated with a personal access token: RT requests run but skip the OAuth-optimized "
                     "connection path, so RT latencies here are conservative.")

    synthetic_mode = params.mode in ("synthetic", "both")
    history_mode = params.mode in ("history", "both")
    log.banner(f"Warehouse Fit {run_id} · mode={params.mode} · quick={params.quick}")
    log.info(f"SQL warehouse {sql_id} (state before: {before['sql']}); RT warehouse {rt_id} "
             f"(state before: {before['rt']})")
    persist.ensure_tables(w, sql_id, cfg.catalog, cfg.schema)

    out_syn = out_hist = None
    cold: dict = {}
    samples: dict | None = None
    suite = S.build_suite(prefix)
    point = next(a for a in suite if a.name == "point_customer_360")
    run_costs = {}
    try:
        measure_sql, note_sql = cold_start_plan(before["sql"])
        measure_rt, note_rt = cold_start_plan(before["rt"])
        if note_sql:
            notes.append(f"Serverless SQL: {note_sql}.")
        if note_rt:
            notes.append(f"Lakehouse//RT: {note_rt}.")
        if synthetic_mode and measure_sql:
            def first_sql():
                nonlocal samples
                samples = S.sample_keys(prefix, lambda q: api.run_sql(
                    w, sql_id, Q.with_nocache_marker(q, uuid.uuid4().hex[:12])).rows)
                return True, f"{len(samples)} key sets sampled"

            cold["sql"] = _start_measured(w, sql_id, ledger, "sql", first_sql)
            log.ok(f"Serverless SQL cold start: ready {cold['sql']['ready_ms'] / 1000:.1f}s, "
                   f"first result {cold['sql']['first_result_ms'] / 1000:.1f}s")
        else:
            _ensure_running(w, sql_id, ledger, "sql")
        if synthetic_mode and samples is None:
            samples = S.sample_keys(prefix, lambda q: api.run_sql(
                w, sql_id, Q.with_nocache_marker(q, uuid.uuid4().hex[:12])).rows)
        if synthetic_mode:
            if measure_rt:
                cold["rt"] = _start_measured(w, rt_id, ledger, "rt", lambda: _first_rt(eng["rt"], point, prefix, samples))
                log.ok(f"Lakehouse//RT cold start: ready {cold['rt']['ready_ms'] / 1000:.1f}s, first result "
                       f"{cold['rt']['first_result_ms'] / 1000:.1f}s (ok={cold['rt']['first_ok']})")
            else:
                _ensure_running(w, rt_id, ledger, "rt")
            out_syn = _run_synthetic(w, cfg, params, eng, suite, samples, prefix, ws, log, notes)
        else:
            _ensure_running(w, rt_id, ledger, "rt")
        if history_mode:
            out_hist = _run_history(w, params, eng, sql_id, ws, ledger, rates, log, notes)
    finally:
        # cost discipline: stop what this run started, even on failure
        for name in ("sql", "rt"):
            if before[name] == "STOPPED":
                try:
                    E.stop_warehouse(w, wh[name])
                    ledger.down(name, time.time())
                except api.ApiError as exc:
                    log.warn(f"could not stop {ENGINE_LABEL[name]} ({wh[name]}): {exc}")
    now = time.time()
    run_cost = sum(cost.cost_usd(rates[e], ledger.seconds(e, now)) for e in rates)
    run_costs = {e: ledger.seconds(e, now) for e in rates}

    # ---- verdict ----------------------------------------------------------------------------------------
    if out_hist is not None:
        verdict = out_hist["verdict"]
    elif out_syn is not None:
        verdict = C.synthetic_verdict(out_syn["archetype_rows"])
    else:  # pragma: no cover - mode is validated
        verdict = C.Verdict("No analysis ran", "Nothing to report.")
    run_finished = _utc_now()

    for name in ("sql", "rt"):
        if name in cold:
            notes.append(f"Cold start {ENGINE_LABEL[name]}: ready {cold[name]['ready_ms'] / 1000:.1f}s, first "
                         f"result {cold[name]['first_result_ms'] / 1000:.1f}s (STOPPED → RUNNING → first query).")
    notes.append(f"Cost model: {ENGINE_LABEL['sql']} {rates['sql']:.1f} effective DBU/h and {ENGINE_LABEL['rt']} "
                 f"{rates['rt']:.1f} effective DBU/h (Small; Beta intro discount of 30%, observed in a test workspace's "
                 f"billing data) at ${cost.LIST_PRICE_USD_PER_DBU}/DBU list (measured in a test workspace, AWS us-east-1, "
                 f"Dec 2026; yours may differ). Estimates, not savings.")
    notes.append("Savings come only from needing less compute. The verdict shows current spend that could move.")

    kpis = [("Run", run_id), ("Mode", params.mode), ("Run cost (est.)", f"${run_cost:.2f}")]
    if out_syn:
        rt_wins = sum(1 for a in out_syn["archetype_rows"] if a["recommendation"] == C.RT_WINS)
        kpis.append(("Archetypes RT-faster", f"{rt_wins} / {len(out_syn['archetype_rows'])}"))
    if out_hist:
        kpis.append(("Patterns for RT", str(len(out_hist["candidates"]))))
        kpis.append(("Statement texts", str(out_hist["texts"])))

    synthetic_view = None
    if out_syn:
        synthetic_view = {
            "archetypes": out_syn["archetypes"], "concurrency": out_syn["concurrency"],
            "metric_label": out_syn["metric_label"], "reps": out_syn["reps"],
            "cold_start": {ENGINE_LABEL[k]: v for k, v in cold.items()},
        }
    history_view = None
    if out_hist:
        history_view = {"note": out_hist["note"], "patterns": out_hist["report_patterns"]}
    tone = "good" if any(c for c in (out_hist or {}).get("candidates", [])) else "neutral"
    report_model = {
        "run_id": run_id, "mode": params.mode, "catalog": cfg.catalog, "schema": cfg.schema,
        "started_at": _iso(run_started), "finished_at": _iso(run_finished),
        "verdict": {"headline": verdict.headline, "summary": verdict.summary, "tone": tone},
        "candidates": (out_hist or {}).get("candidates", []),
        "kpis": kpis, "synthetic": synthetic_view, "history": history_view, "notes": notes,
        "cost": {"estimated_usd": run_cost, "uptime_s": run_costs},
    }

    # ---- persist ----------------------------------------------------------------------------------------
    cat, sch = cfg.catalog, cfg.schema
    persist.insert_rows(w, sql_id, cat, sch, "fit_runs", [{
        "run_id": run_id, "mode": params.mode, "started_at": _iso(run_started),
        "finished_at": _iso(run_finished), "sql_warehouse_id": sql_id, "rt_warehouse_id": rt_id,
        "verdict": verdict.headline, "summary": verdict.summary[:4000],
        "params_json": json.dumps(asdict(params), default=str),
    }])
    if out_syn:
        persist.insert_rows(w, sql_id, cat, sch, "fit_results",
                            [_result_row(run_id, r) for r in out_syn["records"]])
        persist.insert_rows(w, sql_id, cat, sch, "fit_recommendations",
                            [dict(r, run_id=run_id) for r in out_syn["recommendation_rows"]])
        persist.insert_rows(w, sql_id, cat, sch, "fit_engine_stats",
                            _engine_stat_rows(run_id, out_syn["concurrency"], cold))
    if out_hist:
        persist.insert_rows(w, sql_id, cat, sch, "fit_results",
                            [_result_row(run_id, r) for r in out_hist["records"]])
        persist.insert_rows(w, sql_id, cat, sch, "fit_recommendations",
                            [dict(r, run_id=run_id) for r in out_hist["recommendation_rows"]])
        persist.insert_rows(w, sql_id, cat, sch, "fit_history_patterns",
                            [dict(r, run_id=run_id) for r in out_hist["pattern_rows"]])

    # ---- report -----------------------------------------------------------------------------------------
    reports_dir = f"{cfg.reports_path}/warehouse_fit"
    html_path = f"{reports_dir}/{run_id}.html"
    md_path = f"{reports_dir}/{run_id}.md"
    try:
        w.files.create_directory(reports_dir)
    except Exception:  # already exists or created by the bundle
        pass
    w.files.upload(html_path, io.BytesIO(R.render_html(report_model).encode("utf-8")), overwrite=True)
    w.files.upload(md_path, io.BytesIO(R.render_markdown(report_model).encode("utf-8")), overwrite=True)
    log.ok(f"report: {html_path}")
    log.ok(f"verdict: {verdict.headline}")
    log.info(f"estimated run cost ${run_cost:.2f}; elapsed {time.time() - t_run0:.0f}s")
    return {"run_id": run_id, "verdict": verdict.headline, "summary": verdict.summary, "html": html_path,
            "md": md_path, "cost_usd": run_cost}


def _first_rt(engine: E.Engine, point, prefix: str, samples: dict) -> tuple[bool, str]:
    ex = engine.execute(Q.with_nocache_marker(point.build(prefix, {"customer_id": samples["customer_id"][0]}),
                                              uuid.uuid4().hex[:12]))
    return ex.ok, (ex.error or "")[:200]


# ---- synthetic --------------------------------------------------------------------------------------------
def _run_synthetic(w, cfg, params, eng, suite, samples, prefix, ws, log_, notes) -> dict:
    reps = params.reps
    log.step(f"Synthetic: {len(suite)} archetypes x {reps} reps x 2 engines (warm-up excluded)")
    recs: list[dict] = []
    rng = random.Random(1234)

    def make(arch: S.Archetype) -> str:
        keys = S.draw_keys(samples, rng, arch.keys)
        return Q.with_nocache_marker(arch.build(prefix, keys), uuid.uuid4().hex[:12])

    for arch in suite:  # warm-up, discarded
        for name in ("sql", "rt"):
            eng[name].execute(make(arch), deadline_s=SYNTH_DEADLINE_S)
    for rep in range(1, reps + 1):
        for arch in suite:
            order = ("sql", "rt") if rep % 2 else ("rt", "sql")  # alternate to cancel drift
            for name in order:
                ex = eng[name].execute(make(arch), deadline_s=SYNTH_DEADLINE_S)
                recs.append({"archetype": arch.name, "category": arch.category, "engine": name, "rep": rep,
                             "ex": ex, "server_ms": None})
        log.info(f"  rep {rep}/{reps} done")

    ids = [r["ex"].statement_id for r in recs if r["ex"].statement_id]
    # Quick runs (e.g. the launch baseline) wait less for query history and fall back to client timings.
    timings = E.fetch_server_timings(w, cfg.sql_warehouse_id, ws, ids, _iso(_utc_now() - _dt.timedelta(minutes=30)),
                                     timeout_s=150 if params.quick else 600, log=log_.warn)
    _attach_server(recs, timings)
    ok_n = sum(1 for r in recs if r["ex"].ok)
    have = sum(1 for r in recs if r["ex"].ok and r["server_ms"] is not None)
    metric = "server" if ok_n and have >= 0.9 * ok_n else "client"
    metric_label = ("server total_duration_ms (system.query.history)" if metric == "server"
                    else "client wall-clock (server timings not available in time)")
    log.info(f"server timings joined for {have}/{ok_n} successful statements; metric={metric}")
    if metric == "client":
        notes.append("Server timings from system.query.history were not available in time for enough statements, so "
                     "classification uses client wall-clock (includes HTTP round trips).")
    else:
        notes.append(f"Classification uses server total_duration_ms from system.query.history ({have} of {ok_n} "
                     "successful statements joined; system tables lag by minutes).")

    conc = []
    for name in ("sql", "rt"):
        def mk(r: random.Random) -> str:
            key = r.choice(samples["customer_id"])
            return Q.with_nocache_marker(point_sql(suite, prefix, key), uuid.uuid4().hex[:12])

        log.step(f"Concurrency on {ENGINE_LABEL[name]}: {params.concurrency} threads x {params.conc_seconds:.0f}s")
        cr = E.run_concurrency(eng[name], mk, threads=params.concurrency, seconds=params.conc_seconds)
        lat = cr.latencies_ms
        conc.append({
            "engine": name, "engine_label": ENGINE_LABEL[name], "threads": params.concurrency,
            "seconds": params.conc_seconds, "completed": cr.completed, "errors": cr.errors,
            "error_kinds": cr.error_kinds, "qps": cr.qps, "p50": ST.p50(lat), "p95": ST.p95(lat),
            "p99": ST.p99(lat),
        })
        log.ok(f"  {ENGINE_LABEL[name]}: QPS {cr.qps:.2f}, p50 {ST.fmt_ms(ST.p50(lat))}, errors {cr.errors}")

    archetypes, rec_rows = [], []
    for arch in suite:
        sub = [r for r in recs if r["archetype"] == arch.name]
        s_recs = [r for r in sub if r["engine"] == "sql"]
        r_recs = [r for r in sub if r["engine"] == "rt"]
        access = [r for r in sub if r["ex"].kind == "access"]
        rt_bad = [r for r in r_recs if r["ex"].kind in ERROR_KINDS]
        if access:
            c = C.Classification(C.INCONCLUSIVE, f"access error: {access[0]['ex'].error_code or access[0]['ex'].kind}")
        else:
            c = C.classify(
                _vals(s_recs, metric), _vals(r_recs, metric),
                rt_errors=len(rt_bad),
                rt_guardrail=any(r["ex"].kind in ("guardrail", "timeout") for r in rt_bad),
                rt_error_detail=(rt_bad[0]["ex"].error_code or rt_bad[0]["ex"].kind) if rt_bad else None,
                sql_errors=sum(1 for r in s_recs if r["ex"].kind in ERROR_KINDS),
            )
        row = {
            "archetype": arch.name, "category": arch.category, "description": arch.description,
            "sql_p50_ms": c.sql_p50_ms, "rt_p50_ms": c.rt_p50_ms, "sql_p90_ms": c.sql_p90_ms,
            "rt_p90_ms": c.rt_p90_ms, "speedup_p50": c.speedup_p50, "recommendation": c.recommendation,
            "reason": c.reason, "rt_errors": len(rt_bad),
        }
        archetypes.append(row)
        rec_rows.append({"archetype": arch.name, "category": arch.category, "sql_p50_ms": c.sql_p50_ms,
                         "rt_p50_ms": c.rt_p50_ms, "sql_p90_ms": c.sql_p90_ms, "rt_p90_ms": c.rt_p90_ms,
                         "speedup_p50": c.speedup_p50, "recommendation": c.recommendation,
                         "reason": c.reason[:1000]})
        log.info(f"  {arch.name:36s} SQL {ST.fmt_ms(c.sql_p50_ms):>9s}  RT {ST.fmt_ms(c.rt_p50_ms):>9s}  "
                 f"-> {c.recommendation}")

    return {"archetypes": archetypes, "archetype_rows": archetypes, "recommendation_rows": rec_rows,
            "concurrency": conc, "metric_label": metric_label, "reps": reps, "records": recs}


def point_sql(suite, prefix: str, key: str) -> str:
    arch = next(a for a in suite if a.name == "point_customer_360")
    return arch.build(prefix, {"customer_id": key})


def _attach_server(recs: list[dict], timings: dict) -> None:
    for r in recs:
        t = timings.get(r["ex"].statement_id or "")
        if t and t.get("total_duration_ms") is not None:
            r["server_ms"] = float(t["total_duration_ms"])


# ---- history ----------------------------------------------------------------------------------------------
def _run_history(w, params, eng, sql_id, ws, ledger, rates, log_, notes) -> dict:
    log.step(f"History: fingerprinting SELECTs from the last {params.lookback_days} days")
    rows_raw = api.run_sql(w, sql_id, H.patterns_sql(ws, params.lookback_days, params.source_warehouse_ids)).dicts()
    for r in rows_raw:
        for k in ("durations", "reads", "warehouses", "apps", "drivers", "users", "tables"):
            r[k] = _jsonish(r.get(k)) or []
    full_names = sorted({t for r in rows_raw for t in r["tables"] if t})
    ttypes: dict = {}
    for i in range(0, len(full_names), 200):
        for row in api.run_sql(w, sql_id, H.table_types_sql(full_names[i : i + 200])).dicts():
            ttypes[row["full_name"]] = (row.get("table_type"), row.get("data_source_format"))
    try:
        udfs = {str(r["routine_name"]).lower() for r in api.run_sql(w, sql_id, H.udf_sql()).dicts()}
    except api.ApiError:
        udfs = set()
    patterns = H.build_patterns(rows_raw, table_types=ttypes, udf_names=udfs, lookback_days=params.lookback_days)
    total_exec = sum(p.executions for p in patterns) or 1
    usage: dict[str, float] = {}
    try:
        for r in api.run_sql(w, sql_id, H.usage_sql(ws, params.lookback_days)).dicts():
            usage[str(r["wh"])] = float(r["list_usd"] or 0)
    except api.ApiError as exc:
        log.warn(f"billing usage unavailable: {exc}")
    scope = params.source_warehouse_ids or sorted({x for p in patterns for x in p.warehouses})
    scope_usd = sum(usage.get(x, 0.0) for x in scope)
    spend = H.allocate_spend(patterns, usage, scope)
    spend_basis = (f"allocated by share of execution time across {len(scope)} warehouse(s) in scope, "
                   f"${scope_usd:,.2f} list-price SQL usage over {params.lookback_days} days")

    eligible = [p for p in patterns if p.eligible]
    log.ok(f"{len(rows_raw)} statement texts -> {len(patterns)} patterns; {len(eligible)} eligible for RT")
    selected = H.select_for_replay(patterns, params.max_patterns) if params.replay else []
    log.info(f"spend scope: {len(scope)} warehouse(s), ${scope_usd:,.2f} list-price usage over the lookback")
    skip_note: dict[str, str] = {}
    if params.replay:
        log.step(f"Replaying {len(selected)} pattern(s): {params.replays_per_pattern} reps per engine, "
                 f"budget ${params.max_replay_usd:.2f}")
    for p in selected:
        est = cost.estimate_pattern_usd((p.p50_ms or 2000) / 1000.0, params.replays_per_pattern + 1, rates)
        spent = ledger.spent_usd(time.time())
        if spent + est > params.max_replay_usd:
            skip_note[p.fingerprint] = (f"budget guard: ${spent:.2f} spent + ~${est:.2f} estimated would exceed "
                                        f"${params.max_replay_usd:.2f}")
            log.warn(f"budget guard stops replays before {p.label}")
            break

        def marked() -> str:
            return Q.with_nocache_marker(p.sample_sql, uuid.uuid4().hex[:12])

        probe_sql = eng["sql"].execute(marked(), deadline_s=REPLAY_DEADLINE_S)
        if probe_sql.kind == "access":
            skip_note[p.fingerprint] = f"Serverless SQL cannot read these tables ({probe_sql.error_code})"
            continue
        probe_rt = eng["rt"].execute(marked(), deadline_s=REPLAY_DEADLINE_S)
        if probe_rt.kind == "access":
            skip_note[p.fingerprint] = f"Lakehouse//RT cannot read these tables ({probe_rt.error_code})"
            continue
        p.replayed = True
        p.probe_sql, p.probe_rt = probe_sql, probe_rt
        for rep in range(1, params.replays_per_pattern + 1):
            order = ("sql", "rt") if rep % 2 else ("rt", "sql")
            for name in order:
                ex = eng[name].execute(marked(), deadline_s=REPLAY_DEADLINE_S)
                p.replay_recs.append({"archetype": p.label, "category": p.shape, "engine": name, "rep": rep,
                                      "ex": ex, "server_ms": None})

    replayed = [p for p in selected if p.replayed]
    ids = [r["ex"].statement_id for p in replayed for r in p.replay_recs if r["ex"].statement_id]
    timings = {}
    if ids:
        timings = E.fetch_server_timings(w, sql_id, ws, ids, _iso(_utc_now() - _dt.timedelta(minutes=60)),
                                         timeout_s=600, log=log_.warn)
    records: list[dict] = []
    rec_rows: list[dict] = []
    all_recs = [r for p in replayed for r in p.replay_recs]
    for p in replayed:
        _attach_server(p.replay_recs, timings)
    ok_all = sum(1 for r in all_recs if r["ex"].ok)
    have_all = sum(1 for r in all_recs if r["ex"].ok and r["server_ms"] is not None)
    metric = "server" if ok_all and have_all >= 0.9 * ok_all else "client"
    log.info(f"history replay server timings joined for {have_all}/{ok_all} successful runs; metric={metric}")
    if metric == "client":
        notes.append("Server timings were not available for enough replays within the wait, so replay classification "
                     "uses client wall-clock (includes HTTP round trips).")
    for p in replayed:
        s_recs = [r for r in p.replay_recs if r["engine"] == "sql"]
        r_recs = [r for r in p.replay_recs if r["engine"] == "rt"]
        rt_bad = [r["ex"] for r in r_recs if r["ex"].kind in ERROR_KINDS]
        if p.probe_rt.kind in ERROR_KINDS:
            rt_bad.insert(0, p.probe_rt)
        guard = any(e.kind in ("guardrail", "timeout") for e in rt_bad)
        c = C.classify(
            _vals(s_recs, metric),
            _vals(r_recs, metric),
            rt_errors=len(rt_bad), rt_guardrail=guard,
            rt_error_detail=(rt_bad[0].error_code or rt_bad[0].kind) if rt_bad else None,
            sql_errors=sum(1 for r in s_recs if r["ex"].kind in ERROR_KINDS),
        )
        p.classification = c
        records.append({"archetype": p.label, "category": p.shape, "engine": "rt", "rep": 0,
                        "ex": p.probe_rt, "server_ms": None})
        records += p.replay_recs
        rec_rows.append({"archetype": p.label, "category": p.shape, "sql_p50_ms": c.sql_p50_ms,
                         "rt_p50_ms": c.rt_p50_ms, "sql_p90_ms": c.sql_p90_ms, "rt_p90_ms": c.rt_p90_ms,
                         "speedup_p50": c.speedup_p50, "recommendation": c.recommendation,
                         "reason": c.reason[:1000]})
        log.info(f"  {p.label}  SQL {ST.fmt_ms(c.sql_p50_ms):>9s}  RT {ST.fmt_ms(c.rt_p50_ms):>9s}  "
                 f"-> {c.recommendation}")

    verdict_inputs = []
    for p in patterns:
        if p.replayed and p.classification.recommendation in (C.RT_WINS, C.SQL_WINS, C.EITHER):
            verdict_inputs.append({
                "label": p.label, "shape": p.shape, "recommendation": p.classification.recommendation,
                "executions": p.executions, "spend_usd": spend.get(p.fingerprint, 0.0),
                "reason": p.classification.reason,
            })
    verdict = C.history_verdict(verdict_inputs, total_exec, params.lookback_days, spend_basis=spend_basis)

    def recommendation_of(p) -> tuple[str, str]:
        if p.replayed:
            return p.classification.recommendation, p.classification.reason
        if not p.tables:
            return C.NOT_DATA, "reads no tables (health check or constant query)"
        if not p.eligible:
            return C.NOT_ELIGIBLE, "; ".join(p.blockers)[:500]
        if p.fingerprint in skip_note:
            return C.NOT_REPLAYED, skip_note[p.fingerprint]
        if not params.replay:
            return C.NOT_REPLAYED, "replay disabled"
        if not p.replay_ok:
            return C.NOT_REPLAYED, p.replay_reason
        return C.NOT_REPLAYED, "not among the top patterns selected for replay"

    pattern_rows, report_patterns = [], []
    for p in sorted(patterns, key=lambda x: -x.total_ms)[:MAX_STORED_PATTERNS]:
        rec, reason = recommendation_of(p)
        pattern_rows.append({
            "fingerprint": p.fingerprint, "sample_sql": p.sample_sql[:2000], "executions": p.executions,
            "p50_ms": p.p50_ms, "p90_ms": p.p90_ms, "total_duration_ms": p.total_ms,
            "read_bytes": p.read_bytes_p50, "eligible": p.eligible, "blockers": "; ".join(p.blockers)[:2000],
            "fit_score": p.fit_score, "replayed": p.replayed, "recommendation": rec,
        })
    for p in sorted(patterns, key=lambda x: -x.total_ms)[:40]:
        rec, reason = recommendation_of(p)
        report_patterns.append({
            "label": p.label, "shape": p.shape, "executions": p.executions, "p50_ms": p.p50_ms,
            "p90_ms": p.p90_ms, "fit_score": p.fit_score, "eligible": p.eligible, "blockers": p.blockers,
            "risks": p.risks, "sample": p.sample_sql.replace("\n", " ")[:300], "recommendation": rec,
            "reason": reason,
        })

    notes.append(f"History: {len(rows_raw)} distinct statement texts from {params.lookback_days} days of SELECTs "
                 "(FINISHED, SQL-warehouse compute, this workspace). Excluded: this demo's own statements, "
                 "information_schema and system-table queries.")
    if params.replay:
        notes.append(f"Replay: {len(replayed)} patterns run on both engines ({params.replays_per_pattern} reps, one "
                     "warm-up per engine excluded, unique comment defeats caches, 60 s client deadline). Patterns "
                     "are replay-safe read-only SELECTs with p50 <= 60 s and reads <= 5 GB.")
    notes.append("Layer A blockers come from statement text plus UC table types "
                 "(system.information_schema.tables) and lineage (system.access.table_lineage). Lineage only "
                 "resolves tables the job identity can see; unresolved tables are reported, not treated as managed.")
    notes.append("Lakehouse//RT has no result cache. Patterns that were mostly served from cache in history are "
                 "flagged B_CACHE_FLATTERED and need an uncached comparison.")
    notes.append("Spend figures: " + spend_basis + ". Warehouse idle time is included in that total, so per-pattern "
                 "figures are upper bounds on the query time that could move. They are not savings.")
    notes.append("Patterns that read no tables (health checks, constant queries) are never replayed or counted as "
                 "workloads.")
    unresolved = sum(1 for p in patterns if p.unresolved_tables)
    if unresolved:
        notes.append(f"{unresolved} pattern(s) read tables whose type could not be resolved from lineage.")
    note = (f"{len(eligible)} of {len(patterns)} patterns pass the static Lakehouse//RT rules; "
            f"{len(replayed)} were replayed on both engines.")
    return {
        "verdict": verdict, "candidates": verdict.candidates, "note": note, "texts": len(rows_raw),
        "report_patterns": report_patterns, "pattern_rows": pattern_rows, "recommendation_rows": rec_rows,
        "records": records,
    }
