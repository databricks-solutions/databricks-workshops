"""Cost guard: threshold levels, idle rules and the actions they trigger.

Modes
  status   evaluate only, no actions.
  daily    after the daily job: at >= 90% of budget (actual or projected) enter SAFE MODE.
  evening  after the working day: stop the app and demo warehouses only when they are idle, enforce time boxes
           (registry entries with `expires_at`), and also apply SAFE MODE when >= 90%.

SAFE MODE (>= 90%) pauses the daily job schedule, switches steady pace back to lean (pausing the pulse job), stops
the app and both demo warehouses regardless of activity, and deletes optional endpoints (registry entries flagged
`optional`).

Steady pace (src/launchpad/pace.py) keeps the app on: the evening guard doesn't stop it for being idle.

Idle rules (coordinator contract)
  app       stop only if RUNNING and (heartbeat last_activity older than idle_stop_minutes, OR the heartbeat is
            missing/unreadable while the app has been running for more than 2 h).
  warehouse stop only if RUNNING and no active sessions and no queries in the last 10 minutes. Unknown -> keep.

Every action checks the current state first, so running the guard twice is harmless (idempotent).
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..api import call, get_or_none, run_sql
from ..state import remove_registry_entry

THRESHOLDS = (0.5, 0.8, 0.9, 1.0)
SAFE_MODE_PCT = 0.9
HEARTBEAT_FILE = "app_heartbeat.json"
UNKNOWN_HEARTBEAT_MAX_HOURS = 2.0
WAREHOUSE_QUIET_MINUTES = 10
DEFAULT_IDLE_STOP_MINUTES = 30


# ---------------------------------------------------------------- pure decisions ----------------------------------
def level_for(pct: float) -> tuple[str, float]:
    """(level, threshold) for a spend/projection fraction of budget. threshold 0.0 means below every threshold."""
    if pct >= 1.0:
        return "exceeded_100", 1.0
    if pct >= SAFE_MODE_PCT:
        return "safe_mode_90", SAFE_MODE_PCT
    if pct >= 0.8:
        return "warn_80", 0.8
    if pct >= 0.5:
        return "warn_50", 0.5
    return "ok", 0.0


def effective_pct(spend_usd: float, projected_usd: float, budget_usd: float) -> float:
    """Guard basis: the higher of actual and projected spend, as a fraction of budget."""
    if budget_usd <= 0:
        raise ValueError("budget_usd must be positive")
    return max(spend_usd, projected_usd) / budget_usd


def _aware(d: dt.datetime) -> dt.datetime:
    """Naive datetimes are UTC by convention (the job passes utcnow())."""
    return d if d.tzinfo is not None else d.replace(tzinfo=dt.timezone.utc)


def _parse_ts(value: Any) -> dt.datetime | None:
    if not value:
        return None
    try:
        s = str(value).replace("Z", "+00:00")
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d


def app_idle_stop(
    running: bool,
    heartbeat: dict | None,
    now: dt.datetime,
    idle_minutes: float,
    running_since: dt.datetime | None,
) -> tuple[bool, str]:
    """Should evening mode stop the app? Returns (stop, reason)."""
    if not running:
        return False, "app not running"
    now = _aware(now)
    last = _parse_ts((heartbeat or {}).get("last_activity")) if heartbeat else None
    if last is not None:
        idle_for = (now - last).total_seconds() / 60.0
        if idle_for >= idle_minutes:
            return True, f"idle {idle_for:.0f} min (>= {idle_minutes:g})"
        return False, f"active {idle_for:.0f} min ago"
    since = _aware(running_since) if running_since is not None else None
    if since is None:
        return False, "heartbeat missing and start time unknown"
    running_h = (now - since).total_seconds() / 3600.0
    if running_h > UNKNOWN_HEARTBEAT_MAX_HOURS:
        return True, f"heartbeat missing; running {running_h:.1f} h (> {UNKNOWN_HEARTBEAT_MAX_HOURS:g})"
    return False, f"heartbeat missing; running {running_h:.1f} h"


def warehouse_idle(running: bool, active_sessions: int | None, recent_queries: int | None) -> tuple[bool, str]:
    if not running:
        return False, "warehouse not running"
    if active_sessions is None or recent_queries is None:
        return False, "activity unknown; keeping warehouse"
    if active_sessions > 0:
        return False, f"{active_sessions} active session(s)"
    if recent_queries > 0:
        return False, f"{recent_queries} quer(ies) in the last {WAREHOUSE_QUIET_MINUTES} min"
    return True, f"no sessions and no queries in the last {WAREHOUSE_QUIET_MINUTES} min"


def expired_entries(state: dict, now: dt.datetime) -> list[dict]:
    now = _aware(now)
    out = []
    for e in state.get("registry", []) or []:
        exp = _parse_ts(e.get("expires_at") or (e.get("extra") or {}).get("expires_at"))
        if exp is not None and exp <= now:
            out.append(e)
    return out


def optional_entries(state: dict) -> list[dict]:
    from ..teardown import OPTIONAL_TYPES

    return [
        e for e in state.get("registry", []) or []
        if str(e.get("type")) in OPTIONAL_TYPES
        and (e.get("optional") is True or (e.get("extra") or {}).get("optional") is True)
    ]


# ---------------------------------------------------------------- plan + execute ----------------------------------
@dataclass
class Action:
    name: str  # pause_daily_schedule | set_pace_lean | stop_app | stop_warehouse | delete_registry_entry
    target: str
    reason: str
    status: str = "planned"  # planned | done | noop | skipped | failed
    detail: str = ""
    entry: dict | None = field(default=None, repr=False)

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("entry", None)
        return d


@dataclass
class GuardContext:
    w: Any
    cfg: Any  # LaunchpadConfig
    state: dict
    now: dt.datetime
    dry_run: bool = True
    # injectable for tests
    heartbeat_reader: Callable[[], dict | None] | None = None
    warehouse_probe: Callable[[str], tuple[int | None, int | None]] | None = None
    app_probe: Callable[[str], tuple[bool, dt.datetime | None]] | None = None


def _read_heartbeat(ctx: GuardContext) -> dict | None:
    if ctx.heartbeat_reader is not None:
        return ctx.heartbeat_reader()
    path = f"{ctx.cfg.state_dir}/{HEARTBEAT_FILE}"
    try:
        raw = ctx.w.files.download(path).contents.read()
        return json.loads(raw.decode("utf-8")) if raw else None
    except Exception:  # missing or unreadable -> treated as unknown
        return None


def _app_status(ctx: GuardContext, name: str) -> tuple[bool, dt.datetime | None]:
    if ctx.app_probe is not None:
        return ctx.app_probe(name)
    app = get_or_none(ctx.w, f"/api/2.0/apps/{name}")
    if not app:
        return False, None
    cs = app.get("compute_status") or {}
    running = str(cs.get("state", "")).upper() in ("ACTIVE", "STARTING")
    since = _parse_ts(app.get("update_time")) if running else None
    return running, since


def _warehouse_status(ctx: GuardContext, wid: str) -> tuple[str, int | None, int | None]:
    """(state, active_sessions, recent_queries)."""
    if ctx.warehouse_probe is not None:
        sessions, queries = ctx.warehouse_probe(wid)
        return "RUNNING", sessions, queries
    wh = get_or_none(ctx.w, f"/api/2.0/sql/warehouses/{wid}")
    if not wh:
        return "MISSING", None, None
    state = str(wh.get("state", "UNKNOWN")).upper()
    sessions = wh.get("num_active_sessions")
    if state not in ("RUNNING", "STARTING"):
        return state, sessions, None
    recent = _recent_queries(ctx, wid)
    return state, sessions, recent


def _recent_queries(ctx: GuardContext, wid: str) -> int | None:
    """Queries that ended in, or are still running/queued in, the last 10 minutes. None if unreadable."""
    if not ctx.cfg.sql_warehouse_id:
        return None
    sql = (
        "SELECT count(*) AS n FROM system.query.history "
        f"WHERE compute.warehouse_id = '{wid}' AND ("
        f"  end_time >= current_timestamp() - INTERVAL {WAREHOUSE_QUIET_MINUTES} MINUTES "
        "  OR status IN ('RUNNING', 'QUEUED', 'COMPILING'))"
    )
    try:
        res = run_sql(ctx.w, ctx.cfg.sql_warehouse_id, sql, raise_on_error=False)
    except Exception:
        return None
    if not res.ok:
        return None
    return int(res.scalar() or 0)


def _pause_daily(ctx: GuardContext, act: Action) -> None:
    job_id = (ctx.state.get("resources", {}).get("jobs") or {}).get("daily")
    if not job_id:
        act.status, act.detail = "skipped", "daily job not in state"
        return
    job = get_or_none(ctx.w, "/api/2.2/jobs/get", query={"job_id": job_id})
    schedule = ((job or {}).get("settings") or {}).get("schedule")
    if not schedule:
        act.status, act.detail = "noop", "no schedule"
        return
    if str(schedule.get("pause_status", "")).upper() == "PAUSED":
        act.status = "noop"
        return
    if ctx.dry_run:
        return
    schedule = dict(schedule, pause_status="PAUSED")
    call(ctx.w, "POST", "/api/2.2/jobs/update", body={"job_id": int(job_id), "new_settings": {"schedule": schedule}})
    act.status = "done"


def _set_pace_lean(ctx: GuardContext, act: Action) -> None:
    from .. import pace

    rec = pace.get(ctx.state)
    pulse_id = (ctx.state.get("resources", {}).get("jobs") or {}).get("pulse")
    if rec["mode"] == pace.LEAN:
        act.status = "noop"
        return
    if ctx.dry_run:
        return
    rec.update(mode=pace.LEAN, set_at=ctx.now.replace(microsecond=0).isoformat(), set_by="cost guard",
               reason=act.reason)
    ctx.state["pace"] = rec
    if pulse_id:
        act.detail = f"pulse schedule {pace.apply_schedule(ctx.w, pulse_id, rec)}"
    act.status = "done"


def _stop_app(ctx: GuardContext, act: Action, name: str) -> None:
    running, _ = _app_status(ctx, name)
    if not running:
        act.status = "noop"
        return
    if ctx.dry_run:
        return
    call(ctx.w, "POST", f"/api/2.0/apps/{name}/stop")
    act.status = "done"


def _stop_warehouse(ctx: GuardContext, act: Action, wid: str) -> None:
    wh = get_or_none(ctx.w, f"/api/2.0/sql/warehouses/{wid}") if ctx.warehouse_probe is None else None
    state = str((wh or {}).get("state", "RUNNING" if ctx.warehouse_probe else "MISSING")).upper()
    if state not in ("RUNNING", "STARTING"):
        act.status = "noop"
        return
    if ctx.dry_run:
        return
    call(ctx.w, "POST", f"/api/2.0/sql/warehouses/{wid}/stop")
    act.status = "done"


def _steady(ctx: GuardContext) -> bool:
    from .. import pace

    return pace.is_steady(ctx.state)


def plan_actions(ctx: GuardContext, mode: str, level_pct: float) -> list[Action]:
    """Decide what to do. Pure w.r.t. ctx.dry_run (probing is read-only)."""
    actions: list[Action] = []
    res = ctx.state.get("resources", {}) or {}
    safe = level_pct >= SAFE_MODE_PCT and mode in ("daily", "evening")
    if mode == "status":
        return actions

    if safe:
        if (res.get("jobs") or {}).get("daily"):
            actions.append(Action("pause_daily_schedule", f"job {res['jobs']['daily']}",
                                  f"spend at {level_pct:.0%} of budget (>= 90%)"))
        if _steady(ctx):
            actions.append(Action("set_pace_lean", "pace", f"spend at {level_pct:.0%} of budget (>= 90%)"))
        app_name = (res.get("app") or {}).get("name") or ctx.cfg.app_name
        if app_name:
            actions.append(Action("stop_app", app_name, f"spend at {level_pct:.0%} of budget (>= 90%)"))
        for key, wid in (("sql_warehouse_id", res.get("sql_warehouse_id")), ("rt_warehouse_id", res.get("rt_warehouse_id"))):
            if wid:
                actions.append(Action("stop_warehouse", str(wid), f"safe mode ({key})"))
        for e in optional_entries(ctx.state):
            actions.append(Action("delete_registry_entry", f"{e.get('type')}:{e.get('id')}",
                                  "safe mode: optional resource", entry=e))
        return actions

    if mode == "evening":
        for e in expired_entries(ctx.state, ctx.now):
            actions.append(Action("delete_registry_entry", f"{e.get('type')}:{e.get('id')}",
                                  f"time box expired at {e.get('expires_at')}", entry=e))
        app_name = (res.get("app") or {}).get("name") or ctx.cfg.app_name
        if app_name and not _steady(ctx):  # steady pace keeps the app on
            running, since = _app_status(ctx, app_name)
            idle_min = float((ctx.state.get("config") or {}).get("app_idle_stop_minutes")
                             or DEFAULT_IDLE_STOP_MINUTES)
            hb = _read_heartbeat(ctx)
            stop, reason = app_idle_stop(running, hb, ctx.now, idle_min, since)
            if stop:
                actions.append(Action("stop_app", app_name, reason))
        for key in ("sql_warehouse_id", "rt_warehouse_id"):
            wid = res.get(key)
            if not wid:
                continue
            state, sessions, recent = _warehouse_status(ctx, str(wid))
            idle, reason = warehouse_idle(state in ("RUNNING", "STARTING"), sessions, recent)
            if idle:
                actions.append(Action("stop_warehouse", str(wid), f"{key}: {reason}"))
    return actions


def execute_actions(ctx: GuardContext, actions: list[Action]) -> list[Action]:
    """Carry out planned actions. Failures are recorded, not raised, so the rest still runs."""
    for act in actions:
        try:
            if act.name == "pause_daily_schedule":
                _pause_daily(ctx, act)
            elif act.name == "set_pace_lean":
                _set_pace_lean(ctx, act)
            elif act.name == "stop_app":
                _stop_app(ctx, act, act.target)
            elif act.name == "stop_warehouse":
                _stop_warehouse(ctx, act, act.target)
            elif act.name == "delete_registry_entry":
                _delete_entry(ctx, act)
            else:
                act.status, act.detail = "skipped", "unknown action"
            if act.status == "planned":
                act.status = "done" if not ctx.dry_run else "planned"
        except Exception as exc:  # keep going; the event log records the failure
            act.status, act.detail = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
    return actions


def _delete_entry(ctx: GuardContext, act: Action) -> None:
    from ..teardown import delete_registry_entry  # local import: teardown is heavy

    entry = act.entry or {}
    if ctx.dry_run:
        return
    outcome = delete_registry_entry(ctx.w, entry, sql_warehouse_id=ctx.cfg.sql_warehouse_id)
    if outcome in ("deleted", "gone"):
        remove_registry_entry(ctx.state, entry.get("type", ""), str(entry.get("id")))
        act.status = "done"
        act.detail = outcome
    else:
        act.status = "failed"
        act.detail = outcome


def run_guard(ctx: GuardContext, mode: str, spend_usd: float, projected_usd: float, budget_usd: float) -> dict:
    """Evaluate thresholds, plan, execute (unless dry_run) and return a JSON-friendly summary."""
    if mode not in ("status", "daily", "evening"):
        raise ValueError(f"unknown mode {mode!r}")
    pct_eff = effective_pct(spend_usd, projected_usd, budget_usd)
    level, threshold = level_for(pct_eff)
    actions = plan_actions(ctx, mode, pct_eff)
    execute_actions(ctx, actions)
    return {
        "mode": mode,
        "dry_run": ctx.dry_run,
        "spend_usd": spend_usd,
        "projected_usd": projected_usd,
        "budget_usd": budget_usd,
        "pct": round(pct_eff, 6),
        "level": level,
        "threshold_pct": threshold,
        "actions": [a.as_row() for a in actions],
        "state_changed": any(a.status == "done" for a in actions),
    }


def guard_events(result: dict, now: dt.datetime) -> list[dict]:
    """Rows for fin_guard_events: one summary row per run plus one per action."""
    ts = now.replace(microsecond=0, tzinfo=None)
    rows = [{
        "event_ts": ts,
        "level": result["level"],
        "threshold_pct": float(result["threshold_pct"]),
        "spend_usd": float(result["spend_usd"]),
        "projected_usd": float(result["projected_usd"]),
        "action": f"evaluate:{result['mode']}" + (":dry_run" if result["dry_run"] else ""),
        "detail": f"pct={result['pct']:.4f} actions={len(result['actions'])}",
    }]
    for a in result["actions"]:
        rows.append({
            "event_ts": ts,
            "level": result["level"],
            "threshold_pct": float(result["threshold_pct"]),
            "spend_usd": float(result["spend_usd"]),
            "projected_usd": float(result["projected_usd"]),
            "action": f"{a['name']}:{a['status']}",
            "detail": f"{a['target']} | {a['reason']}" + (f" | {a['detail']}" if a["detail"] else ""),
        })
    return rows


__all__ = [
    "Action", "GuardContext", "THRESHOLDS", "SAFE_MODE_PCT", "app_idle_stop", "effective_pct", "expired_entries",
    "guard_events", "level_for", "optional_entries", "plan_actions", "run_guard", "execute_actions",
    "warehouse_idle",
]
