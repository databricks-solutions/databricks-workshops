"""Pace: how much of the experience runs on its own (docs/BUDGET.md "Pace").

lean    (default) the app sleeps when idle and the platform runs once a day (daily job + evening guard): about
        $80–95 of usage runs by itself over 30 days; the rest is your hands-on time.
steady  the stack runs like a production one: the app stays on, it takes a steady trickle of store orders during
        store hours, the hourly pulse job (launchpad-05-pulse) exports them through the pipeline and checks the
        live-orders alert, and the Genie Agent emails a morning briefing. About $790 runs by itself over 30 days (measured),
        so the platform keeps working between sessions even with 1–2 hands-on hours a week.

The state file holds the choice (state["pace"]), so START_HERE, Genie Code (`@launchpad-finops`) and the terminal
(`launchpad pace steady`) can switch it at any time without a redeploy. The bundle deploys the pulse schedule PAUSED
(lean), so a redeploy pauses it again; the daily job's gate puts it back to match the state file each morning.
Safe mode (spend at 90% of the spend limit) switches back to lean.

Pure helpers first (unit-tested), then the workspace calls. Standard library + databricks-sdk only.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

LEAN = "lean"
STEADY = "steady"
MODES = (LEAN, STEADY)

DEFAULTS = {"mode": LEAN, "timezone": "UTC", "start_hour": 8, "end_hour": 18, "briefing_hour": 8}
PULSE_MINUTE = 30                # the pulse runs at :30 past each store hour (the daily job runs on the hour)
ORDERS_PER_HOUR = 30             # the app's store traffic during store hours (steady only)

# Unit costs at list price, measured in a test workspace over 24 hours of steady pace (AWS us-east-1, 2026-12-17/18,
# docs/BUDGET.md "Pace"): the 30-day estimate is these × the store hours × 30 days.
PULSE_WAREHOUSE_USD = 0.81       # one Small SQL warehouse wake-up per pulse (alert queries + 5-minute auto-stop)
PULSE_JOBS_USD = 0.115           # serverless job tasks + one incremental pipeline update per pulse
APP_PER_HOUR = 0.475             # MEDIUM app: 0.5 DBU/h × $0.95
LAKEBASE_USD_PER_STORE_HOUR = 0.024   # store orders, the hourly export and the sync (Lakebase scales to zero overnight)
BRIEFING_USD_PER_DAY = 0.55      # the Genie Agent's queries keep the warehouse up a few minutes longer (Genie's own
                                 # LLM use is covered by the per-user free allowance for a named user's job)
RT_CATALOG_USD_PER_DAY = 0.47    # the app's product/store catalog refresh on Lakehouse//RT, once a day
LAUNCH_USD = 35.0
HEARTBEAT_USD = 60.0


class PaceError(ValueError):
    pass


# ---------------------------------------------------------------- pure helpers ------------------------------------
def get(state: dict | None) -> dict:
    """The pace record from the state file, with defaults (lean, store hours 08–18 UTC, briefing at 08)."""
    rec = dict(DEFAULTS)
    rec.update({k: v for k, v in ((state or {}).get("pace") or {}).items() if v not in (None, "")})
    rec["mode"] = rec["mode"] if rec["mode"] in MODES else LEAN
    for k in ("start_hour", "end_hour", "briefing_hour"):
        rec[k] = int(rec[k])
    return rec


def mode(state: dict | None) -> str:
    return get(state)["mode"]


def is_steady(state: dict | None) -> bool:
    return mode(state) == STEADY


def validate(rec: dict) -> dict:
    """Check hours and timezone; returns the record. Raises PaceError."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    if rec.get("mode") not in MODES:
        raise PaceError(f"pace must be one of {MODES}, got {rec.get('mode')!r}")
    s, e, b = int(rec["start_hour"]), int(rec["end_hour"]), int(rec["briefing_hour"])
    if not (0 <= s <= e <= 23):
        raise PaceError(f"store hours must satisfy 0 <= start_hour <= end_hour <= 23, got {s}–{e}")
    if not (s <= b <= e):
        raise PaceError(f"briefing_hour {b} must be inside the store hours {s}–{e}")
    try:
        ZoneInfo(str(rec["timezone"]))
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise PaceError(f"unknown timezone {rec['timezone']!r} (use an IANA name such as America/New_York)") from exc
    return rec


def cron(rec: dict) -> str:
    """Quartz cron of the pulse: :30 past every store hour."""
    return f"0 {PULSE_MINUTE} {int(rec['start_hour'])}-{int(rec['end_hour'])} * * ?"


def local_now(rec: dict, now: dt.datetime | None = None) -> dt.datetime:
    from zoneinfo import ZoneInfo

    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    return now.astimezone(ZoneInfo(str(rec["timezone"])))


def in_store_hours(rec: dict, now: dt.datetime | None = None) -> bool:
    h = local_now(rec, now).hour
    return int(rec["start_hour"]) <= h <= int(rec["end_hour"])


def briefing_due(rec: dict, now: dt.datetime | None, last_briefing_date: dt.date | str | None) -> bool:
    """True on the first pulse at or after the briefing hour on a local day that has no briefing yet."""
    local = local_now(rec, now)
    if local.hour < int(rec["briefing_hour"]):
        return False
    if isinstance(last_briefing_date, str) and last_briefing_date:
        last_briefing_date = dt.date.fromisoformat(last_briefing_date[:10])
    return last_briefing_date != local.date()


def pulse_decision(state: dict | None, now: dt.datetime | None = None, *, launched: bool,
                   pipeline_busy: bool = False, last_briefing_date: dt.date | str | None = None) -> dict:
    """What the pulse job does this hour. Values become task values (strings "true"/"false")."""
    rec = get(state)
    out = {"steady": False, "pipeline_idle": False, "briefing_due": False, "mode": rec["mode"]}
    if not launched:
        out["reason"] = "launch not complete yet"
        return out
    if rec["mode"] != STEADY:
        out["reason"] = "pace is lean: nothing to do (the schedule should be paused)"
        return out
    out["steady"] = True
    out["pipeline_idle"] = not pipeline_busy
    out["briefing_due"] = briefing_due(rec, now, last_briefing_date)
    parts = ["steady pace"]
    parts.append("pipeline busy, skipping its update" if pipeline_busy else "pipeline update")
    if out["briefing_due"]:
        parts.append("Genie briefing due")
    out["reason"] = ", ".join(parts)
    return out


def schedule_for(rec: dict, current: dict | None = None) -> dict:
    """The pulse job's schedule block for this pace record."""
    sched = dict(current or {})
    sched.update(quartz_cron_expression=cron(rec), timezone_id=str(rec["timezone"]),
                 pause_status="UNPAUSED" if rec["mode"] == STEADY else "PAUSED")
    return sched


def schedule_matches(rec: dict, current: dict | None) -> bool:
    cur = current or {}
    want = schedule_for(rec, cur)
    if rec["mode"] != STEADY:  # lean: only the pause status matters
        return str(cur.get("pause_status", "")).upper() == "PAUSED"
    return all(str(cur.get(k, "")) == str(v) for k, v in want.items())


def estimate(rec: dict | None = None, days: int = 30) -> dict:
    """Automated spend for `days` at this pace (list price, estimates). Lean is the measured ≈ $80–95."""
    rec = get({"pace": rec or {}})
    hours = int(rec["end_hour"]) - int(rec["start_hour"]) + 1
    lines = [("Launch (one-time)", LAUNCH_USD), ("Daily heartbeat + evening guard", HEARTBEAT_USD)]
    if rec["mode"] == STEADY:
        pulses = hours * days
        lines += [
            ("App always on (MEDIUM, 24/7)", APP_PER_HOUR * 24 * days),
            (f"Pulse: live-orders alert, {hours} warehouse wake-ups a day", pulses * PULSE_WAREHOUSE_USD),
            ("Pulse: hourly export + pipeline update", pulses * PULSE_JOBS_USD),
            ("Lakebase during store hours", hours * days * LAKEBASE_USD_PER_STORE_HOUR),
            ("Genie morning briefing", BRIEFING_USD_PER_DAY * days),
            ("App catalog refresh (Lakehouse//RT)", RT_CATALOG_USD_PER_DAY * days),
        ]
    total = sum(v for _, v in lines)
    return {"mode": rec["mode"], "days": days, "lines": [(k, round(v, 2)) for k, v in lines],
            "automated_usd": round(total, 2)}


def describe(rec: dict) -> str:
    e = estimate(rec)
    if rec["mode"] == STEADY:
        return (f"steady: app always on; store orders and the hourly pulse {rec['start_hour']:02d}:30–"
                f"{rec['end_hour']:02d}:30 {rec['timezone']}; Genie briefing after {rec['briefing_hour']:02d}:00. "
                f"≈ ${e['automated_usd']:,.0f} of usage runs by itself over 30 days.")
    return ("lean: the app sleeps when idle and the platform runs once a day. ≈ $80–95 runs by itself over 30 days; "
            "the rest is your hands-on time.")


# ---------------------------------------------------------------- workspace calls ---------------------------------
def _job_schedule(w, job_id) -> dict | None:
    from .api import get_or_none

    job = get_or_none(w, "/api/2.2/jobs/get", query={"job_id": int(job_id)})
    return ((job or {}).get("settings") or {}).get("schedule")


def apply_schedule(w, job_id, rec: dict, dry_run: bool = False) -> str:
    """Make the pulse job's schedule match the pace record. Returns 'noop' | 'updated' | 'missing'."""
    from .api import call

    if not job_id:
        return "missing"
    current = _job_schedule(w, job_id)
    if current is not None and schedule_matches(rec, current):
        return "noop"
    if dry_run:
        return "updated"
    call(w, "POST", "/api/2.2/jobs/update",
         body={"job_id": int(job_id), "new_settings": {"schedule": schedule_for(rec, current)}})
    return "updated"


def ensure_app_running(w, app_name: str | None, wait: bool = False) -> str:
    """Start the app if it's stopped. Returns 'running' | 'starting' | 'stopping' | 'missing'.

    An app that is still STOPPING (for example it just put itself to sleep) can't be started yet: with `wait` this
    waits for STOPPED (up to ~3 minutes) and starts it; without, it returns 'stopping' and the next pulse starts it."""
    import time

    from .api import call, get_or_none

    if not app_name:
        return "missing"

    def _state() -> str | None:
        app = get_or_none(w, f"/api/2.0/apps/{app_name}")
        return None if not app else str((app.get("compute_status") or {}).get("state", "")).upper()

    state = _state()
    if state is None:
        return "missing"
    if state == "ACTIVE":
        return "running"
    if state in ("STARTING", "UPDATING"):
        return "starting"
    if state == "STOPPING":
        if not wait:
            return "stopping"
        for _ in range(18):
            time.sleep(10)
            state = _state()
            if state != "STOPPING":
                break
        if state in ("ACTIVE", "STARTING", "UPDATING"):
            return "running" if state == "ACTIVE" else "starting"
        if state == "STOPPING":
            return "stopping"
    call(w, "POST", f"/api/2.0/apps/{app_name}/start", body={})
    return "starting"


def pipeline_busy(w, pipeline_id: str | None) -> bool:
    from .api import get_or_none

    if not pipeline_id:
        return True
    p = get_or_none(w, f"/api/2.0/pipelines/{pipeline_id}") or {}
    if str(p.get("state", "")).upper() == "RUNNING":
        return True
    active = {"QUEUED", "CREATED", "WAITING_FOR_RESOURCES", "INITIALIZING", "RESETTING", "SETTING_UP_TABLES",
              "RUNNING", "STOPPING"}
    return any(str(u.get("state", "")).upper() in active for u in (p.get("latest_updates") or [])[:1])


def _deployment(w) -> dict:
    from . import context

    ctx = context.find(w)
    if not ctx.get("deployed"):
        raise PaceError(context.NOT_DEPLOYED)
    return ctx


def status(w=None) -> dict:
    """Current pace, the pulse schedule, the app and the 30-day estimate. Read-only."""
    from . import api, state as state_mod

    w = w or api.client()
    ctx = _deployment(w)
    s = state_mod.load(w, ctx["catalog"], ctx["schema"], ctx["demo_id"])
    rec = get(s)
    job_id = ctx.get("pulse_job_id")
    sched = _job_schedule(w, job_id) if job_id else None
    return {"pace": rec, "summary": describe(rec), "pulse_job_id": job_id,
            "pulse_schedule": sched, "schedule_in_sync": bool(sched is not None and schedule_matches(rec, sched)),
            "app_name": ctx.get("app_name"), "estimate": estimate(rec), "launch_complete": ctx.get("launch_complete")}


def set_pace(w=None, new_mode: str = STEADY, *, timezone: str | None = None, start_hour: int | None = None,
             end_hour: int | None = None, briefing_hour: int | None = None, reason: str = "",
             start_app: bool = True) -> dict:
    """Switch the pace: writes the state file, updates the pulse schedule and (steady) starts the app."""
    from . import api, state as state_mod

    w = w or api.client()
    ctx = _deployment(w)
    if new_mode == STEADY and not ctx.get("launch_complete"):
        raise PaceError("Finish the launch first (all five chapters, mission M0); then switch to steady pace.")
    s = state_mod.load(w, ctx["catalog"], ctx["schema"], ctx["demo_id"])
    rec = get(s)
    rec.update({k: v for k, v in (("mode", new_mode), ("timezone", timezone), ("start_hour", start_hour),
                                  ("end_hour", end_hour), ("briefing_hour", briefing_hour)) if v is not None})
    validate(rec)
    try:
        who = api.current_user(w)
    except Exception:
        who = ""
    rec.update(set_at=state_mod.now_iso(), set_by=who, reason=reason or f"switched to {new_mode}")

    def _apply(fresh: dict) -> None:
        fresh["pace"] = dict(rec)

    state_mod.update(w, ctx["catalog"], ctx["schema"], _apply)
    sched = apply_schedule(w, ctx.get("pulse_job_id"), rec)
    app = "unchanged"
    if new_mode == STEADY and start_app:
        try:
            app = ensure_app_running(w, ctx.get("app_name"), wait=True)
        except Exception as exc:  # the switch is saved either way; the next pulse starts the app
            app = f"not started yet ({str(exc)[:160]}); the next pulse starts it"
    return {"pace": rec, "summary": describe(rec), "pulse_schedule": sched, "app": app, "estimate": estimate(rec)}


def reconcile(w, state: dict, pulse_job_id, dry_run: bool = False) -> str:
    """Daily: put the pulse schedule back in line with the state file (a redeploy pauses it)."""
    return apply_schedule(w, pulse_job_id, get(state), dry_run=dry_run)


__all__ = [
    "LEAN", "STEADY", "MODES", "DEFAULTS", "PaceError", "get", "mode", "is_steady", "validate", "cron",
    "in_store_hours", "briefing_due", "pulse_decision", "schedule_for", "schedule_matches", "estimate", "describe",
    "apply_schedule", "ensure_app_running", "pipeline_busy", "status", "set_pace", "reconcile",
]
