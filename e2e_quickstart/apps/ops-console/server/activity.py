"""Idle self-sleep + activity heartbeat.

* Every real user request (API calls that carry the Apps proxy user headers; never health checks or static assets)
  updates `last_activity`.
* A watchdog thread checks once a minute; after LP_IDLE_STOP_MINUTES without activity it stops this app via
  POST /api/2.0/apps/<name>/stop as the app's own service principal (needs CAN_MANAGE on the app; a 403 is logged
  and retried every 10 minutes).
* Heartbeat: /Volumes/<c>/<s>/state/app_heartbeat.json is written at startup and on activity (≤ once per 60 s) for the
  evening cost guard. Heartbeat failures never affect requests.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import threading
import time

from .config import settings
from .dbx import DbxError, api, client

log = logging.getLogger("launchpad.activity")

_started_wall = time.time()
_last_activity = time.time()
_last_heartbeat = 0.0
_lock = threading.Lock()
_hb_lock = threading.Lock()

stop_state: dict = {"attempted_at": None, "result": None, "error": None, "forbidden": False}
_limit_cache: tuple[float, int] | None = None
heartbeat_state: dict = {"written_at": None, "error": None, "count": 0}


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).replace(microsecond=0).isoformat()


def idle_limit_minutes() -> int:
    """LP_IDLE_STOP_MINUTES wins; else state config.app_idle_stop_minutes; else 30 (cached 10 minutes)."""
    global _limit_cache
    s = settings()
    if os.environ.get("LP_IDLE_STOP_MINUTES", "").strip():
        return s.idle_stop_minutes
    now = time.time()
    if _limit_cache and now - _limit_cache[0] < 600:
        return _limit_cache[1]
    value = 30
    try:
        from . import state  # local import: state -> mock -> (no activity) keeps import order simple

        v = (state.load().get("config") or {}).get("app_idle_stop_minutes")
        value = max(1, int(float(v))) if v not in (None, "") else 30
    except Exception:
        value = 30
    _limit_cache = (now, value)
    return value


def touch() -> None:
    global _last_activity
    with _lock:
        _last_activity = time.time()
    maybe_heartbeat()


def _steady() -> bool:
    try:
        from . import traffic

        return traffic.is_steady()
    except Exception:
        return False


def idle_seconds() -> float:
    with _lock:
        return time.time() - _last_activity


def summary() -> dict:
    s = settings()
    idle = idle_seconds()
    return {
        "started_at": _iso(_started_wall),
        "last_activity": _iso(_last_activity),
        "idle_seconds": round(idle, 1),
        "idle_stop_minutes": idle_limit_minutes(),
        "stops_in_seconds": (max(0, round(idle_limit_minutes() * 60 - idle))
                             if s.self_stop and not _steady() else None),
        "pace": "steady" if _steady() else "lean",
        "self_stop_enabled": s.self_stop,
        "heartbeat_enabled": s.heartbeat,
        "heartbeat": dict(heartbeat_state),
        "stop": dict(stop_state),
    }


# ---- heartbeat ----------------------------------------------------------------------------------------------
def _write_heartbeat() -> None:
    s = settings()
    path = s.heartbeat_path
    if not path:
        return
    now = time.time()
    payload = {
        "app_name": s.app_name,
        "last_activity": _iso(_last_activity),
        "started_at": _iso(_started_wall),
        "idle_stop_minutes": idle_limit_minutes(),
        "updated_at": _iso(now),
    }
    try:
        client().files.upload(path, io.BytesIO(json.dumps(payload).encode("utf-8")), overwrite=True)
        heartbeat_state.update(written_at=_iso(now), error=None, count=heartbeat_state["count"] + 1)
    except Exception as exc:
        heartbeat_state.update(error=str(exc)[:300])
        log.warning("heartbeat write failed (%s): %s", path, str(exc)[:300])


def maybe_heartbeat(force: bool = False) -> None:
    global _last_heartbeat
    s = settings()
    if not s.heartbeat or s.mock:
        return
    with _hb_lock:
        now = time.time()
        if not force and now - _last_heartbeat < 60:
            return
        _last_heartbeat = now
    threading.Thread(target=_write_heartbeat, name="heartbeat", daemon=True).start()


# ---- self-stop watchdog -------------------------------------------------------------------------------------
def _stop_self() -> None:
    s = settings()
    stop_state["attempted_at"] = _iso(time.time())
    log.warning("idle for %.1f min (limit %d) -> stopping app %s to save cost",
                idle_seconds() / 60, idle_limit_minutes(), s.app_name)
    try:
        maybe_heartbeat(force=True)
        api("POST", f"/api/2.0/apps/{s.app_name}/stop", body={}, timeout=30, retries=0)
        stop_state.update(result="requested", error=None, forbidden=False)
        log.warning("stop requested for app %s", s.app_name)
    except DbxError as exc:
        stop_state.update(result="failed", error=str(exc)[:300], forbidden=exc.forbidden)
        if exc.forbidden:
            log.warning("self-stop forbidden: grant the app service principal CAN_MANAGE on app %s (%s)",
                        s.app_name, str(exc)[:200])
        else:
            log.warning("self-stop failed: %s", exc)


def _watchdog() -> None:
    next_try = 0.0
    while True:
        time.sleep(60)
        try:
            if idle_seconds() > idle_limit_minutes() * 60 and time.time() >= next_try:
                from . import traffic  # local import: traffic -> orders -> ... keeps import order simple

                if traffic.is_steady():  # steady pace keeps the app on (src/launchpad/pace.py)
                    continue
                _stop_self()
                # If the stop was accepted the platform kills us shortly; otherwise retry in 10 minutes.
                next_try = time.time() + 600
        except Exception as exc:  # never die
            log.warning("watchdog error: %s", exc)


def start_watchdog() -> None:
    s = settings()
    maybe_heartbeat(force=True)
    if not s.self_stop:
        log.info("idle self-stop disabled (local run or LP_SELF_STOP=0)")
        return
    log.info("idle self-stop armed: app %s stops after %d idle minutes", s.app_name, idle_limit_minutes())
    threading.Thread(target=_watchdog, name="idle-watchdog", daemon=True).start()
