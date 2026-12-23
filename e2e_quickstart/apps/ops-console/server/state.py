"""Read-only access to the Quickstart's state file (CONTRACTS §5) via the Files API, cached briefly."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from . import mock
from .config import settings
from .dbx import client

log = logging.getLogger("launchpad.state")

_lock = threading.Lock()
_cache: tuple[float, dict] | None = None
TTL_S = 30.0


def load(force: bool = False) -> dict:
    """Return the state dict. On failure returns {"_missing": True, "_error": "..."} (never raises)."""
    global _cache
    s = settings()
    if s.mock:
        return mock.state()
    now = time.time()
    with _lock:
        if _cache and not force and now - _cache[0] < TTL_S:
            return _cache[1]
    if not s.state_path:
        data: dict = {"_missing": True, "_error": "The app's state file location isn't configured."}
    else:
        try:
            resp = client().files.download(s.state_path)
            raw = resp.contents.read()
            data = json.loads(raw.decode("utf-8")) if raw else {}
            data["_missing"] = False
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            missing = "not found" in low or "does not exist" in low or "404" in low
            forbidden = "permission" in low or "403" in low or "forbidden" in low
            log.warning("state file unavailable (%s): %s", s.state_path, msg[:300])
            data = {"_missing": True, "_forbidden": forbidden and not missing, "_error": msg[:300]}
    with _lock:
        _cache = (now, data)
    return data


def resources(st: dict | None = None) -> dict:
    st = st if st is not None else load()
    return st.get("resources") or {}


def registry(st: dict | None = None, rtype: str | None = None) -> list[dict]:
    st = st if st is not None else load()
    entries = [e for e in (st.get("registry") or []) if isinstance(e, dict)]
    if rtype:
        entries = [e for e in entries if e.get("type") == rtype]
    return entries


def _extra(entry: dict, key: str) -> Any:
    if key in entry:
        return entry.get(key)
    extra = entry.get("extra")
    if isinstance(extra, dict):
        return extra.get(key)
    return None


def synced_table() -> str | None:
    """Postgres `schema.table` of the gold_customer_360 synced table (state registry → LP_SYNCED_TABLE)."""
    for e in reversed(registry(rtype="synced_table")):
        name = str(e.get("name") or e.get("id") or "")
        pg = _extra(e, "pg_table")
        if pg and ("customer_360" in str(pg) or "customer_360" in name or len(registry(rtype="synced_table")) == 1):
            return str(pg)
    return settings().synced_table


def genie_space_id() -> str | None:
    rid = resources().get("genie_space_id")
    if rid:
        return str(rid)
    for e in reversed(registry(rtype="genie_space")):
        if e.get("id"):
            return str(e["id"])
    return settings().genie_space_id


def dashboard_id(key: str) -> str | None:
    s = settings()
    env = {"executive": s.exec_dashboard_id, "finops": s.finops_dashboard_id, "warehouse_fit": s.fit_dashboard_id}
    if env.get(key):
        return env[key]
    val = (resources().get("dashboards") or {}).get(key)
    return str(val) if val else None


def job_id(key: str) -> str | None:
    s = settings()
    env = {"warehouse_fit": s.fit_job_id, "daily": s.daily_job_id}
    if env.get(key):
        return env[key]
    val = (resources().get("jobs") or {}).get(key)
    return str(val) if val else None
