"""The Quickstart state file (docs/CONTRACTS.md §5), stored in the `state` UC volume via the Files API.

Everything created outside the bundle is registered here so teardown can find it, and every workspace setting
changed is recorded so teardown can restore it.
"""

from __future__ import annotations

import copy
import datetime as _dt
import io
import json
import time
from collections.abc import Callable
from typing import Any

from databricks.sdk import WorkspaceClient

from . import naming

STATE_FILE = "launchpad_state.json"
STATE_VERSION = 1


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def state_path(catalog: str, schema: str) -> str:
    return f"/Volumes/{catalog}/{schema}/{naming.VOLUME_STATE}/{STATE_FILE}"


def empty_state(catalog: str, schema: str, demo_id: str = naming.DEFAULT_DEMO_ID) -> dict:
    ts = now_iso()
    return {
        "version": STATE_VERSION,
        "demo_id": demo_id,
        "catalog": catalog,
        "schema": schema,
        "workspace_host": None,
        "workspace_id": None,
        "owner": None,
        "created_at": ts,
        "updated_at": ts,
        "config": {},
        "resources": {
            "jobs": {},
            "dashboards": {},
            "app": {},
            "lakebase": {},
        },
        "registry": [],
        "settings_changes": [],
        "missions": {},
        # the guided build (src/launchpad/chapters.py): {"1": {"status": "done", "run_id": ..., ...}, ...}
        "chapters": {},
        # set the first time mission M0 passes (end of chapter 5 or of the whole launch job); never unset
        "launch_complete_at": None,
    }


def _merge_defaults(state: dict, defaults: dict) -> dict:
    for k, v in defaults.items():
        if k not in state:
            state[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(state.get(k), dict):
            _merge_defaults(state[k], v)
    return state


def load(w: WorkspaceClient, catalog: str, schema: str, demo_id: str = naming.DEFAULT_DEMO_ID) -> dict:
    """Load state; returns a fresh skeleton if the file (or the volume) does not exist yet."""
    path = state_path(catalog, schema)
    try:
        resp = w.files.download(path)
        raw = resp.contents.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception as exc:  # NotFound or volume missing
        msg = str(exc).lower()
        if "not found" in msg or "does not exist" in msg or "404" in msg or "not_found" in msg:
            return empty_state(catalog, schema, demo_id)
        raise
    return _merge_defaults(data, empty_state(catalog, schema, demo_id))


def save(w: WorkspaceClient, catalog: str, schema: str, state: dict) -> None:
    state["updated_at"] = now_iso()
    payload = json.dumps(state, indent=2, sort_keys=True, default=str).encode("utf-8")
    w.files.upload(state_path(catalog, schema), io.BytesIO(payload), overwrite=True)


def update(w: WorkspaceClient, catalog: str, schema: str, fn: Callable[[dict], Any], attempts: int = 3,
           settle_s: float = 1.0) -> dict:
    """Read-modify-write. `fn` mutates the state dict in place and must be idempotent.

    Several writers share the file (daily-job tasks running in parallel, mission notebooks, the CLI) and the Files
    API has no compare-and-swap, so after writing we read the file back: if another writer replaced what this update
    changed, `fn` is re-applied on top of their version (up to `attempts` times)."""
    state: dict = {}
    for _ in range(max(1, attempts)):
        state = load(w, catalog, schema)
        before = copy.deepcopy(state)
        fn(state)
        changed = [k for k in set(state) | set(before) if k != "updated_at" and state.get(k) != before.get(k)]
        if not changed:
            return state
        save(w, catalog, schema, state)
        if settle_s:
            time.sleep(settle_s)
        fresh = load(w, catalog, schema)
        if all(fresh.get(k) == state.get(k) for k in changed):
            return fresh
    return state


_MISSING = object()


def apply_changes(fresh: dict, original: dict, mine: dict) -> None:
    """3-way merge for writers that hold a working copy for a long time (provision, the cost guard): apply only what
    changed between `original` (what they loaded) and `mine` (what they have now) onto `fresh` (the current file), so
    other writers' updates made meanwhile survive. Dicts merge recursively; the registry merges by (type, id)."""
    for k in set(mine) | set(original):
        if k == "updated_at":
            continue
        a, b = original.get(k, _MISSING), mine.get(k, _MISSING)
        if a == b:
            continue
        if b is _MISSING:
            fresh.pop(k, None)
        elif k == "registry" and isinstance(b, list):
            key = lambda e: (e.get("type"), str(e.get("id")))  # noqa: E731
            orig = {key(e): e for e in (a if isinstance(a, list) else [])}
            new = {key(e): e for e in b}
            cur = {key(e): e for e in fresh.get("registry", []) or []}
            for gone in set(orig) - set(new):
                cur.pop(gone, None)
            for kk, e in new.items():
                if orig.get(kk) != e:
                    cur[kk] = copy.deepcopy(e)
            fresh["registry"] = list(cur.values())
        elif isinstance(a, dict) and isinstance(b, dict) and isinstance(fresh.get(k), dict):
            apply_changes(fresh[k], a, b)
        else:
            fresh[k] = copy.deepcopy(b)


# ---- pure helpers (unit-testable, operate on dicts) ------------------------------------
def add_registry_entry(state: dict, rtype: str, rid: str, name: str | None = None, created_by: str = "launch",
                       extra: dict | None = None) -> dict:
    """Idempotently add a registry entry (type+id unique)."""
    for e in state.setdefault("registry", []):
        if e.get("type") == rtype and str(e.get("id")) == str(rid):
            e.update({"name": name or e.get("name"), **(extra or {})})
            return e
    entry = {"type": rtype, "id": str(rid), "name": name, "created_by": created_by, "created_at": now_iso()}
    if extra:
        entry.update(extra)
    state["registry"].append(entry)
    return entry


def remove_registry_entry(state: dict, rtype: str, rid: str) -> bool:
    before = len(state.get("registry", []))
    state["registry"] = [e for e in state.get("registry", [])
                         if not (e.get("type") == rtype and str(e.get("id")) == str(rid))]
    return len(state["registry"]) != before


def record_setting_change(state: dict, setting: str, before: Any, after: Any) -> None:
    """Record the FIRST 'before' value only, so teardown restores the pre-demo value."""
    for c in state.setdefault("settings_changes", []):
        if c.get("setting") == setting:
            c["after"] = after
            c["changed_at"] = now_iso()
            return
    state["settings_changes"].append({"setting": setting, "before": before, "after": after, "changed_at": now_iso()})


def launch_complete(state: dict) -> bool:
    """True once the launch finished (M0 passed): the whole launch job, or the five chapters of the guided build.
    The daily job's gate and `context` use this; M0 passing on an older deployment counts too."""
    if state.get("launch_complete_at"):
        return True
    return ((state.get("missions") or {}).get("M0") or {}).get("status") == "done"


CHAPTER_STATUSES = ("running", "done", "failed")


def set_chapter(state: dict, chapter: int | str, status: str, **fields: Any) -> dict:
    """Record a guided-build chapter (`chapters.run`). Keeps earlier fields (run_id, started_at) unless overwritten."""
    if status not in CHAPTER_STATUSES:
        raise ValueError(status)
    rec = state.setdefault("chapters", {}).setdefault(str(chapter), {})
    rec.update({k: v for k, v in fields.items() if v is not None})
    rec["status"] = status
    rec["updated_at"] = now_iso()
    if status == "done" and not rec.get("done_at"):
        rec["done_at"] = rec["updated_at"]
    return rec


def set_mission(state: dict, mission: str, status: str, detail: str = "") -> None:
    if status not in ("done", "pending", "failed", "skipped"):
        raise ValueError(status)
    state.setdefault("missions", {})[mission] = {"status": status, "verified_at": now_iso(), "detail": detail}


# ---- convenience wrappers ---------------------------------------------------------------
def register(w: WorkspaceClient, catalog: str, schema: str, rtype: str, rid: str, name: str | None = None,
             created_by: str = "launch", extra: dict | None = None) -> None:
    update(w, catalog, schema, lambda s: add_registry_entry(s, rtype, rid, name, created_by, extra))
