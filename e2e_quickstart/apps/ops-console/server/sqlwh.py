"""SQL via the Statement Execution API (the only API Lakehouse//RT supports).

Never call this from a background loop: every statement keeps a warehouse awake for its auto-stop window.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .dbx import DbxError, api

log = logging.getLogger("launchpad.sql")

_CASTS = {
    "INT": int, "BIGINT": int, "SMALLINT": int, "TINYINT": int, "LONG": int, "SHORT": int, "BYTE": int,
    "DOUBLE": float, "FLOAT": float, "DECIMAL": float,
    "BOOLEAN": lambda v: str(v).lower() == "true",
}

MISSING_TABLE_CODES = ("TABLE_OR_VIEW_NOT_FOUND", "SCHEMA_NOT_FOUND", "CATALOG_NOT_FOUND")


class SqlError(RuntimeError):
    def __init__(self, message: str, code: str | None = None, state: str | None = None):
        super().__init__(message)
        self.code = code
        self.state = state

    @property
    def missing_table(self) -> bool:
        text = f"{self.code or ''} {self}".upper()
        return any(c in text for c in MISSING_TABLE_CODES)

    @property
    def permission(self) -> bool:
        text = f"{self.code or ''} {self}".upper()
        return "PERMISSION_DENIED" in text or "INSUFFICIENT_PERMISSIONS" in text


@dataclass
class SqlResult:
    statement_id: str | None
    columns: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    truncated: bool = False

    def dicts(self) -> list[dict]:
        return [dict(zip(self.columns, r, strict=False)) for r in self.rows]


def nocache_comment() -> str:
    """Unique comment so the query result cache can't answer (fair latency comparisons)."""
    return f"/* launchpad:nocache {uuid.uuid4()} */"


def _cast(v: Any, t: str | None) -> Any:
    if v is None or not t:
        return v
    fn = _CASTS.get(t.upper())
    if not fn:
        return v
    try:
        return fn(v)
    except (TypeError, ValueError):
        return v


# ---- warehouse state (cheap metadata call; does NOT wake or keep a warehouse awake) ------------------------
_state_cache: dict[str, tuple[float, dict]] = {}
_state_lock = threading.Lock()


def warehouse_info(warehouse_id: str, max_age_s: float = 5.0) -> dict:
    now = time.time()
    with _state_lock:
        hit = _state_cache.get(warehouse_id)
        if hit and now - hit[0] < max_age_s:
            return hit[1]
    try:
        d = api("GET", f"/api/2.0/sql/warehouses/{warehouse_id}", timeout=15)
        info = {
            "id": warehouse_id,
            "name": d.get("name"),
            "state": d.get("state", "UNKNOWN"),
            "type": d.get("warehouse_type"),
            "size": d.get("cluster_size"),
            "auto_stop_mins": d.get("auto_stop_mins"),
            "serverless": d.get("enable_serverless_compute"),
        }
    except DbxError as exc:
        info = {"id": warehouse_id, "state": "UNAVAILABLE", "error": str(exc)[:300], "forbidden": exc.forbidden}
    with _state_lock:
        _state_cache[warehouse_id] = (now, info)
    return info


def forget_state(warehouse_id: str) -> None:
    with _state_lock:
        _state_cache.pop(warehouse_id, None)


def execute(
    warehouse_id: str,
    statement: str,
    *,
    parameters: list[dict] | None = None,
    catalog: str | None = None,
    schema: str | None = None,
    timeout_s: float = 50.0,
    row_limit: int | None = None,
    on_progress=None,
) -> SqlResult:
    """Run one statement and return all rows (INLINE / JSON_ARRAY).

    `timeout_s` is a hard cap: the statement is cancelled afterwards and SqlError(state='TIMEOUT') is raised.
    `on_progress(state)` is called while the statement is PENDING/RUNNING (e.g. warehouse cold start).
    """
    if not warehouse_id:
        raise SqlError("No SQL warehouse configured", code="NO_WAREHOUSE")
    wait = max(5, min(50, int(timeout_s)))
    body: dict[str, Any] = {
        "warehouse_id": warehouse_id,
        "statement": statement,
        "wait_timeout": f"{wait}s",
        "on_wait_timeout": "CONTINUE",
        "format": "JSON_ARRAY",
        "disposition": "INLINE",
    }
    if parameters:
        body["parameters"] = parameters
    if catalog:
        body["catalog"] = catalog
    if schema:
        body["schema"] = schema
    if row_limit:
        body["row_limit"] = int(row_limit)

    t0 = time.perf_counter()
    try:
        resp = api("POST", "/api/2.0/sql/statements", body=body, timeout=wait + 15)
    except DbxError as exc:
        raise SqlError(str(exc), code=exc.code or (f"HTTP_{exc.status}" if exc.status else None)) from exc
    sid = resp.get("statement_id")
    deadline = t0 + timeout_s
    delay = 0.15
    while (resp.get("status") or {}).get("state") in ("PENDING", "RUNNING"):
        if on_progress:
            try:
                on_progress((resp.get("status") or {}).get("state"))
            except Exception:
                pass
        if time.perf_counter() > deadline:
            try:
                api("POST", f"/api/2.0/sql/statements/{sid}/cancel", timeout=10)
            except DbxError:
                pass
            raise SqlError(f"Statement did not finish within {timeout_s:.0f}s", code="TIMEOUT", state="TIMEOUT")
        time.sleep(delay)
        delay = min(delay * 1.6, 1.5)
        try:
            resp = api("GET", f"/api/2.0/sql/statements/{sid}", timeout=20)
        except DbxError as exc:
            raise SqlError(str(exc), code=exc.code) from exc

    status = resp.get("status") or {}
    state = status.get("state", "UNKNOWN")
    if state != "SUCCEEDED":
        err = status.get("error") or {}
        raise SqlError(err.get("message") or f"Statement {state}", code=err.get("error_code"), state=state)

    manifest = resp.get("manifest") or {}
    cols = (manifest.get("schema") or {}).get("columns") or []
    result = SqlResult(statement_id=sid)
    result.columns = [c.get("name") for c in cols]
    result.types = [c.get("type_name") for c in cols]
    rows: list[list[Any]] = []
    chunk = resp.get("result") or {}
    while True:
        rows.extend(chunk.get("data_array") or [])
        nxt = chunk.get("next_chunk_internal_link")
        if not nxt or (row_limit and len(rows) >= row_limit):
            break
        chunk = api("GET", nxt, timeout=30)
    result.rows = [[_cast(v, t) for v, t in zip(r, result.types, strict=False)] for r in rows]
    result.truncated = bool(manifest.get("truncated"))
    result.elapsed_ms = (time.perf_counter() - t0) * 1000
    return result
