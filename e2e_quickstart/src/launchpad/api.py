"""REST + SQL helpers on top of the Databricks SDK.

Use `call()` for preview/unstable APIs (Lakehouse//RT warehouses, Lakebase postgres, Genie, alerts v2,
settings v2, lakeview) so the code works across SDK versions. Use `run_sql()` for SQL (Statement Execution API).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from databricks.sdk import WorkspaceClient

RETRYABLE_STATUS = (429, 500, 502, 503, 504)


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, error_code: str | None = None, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.error_code = error_code
        self.payload = payload

    @property
    def not_found(self) -> bool:
        return self.status == 404 or (self.error_code or "") in (
            "RESOURCE_DOES_NOT_EXIST",
            "NOT_FOUND",
            "DOES_NOT_EXIST",
        )


def client(profile: str | None = None) -> WorkspaceClient:
    """Workspace client: notebook/job/app auth when running in Databricks, CLI profile locally."""
    if profile:
        return WorkspaceClient(profile=profile)
    return WorkspaceClient()


def _status_of(exc: Exception) -> tuple[int | None, str | None]:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    code = getattr(exc, "error_code", None)
    msg = str(exc)
    if status is None:
        for s in (404, 400, 401, 403, 409, 429, 500, 502, 503, 504):
            if f"{s}" in msg[:40]:
                status = s
                break
    if status is None and code in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"):
        status = 404
    if status is None and ("does not exist" in msg.lower() or "not found" in msg.lower()):
        status = 404
    return status, code


def call(
    w: WorkspaceClient,
    method: str,
    path: str,
    body: dict | None = None,
    query: dict | None = None,
    retries: int = 4,
    backoff_s: float = 2.0,
) -> Any:
    """Call a workspace REST endpoint. Retries on 429/5xx. Raises ApiError (check `.not_found`)."""
    attempt = 0
    while True:
        try:
            return w.api_client.do(method.upper(), path, query=query, body=body)
        except Exception as exc:  # databricks.sdk.errors.* or requests errors
            status, code = _status_of(exc)
            if status in RETRYABLE_STATUS and attempt < retries:
                attempt += 1
                time.sleep(backoff_s * (2 ** (attempt - 1)))
                continue
            raise ApiError(f"{method.upper()} {path} failed: {exc}", status=status, error_code=code) from exc


def get_or_none(w: WorkspaceClient, path: str, query: dict | None = None) -> Any:
    try:
        return call(w, "GET", path, query=query)
    except ApiError as e:
        if e.not_found:
            return None
        raise


# --------------------------------------------------------------------------------------
# SQL via the Statement Execution API
# --------------------------------------------------------------------------------------
@dataclass
class SqlResult:
    statement_id: str | None
    state: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    client_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.state == "SUCCEEDED"

    def dicts(self) -> list[dict]:
        return [dict(zip(self.columns, r)) for r in self.rows]

    def scalar(self) -> Any:
        return self.rows[0][0] if self.rows and self.rows[0] else None

    def raise_for_error(self) -> SqlResult:
        if not self.ok:
            raise ApiError(f"SQL failed ({self.state}): {self.error}", error_code=self.error_code)
        return self


_TYPE_CASTS = {
    "INT": int,
    "BIGINT": int,
    "SMALLINT": int,
    "TINYINT": int,
    "LONG": int,
    "SHORT": int,
    "BYTE": int,
    "DOUBLE": float,
    "FLOAT": float,
    "DECIMAL": float,
    "BOOLEAN": lambda v: str(v).lower() == "true",
}


def _cast(value: Any, type_name: str | None) -> Any:
    if value is None or type_name is None:
        return value
    fn = _TYPE_CASTS.get(type_name.upper())
    if fn is None:
        return value
    try:
        return fn(value)
    except (TypeError, ValueError):
        return value


def nocache_marker() -> str:
    """A unique SQL comment that defeats the query result cache for benchmarking."""
    return f"/* launchpad:nocache {uuid.uuid4().hex[:12]} */"


def run_sql(
    w: WorkspaceClient,
    warehouse_id: str,
    statement: str,
    *,
    parameters: list[dict] | None = None,
    catalog: str | None = None,
    schema: str | None = None,
    wait_timeout: str = "50s",
    timeout_s: float = 900,
    row_limit: int | None = None,
    raise_on_error: bool = True,
    cast_types: bool = True,
) -> SqlResult:
    """Execute one SQL statement and return all rows (INLINE / JSON_ARRAY, follows result chunks)."""
    body: dict[str, Any] = {
        "warehouse_id": warehouse_id,
        "statement": statement,
        "wait_timeout": wait_timeout,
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
        body["row_limit"] = row_limit

    t0 = time.perf_counter()
    resp = call(w, "POST", "/api/2.0/sql/statements", body=body)
    sid = resp.get("statement_id")
    deadline = time.time() + timeout_s
    delay = 0.5
    while resp.get("status", {}).get("state") in ("PENDING", "RUNNING"):
        if time.time() > deadline:
            try:
                call(w, "POST", f"/api/2.0/sql/statements/{sid}/cancel")
            finally:
                pass
            res = SqlResult(sid, "TIMEOUT", error=f"timed out after {timeout_s}s", client_ms=(time.perf_counter() - t0) * 1000)
            if raise_on_error:
                res.raise_for_error()
            return res
        time.sleep(delay)
        delay = min(delay * 1.5, 5.0)
        resp = call(w, "GET", f"/api/2.0/sql/statements/{sid}")

    status = resp.get("status", {})
    state = status.get("state", "UNKNOWN")
    result = SqlResult(sid, state, client_ms=(time.perf_counter() - t0) * 1000)
    if state != "SUCCEEDED":
        err = status.get("error", {}) or {}
        result.error = err.get("message") or str(status)
        result.error_code = err.get("error_code")
        if raise_on_error:
            result.raise_for_error()
        return result

    manifest = resp.get("manifest", {}) or {}
    cols = (manifest.get("schema", {}) or {}).get("columns", []) or []
    result.columns = [c.get("name") for c in cols]
    types = [c.get("type_name") for c in cols]
    rows: list[list[Any]] = []
    chunk = resp.get("result", {}) or {}
    while True:
        rows.extend(chunk.get("data_array", []) or [])
        nxt = chunk.get("next_chunk_internal_link")
        if not nxt:
            break
        chunk = call(w, "GET", nxt)
    if cast_types:
        rows = [[_cast(v, t) for v, t in zip(r, types)] for r in rows]
    result.rows = rows
    return result


def sql_literal(value: Any) -> str:
    """Render a Python value as a safe SQL literal (for code-generated SQL only; prefer parameters)."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    s = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{s}'"


def workspace_id(w: WorkspaceClient) -> str | None:
    """Numeric workspace id (SDK reads the X-Databricks-Org-Id response header)."""
    try:
        return str(w.get_workspace_id())
    except Exception:
        import re

        m = re.search(r"adb-(\d+)", w.config.host or "")
        return m.group(1) if m else None


def current_user(w: WorkspaceClient) -> str:
    return w.current_user.me().user_name
