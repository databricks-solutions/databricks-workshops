"""Statement execution on either engine, warehouse lifecycle, server-side timings, and concurrency.

Serverless SQL uses the v1 Statement Execution API (`/api/2.0/sql/statements`, warehouse_id in the body).
Lakehouse//RT uses the warehouse-scoped statements endpoint (`/api/2.0/sql/warehouses/{id}/statements`), which
returns the same manifest and result shape. Both are called through `launchpad.api.call` for retries.
"""

from __future__ import annotations

import concurrent.futures as cf
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .. import api
from . import sqltext

RUNNING_STATES = ("PENDING", "RUNNING")
ERR_TIMEOUT = "QUERY_EXECUTION_TIMEOUT_EXCEEDED"


@dataclass
class Exec:
    engine: str
    statement_id: str | None
    status: str  # SUCCEEDED | FAILED | CANCELED | TIMEOUT
    kind: str  # ok | guardrail | unsupported | access | timeout | error
    client_ms: float
    error_code: str | None = None
    error: str | None = None
    rows: int | None = None
    started_at: float = 0.0

    @property
    def ok(self) -> bool:
        return self.kind == "ok"


_ACCESS_CODES = frozenset({
    "PERMISSION_DENIED", "INSUFFICIENT_PERMISSIONS", "TABLE_OR_VIEW_NOT_FOUND", "SCHEMA_NOT_FOUND",
    "CATALOG_NOT_FOUND", "NOT_FOUND", "UNAUTHORIZED_ACCESS",
})
_ACCESS_TEXT = ("table_or_view_not_found", "schema_not_found", "catalog_not_found", "insufficient_permissions",
                "permission_denied", "permission", "not authorized", "does not have", "42501")
_UNSUPPORTED_CODES = frozenset({"UNSUPPORTED_FEATURE", "REYDEN_UNSUPPORTED_FEATURE"})


def classify_error(code: str | None, message: str | None, status: str | None = None) -> str:
    """Map a Statement Execution outcome to: ok | guardrail | unsupported | access | timeout | error.

    guardrail: QUERY_RESOURCE_LIMIT_EXCEEDED / QUERY_EXECUTION_TIMEOUT_EXCEEDED (SQLSTATE 53400 family).
    unsupported: UNSUPPORTED_FEATURE (SQLSTATE 0A000). access: UC permission or missing object (run is skipped,
    not counted against the engine). timeout: our own client deadline.
    """
    c = (code or "").upper()
    m = (message or "").lower()
    if status == "TIMEOUT":
        return "timeout"
    if c == ERR_TIMEOUT or c == "QUERY_RESOURCE_LIMIT_EXCEEDED" or "53400" in m or "query_resource_limit" in m \
            or "query_execution_timeout" in m:
        return "guardrail"
    if c in _ACCESS_CODES or any(s in m for s in _ACCESS_TEXT):
        return "access"
    if c in _UNSUPPORTED_CODES or "0a000" in m or "unsupported_feature" in m:
        return "unsupported"
    if status == "SUCCEEDED":
        return "ok"
    return "error"


class Engine:
    """One warehouse as a benchmark target. `name` is 'sql' or 'rt'."""

    def __init__(self, w, warehouse_id: str, name: str):
        if name not in ("sql", "rt"):
            raise ValueError(name)
        self.w = w
        self.warehouse_id = warehouse_id
        self.name = name

    # -- REST paths -------------------------------------------------------------------------------------
    def _submit_path(self) -> str:
        if self.name == "rt":
            return f"/api/2.0/sql/warehouses/{self.warehouse_id}/statements"
        return "/api/2.0/sql/statements"

    def _status_path(self, sid: str) -> str:
        if self.name == "rt":
            return f"/api/2.0/sql/warehouses/{self.warehouse_id}/statements/{sid}"
        return f"/api/2.0/sql/statements/{sid}"

    def _cancel_path(self, sid: str) -> str:
        if self.name == "rt":
            return f"/api/2.0/sql/warehouses/{self.warehouse_id}/statements/{sid}/cancel"
        return f"/api/2.0/sql/statements/{sid}/cancel"

    # -- execution --------------------------------------------------------------------------------------
    def execute(self, sql: str, *, deadline_s: float | None = None, catalog: str | None = None) -> Exec:
        body: dict = {
            "statement": sql,
            "wait_timeout": "50s",
            "on_wait_timeout": "CONTINUE",
            "format": "JSON_ARRAY",
            "disposition": "INLINE",
        }
        if self.name == "sql":
            body["warehouse_id"] = self.warehouse_id
        if catalog:
            body["catalog"] = catalog
        t0 = time.perf_counter()
        try:
            resp = api.call(self.w, "POST", self._submit_path(), body=body, retries=2)
        except api.ApiError as exc:
            ms = (time.perf_counter() - t0) * 1000
            kind = classify_error(exc.error_code, str(exc))
            return Exec(self.name, None, "FAILED", kind, ms, exc.error_code, str(exc)[:500])
        sid = resp.get("statement_id")
        state = (resp.get("status") or {}).get("state", "UNKNOWN")
        while state in RUNNING_STATES:
            if deadline_s is not None and (time.perf_counter() - t0) > deadline_s:
                try:
                    api.call(self.w, "POST", self._cancel_path(sid), retries=1)
                except api.ApiError:
                    pass
                return Exec(self.name, sid, "TIMEOUT", "timeout", (time.perf_counter() - t0) * 1000,
                            ERR_TIMEOUT, f"client deadline {deadline_s:.0f}s exceeded")
            time.sleep(0.2)
            resp = api.call(self.w, "GET", self._status_path(sid), retries=2)
            state = (resp.get("status") or {}).get("state", "UNKNOWN")
        ms = (time.perf_counter() - t0) * 1000
        status = resp.get("status") or {}
        if state == "SUCCEEDED":
            rows = (resp.get("manifest") or {}).get("total_row_count")
            return Exec(self.name, sid, state, "ok", ms, rows=rows)
        err = status.get("error") or {}
        code = err.get("error_code")
        msg = err.get("message") or str(status)
        return Exec(self.name, sid, state, classify_error(code, msg, state), ms, code, msg[:500])

    def cancel(self, sid: str) -> None:
        try:
            api.call(self.w, "POST", self._cancel_path(sid), retries=1)
        except api.ApiError:
            pass

    def run_rows(self, sql: str) -> list[list]:
        """Helper for small sample queries. Raises on failure."""
        res = api.run_sql(self.w, self.warehouse_id, sql)
        return res.rows


# ---- warehouse lifecycle --------------------------------------------------------------------------------
def get_warehouse(w, warehouse_id: str) -> dict:
    return api.call(w, "GET", f"/api/2.0/sql/warehouses/{warehouse_id}")


def warehouse_state(w, warehouse_id: str) -> str:
    return get_warehouse(w, warehouse_id).get("state", "UNKNOWN")


def start_warehouse(w, warehouse_id: str) -> None:
    api.call(w, "POST", f"/api/2.0/sql/warehouses/{warehouse_id}/start")


def stop_warehouse(w, warehouse_id: str) -> None:
    api.call(w, "POST", f"/api/2.0/sql/warehouses/{warehouse_id}/stop")


def wait_for_state(w, warehouse_id: str, states: tuple[str, ...], timeout_s: float = 900, poll_s: float = 3) -> str:
    deadline = time.time() + timeout_s
    st = warehouse_state(w, warehouse_id)
    while st not in states:
        if time.time() > deadline:
            raise TimeoutError(f"warehouse {warehouse_id} still {st} after {timeout_s:.0f}s (wanted {states})")
        time.sleep(poll_s)
        st = warehouse_state(w, warehouse_id)
    return st


# ---- server-side timings -------------------------------------------------------------------------------
SERVER_FIELDS = (
    "total_duration_ms", "execution_duration_ms", "compilation_duration_ms",
    "waiting_for_compute_duration_ms", "result_fetch_duration_ms",
)


def server_timings_sql(workspace_id: str, statement_ids: list[str], earliest_iso: str) -> str:
    ids = ", ".join("'" + s + "'" for s in statement_ids)
    cols = ", ".join(SERVER_FIELDS)
    return (
        f"/* {sqltext.OWN_MARKER}fit server-timings */ SELECT statement_id, compute.warehouse_id AS warehouse_id, "
        f"{cols} FROM system.query.history WHERE workspace_id = '{workspace_id}' "
        f"AND start_time >= CAST('{earliest_iso}' AS TIMESTAMP) AND statement_id IN ({ids})"
    )


def fetch_server_timings(
    w, sql_warehouse_id: str, workspace_id: str, statement_ids: list[str], earliest_iso: str,
    *, timeout_s: float = 600, poll_s: float = 30, log: Callable[[str], None] = print,
) -> dict[str, dict]:
    """Poll system.query.history until every statement id shows up (lag is minutes) or the timeout passes."""
    want = {s for s in statement_ids if s}
    got: dict[str, dict] = {}
    deadline = time.time() + timeout_s
    first = True
    while want and (first or time.time() < deadline):
        if not first:
            time.sleep(poll_s)
        first = False
        pending = sorted(want - set(got))
        for i in range(0, len(pending), 300):
            chunk = pending[i : i + 300]
            res = api.run_sql(w, sql_warehouse_id, server_timings_sql(workspace_id, chunk, earliest_iso),
                              raise_on_error=False)
            if not res.ok:
                log(f"server timings query failed: {res.error}")
                continue
            for row in res.dicts():
                if row.get("total_duration_ms") is not None:  # row may exist before its timings are final
                    got[row["statement_id"]] = row
        want = {s for s in want if s not in got}
        if not want:
            break
    return got


# ---- concurrency ----------------------------------------------------------------------------------------
@dataclass
class ConcurrencyResult:
    engine: str
    threads: int
    seconds: float
    completed: int = 0
    errors: int = 0
    latencies_ms: list = field(default_factory=list)
    error_kinds: dict = field(default_factory=dict)

    @property
    def qps(self) -> float:
        return self.completed / self.seconds if self.seconds else 0.0


def run_concurrency(
    engine: Engine,
    make_sql: Callable[[random.Random], str],
    *,
    threads: int,
    seconds: float,
    seed: int = 7,
) -> ConcurrencyResult:
    """Each thread loops point lookups with a fresh key until the deadline."""
    res = ConcurrencyResult(engine.name, threads, seconds)
    lock = threading.Lock()
    end = time.time() + seconds

    def worker(idx: int) -> None:
        rng = random.Random(seed * 1000 + idx)
        while time.time() < end:
            ex = engine.execute(make_sql(rng))
            with lock:
                if ex.ok:
                    res.completed += 1
                    res.latencies_ms.append(ex.client_ms)
                else:
                    res.errors += 1
                    res.error_kinds[ex.kind] = res.error_kinds.get(ex.kind, 0) + 1

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(worker, range(threads)))
    res.seconds = max(time.time() - t0, 0.001)
    return res
