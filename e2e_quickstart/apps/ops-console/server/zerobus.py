"""Optional Zerobus Ingest: one event per order into <c>.<s>.bronze_app_events via the Zerobus REST API.

Auth: the app's own service principal (DATABRICKS_CLIENT_ID/SECRET, injected by Databricks Apps) exchanges client
credentials for a Zerobus-scoped OAuth token at <host>/oidc/v1/token. Events are sent by a background sender so
order latency stays low; failures only flip the status to "unavailable" (orders never fail because of it).
"""

from __future__ import annotations

import collections
import json
import logging
import os
import queue
import threading
import time
from typing import Any

import httpx

from .config import settings
from .dbx import DbxError, api, host, workspace_id

log = logging.getLogger("launchpad.zerobus")

_q: queue.Queue = queue.Queue(maxsize=2000)
_token: tuple[float, str] | None = None
_endpoint: str | None = None
_started = False
_start_lock = threading.Lock()
_delivery: collections.OrderedDict[str, str] = collections.OrderedDict()

status: dict[str, Any] = {"state": "unknown", "detail": None, "sent": 0, "failed": 0, "last_ok_at": None,
                          "endpoint": None, "table": None}


def _creds() -> tuple[str | None, str | None]:
    cid = os.environ.get("LP_ZEROBUS_CLIENT_ID") or os.environ.get("DATABRICKS_CLIENT_ID")
    sec = os.environ.get("LP_ZEROBUS_CLIENT_SECRET") or os.environ.get("DATABRICKS_CLIENT_SECRET")
    return cid, sec


def enabled() -> bool:
    s = settings()
    if s.mock:
        return True
    if s.zerobus_mode == "off" or not s.has_schema:
        return False
    cid, sec = _creds()
    return bool(cid and sec)


def describe() -> dict:
    s = settings()
    if s.mock:
        return {**status, "state": "ready", "detail": "mock mode", "table": "mock.bronze_app_events"}
    if s.zerobus_mode == "off":
        return {**status, "state": "off", "detail": "disabled in this app's configuration"}
    if not enabled():
        return {**status, "state": "unavailable",
                "detail": "needs the app service principal credentials (works in the deployed app)"}
    return dict(status)


def _domain() -> str:
    h = host()
    if h.endswith(".azuredatabricks.net"):
        return "azuredatabricks.net"
    if ".gcp.databricks.com" in h:
        return "gcp.databricks.com"
    return "cloud.databricks.com"


def endpoint() -> str:
    global _endpoint
    s = settings()
    if s.zerobus_endpoint:
        return s.zerobus_endpoint.rstrip("/")
    if _endpoint:
        return _endpoint
    region = None
    try:
        region = api("GET", "/api/2.1/unity-catalog/metastore_summary", timeout=20).get("region")
    except DbxError as exc:
        log.warning("metastore_summary failed: %s", exc)
    if not region:
        pghost = s.pg_host or ""
        # Lakebase hosts look like ep-xxx.database.<region>.cloud.databricks.com
        parts = pghost.split(".")
        if "database" in parts and parts.index("database") + 1 < len(parts):
            region = parts[parts.index("database") + 1]
    if not region:
        raise RuntimeError("could not determine the workspace region; the Zerobus endpoint must be set explicitly")
    _endpoint = f"https://{workspace_id()}.zerobus.{region}.{_domain()}"
    return _endpoint


def _get_token() -> str:
    global _token
    now = time.time()
    if _token and now < _token[0]:
        return _token[1]
    s = settings()
    cid, sec = _creds()
    wsid = workspace_id()
    table = s.plain(s.zerobus_table)
    authorization_details = [
        {"type": "unity_catalog_privileges", "privileges": ["USE CATALOG"], "object_type": "CATALOG",
         "object_full_path": s.catalog},
        {"type": "unity_catalog_privileges", "privileges": ["USE SCHEMA"], "object_type": "SCHEMA",
         "object_full_path": f"{s.catalog}.{s.schema}"},
        {"type": "unity_catalog_privileges", "privileges": ["SELECT", "MODIFY"], "object_type": "TABLE",
         "object_full_path": table, "operations": ["zerobuswrite"]},
    ]
    resp = httpx.post(
        f"{host()}/oidc/v1/token",
        auth=(cid or "", sec or ""),
        data={
            "grant_type": "client_credentials",
            "scope": "zerobus",
            "resource": f"api://databricks/workspaces/{wsid}/zerobusDirectWriteApi",
            "authorization_details": json.dumps(authorization_details),
        },
        timeout=20,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"token request failed: HTTP {resp.status_code} {resp.text[:300]}")
    data = resp.json()
    tok = data["access_token"]
    ttl = int(data.get("expires_in", 3600))
    _token = (now + max(60, ttl - 300), tok)
    return tok


def _send(batch: list[dict]) -> None:
    global _token
    s = settings()
    table = s.plain(s.zerobus_table)
    status["table"] = table
    url = f"{endpoint()}/zerobus/v1/tables/{table}/insert"
    status["endpoint"] = url
    records = [b["record"] for b in batch]
    for attempt in range(2):
        resp = httpx.post(url, headers={"Authorization": f"Bearer {_get_token()}", "Content-Type": "application/json"},
                          content=json.dumps(records), timeout=20)
        if resp.status_code == 401 and attempt == 0:
            _token = None
            continue
        break
    if resp.status_code >= 400:
        raise RuntimeError(f"insert failed: HTTP {resp.status_code} {resp.text[:300]}")


def _mark(order_id: str, result: str) -> None:
    _delivery[order_id] = result
    while len(_delivery) > 1000:
        _delivery.popitem(last=False)


def _worker() -> None:
    while True:
        first = _q.get()
        batch = [first]
        deadline = time.time() + 0.4
        while len(batch) < 50 and time.time() < deadline:
            try:
                batch.append(_q.get(timeout=max(0.01, deadline - time.time())))
            except queue.Empty:
                break
        try:
            _send(batch)
            for b in batch:
                _mark(b["order_id"], "sent")
            status.update(state="ready", detail=None, sent=status["sent"] + len(batch),
                          last_ok_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        except Exception as exc:
            for b in batch:
                _mark(b["order_id"], "failed")
            status.update(state="unavailable", detail=str(exc)[:400], failed=status["failed"] + len(batch))
            log.warning("Zerobus send failed: %s", exc)


def _ensure_worker() -> None:
    global _started
    if _started:
        return
    with _start_lock:
        if not _started:
            threading.Thread(target=_worker, name="zerobus-sender", daemon=True).start()
            _started = True


def submit_order_event(order: dict) -> str:
    """Queue one `order_placed` event; returns the initial delivery state for the UI."""
    s = settings()
    if s.mock:
        _mark(order["order_id"], "sent")
        status.update(state="ready", sent=status["sent"] + 1)
        return "sent"
    if not enabled():
        return "off"
    record = {
        "event_id": order["order_id"],
        "event_ts": int(time.time() * 1_000_000),  # epoch microseconds (Zerobus TIMESTAMP)
        "event_type": "order_placed",
        "customer_id": order.get("customer_id"),
        "product_id": order.get("product_id"),
        "quantity": int(order.get("quantity") or 0),
        "amount": float(order.get("amount") or 0.0),
        "source": f"app:{s.app_name}",
    }
    _ensure_worker()
    try:
        _q.put_nowait({"order_id": order["order_id"], "record": record})
    except queue.Full:
        _mark(order["order_id"], "dropped")
        return "dropped"
    _mark(order["order_id"], "queued")
    return "queued"


def delivery(order_id: str) -> str | None:
    return _delivery.get(order_id)
