"""Workspace client + a thin, fast REST helper.

In Databricks Apps the SDK authenticates as the app's service principal (DATABRICKS_CLIENT_ID/SECRET are injected).
Locally it uses a CLI profile (DATABRICKS_CONFIG_PROFILE). REST calls go through one keep-alive httpx client so the
latency race measures the engines, not TLS handshakes.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import httpx
from databricks.sdk import WorkspaceClient

from .config import settings

log = logging.getLogger("launchpad.dbx")

_lock = threading.Lock()
_client: WorkspaceClient | None = None
_wsid: str | None = None
_http = httpx.Client(
    timeout=httpx.Timeout(60.0, connect=10.0),
    limits=httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=120),
    headers={"User-Agent": "e2e-quickstart-ops-console/1.0"},
)


class DbxError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code

    @property
    def not_found(self) -> bool:
        return self.status == 404 or (self.code or "") in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND")

    @property
    def forbidden(self) -> bool:
        return self.status in (401, 403) or (self.code or "") in ("PERMISSION_DENIED", "UNAUTHENTICATED")


def client() -> WorkspaceClient:
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                s = settings()
                if os.environ.get("DATABRICKS_CLIENT_ID") or not s.profile:
                    _client = WorkspaceClient()
                else:
                    _client = WorkspaceClient(profile=s.profile)
    return _client


def host() -> str:
    h = (client().config.host or os.environ.get("DATABRICKS_HOST") or "").rstrip("/")
    if h and not h.startswith("http"):
        h = "https://" + h
    return h


def workspace_id() -> str | None:
    global _wsid
    if _wsid:
        return _wsid
    env = os.environ.get("DATABRICKS_WORKSPACE_ID")
    if env:
        _wsid = env.strip()
        return _wsid
    try:
        _wsid = str(client().get_workspace_id())
    except Exception as exc:  # pragma: no cover - network
        log.warning("could not resolve workspace id: %s", exc)
    return _wsid


def auth_headers() -> dict[str, str]:
    return dict(client().config.authenticate())


def bearer_token() -> str:
    return auth_headers().get("Authorization", "").split(" ", 1)[-1]


def http() -> httpx.Client:
    return _http


def _raise_for(resp: httpx.Response, method: str, path: str) -> None:
    if resp.status_code < 400:
        return
    code = None
    msg = resp.text[:600]
    try:
        payload = resp.json()
        code = payload.get("error_code")
        msg = payload.get("message") or msg
    except Exception:
        pass
    raise DbxError(f"{method} {path} -> HTTP {resp.status_code}: {msg}", status=resp.status_code, code=code)


def api(
    method: str,
    path: str,
    body: dict | None = None,
    params: dict | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> Any:
    """Call a workspace REST API as the app identity. Retries idempotent GETs on 429/5xx."""
    url = host() + path
    attempt = 0
    while True:
        try:
            resp = _http.request(method, url, json=body, params=params, headers=auth_headers(), timeout=timeout)
        except httpx.TransportError as exc:
            if method.upper() == "GET" and attempt < retries:
                attempt += 1
                time.sleep(0.5 * attempt)
                continue
            raise DbxError(f"{method} {path} failed: {exc}") from exc
        if resp.status_code in (429, 502, 503, 504) and method.upper() == "GET" and attempt < retries:
            attempt += 1
            time.sleep(0.7 * attempt)
            continue
        _raise_for(resp, method, path)
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError:
            return {"raw": resp.text}


def current_user_name() -> str | None:
    try:
        return client().current_user.me().user_name
    except Exception as exc:  # pragma: no cover - network
        log.warning("current_user.me failed: %s", exc)
        return None


def ui_url(path: str) -> str:
    """Workspace UI URL with the ?o=<workspace id> hint so links open in the right workspace."""
    wsid = workspace_id()
    sep = "&" if "?" in path else "?"
    return f"{host()}{path}{sep}o={wsid}" if wsid else f"{host()}{path}"
