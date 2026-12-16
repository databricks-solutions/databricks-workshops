"""Lakebase (Postgres) access: OAuth-token connection pool, app-table bootstrap, privilege checks.

The pool keeps no idle connections longer than 4 minutes (Lakebase scales to zero after 5 idle minutes), and the
app never pings Postgres in the background.
"""

from __future__ import annotations

import logging
import threading
import os
import time
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import sql as pgsql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings
from .dbx import client, current_user_name

log = logging.getLogger("launchpad.lakebase")

# Exact DDL from docs/CONTRACTS.md §6.3
DDL_APP_ORDERS = (
    "CREATE TABLE IF NOT EXISTS app_orders (order_id UUID PRIMARY KEY, customer_id TEXT, product_id TEXT, "
    "store_id TEXT, quantity INT, amount NUMERIC(12,2), status TEXT, created_at TIMESTAMPTZ)"
)
DDL_INVENTORY = (
    "CREATE TABLE IF NOT EXISTS inventory (store_id TEXT, product_id TEXT, on_hand INT, reserved INT, "
    "updated_at TIMESTAMPTZ, PRIMARY KEY (store_id, product_id))"
)

_lock = threading.Lock()
_pool: ConnectionPool | None = None
_token: tuple[float, str] | None = None
_conninfo_cache: dict | None = None
_endpoint_cache: tuple[float, dict] | None = None

status: dict[str, Any] = {
    "configured": False,
    "bootstrapped": False,
    "ops_ready": False,
    "can_write_orders": False,
    "can_write_inventory": False,
    "created": [],
    "error": None,
    "role": None,
    "checked_at": None,
}


class LakebaseUnavailable(RuntimeError):
    pass


def _fresh_token() -> str:
    global _token
    now = time.time()
    if _token and now - _token[0] < 40 * 60:
        return _token[1]
    cred = client().postgres.generate_database_credential(endpoint=settings().endpoint_name)
    _token = (now, cred.token)
    return cred.token


class _OAuthConnection(psycopg.Connection):
    """psycopg connection that injects a fresh Lakebase OAuth credential as the password."""

    @classmethod
    def connect(cls, conninfo: str = "", **kwargs):  # type: ignore[override]
        kwargs["password"] = _fresh_token()
        return super().connect(conninfo, **kwargs)


def endpoint_info(max_age_s: float = 10.0) -> dict:
    """Endpoint metadata (state/host). Cheap control-plane call; does not wake the compute."""
    global _endpoint_cache
    now = time.time()
    if _endpoint_cache and now - _endpoint_cache[0] < max_age_s:
        return _endpoint_cache[1]
    s = settings()
    try:
        e = client().postgres.get_endpoint(name=s.endpoint_name)
        st = e.status
        info = {
            "name": s.endpoint_name,
            "state": str(getattr(st, "current_state", None) or "UNKNOWN").split(".")[-1],
            "host": getattr(getattr(st, "hosts", None), "host", None),
            "min_cu": getattr(st, "autoscaling_limit_min_cu", None),
            "max_cu": getattr(st, "autoscaling_limit_max_cu", None),
            "suspend_timeout": getattr(st, "suspend_timeout_duration", None),
        }
    except Exception as exc:
        info = {"name": s.endpoint_name, "state": "UNKNOWN", "error": str(exc)[:300]}
    _endpoint_cache = (now, info)
    return info


def _conninfo() -> dict:
    global _conninfo_cache
    if _conninfo_cache:
        return _conninfo_cache
    s = settings()
    host = s.pg_host or endpoint_info().get("host")
    user = s.pg_user or current_user_name()
    if not host or not user:
        raise LakebaseUnavailable("Lakebase is not configured (no PGHOST/endpoint host or PGUSER)")
    _conninfo_cache = {
        "host": host,
        "port": s.pg_port,
        "dbname": s.pg_database,
        "user": user,
        "sslmode": s.pg_sslmode,
    }
    return _conninfo_cache


def configured() -> bool:
    s = settings()
    if s.mock:
        return True
    try:
        _conninfo()
        return True
    except Exception:
        return False


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                ci = _conninfo()
                conninfo = psycopg.conninfo.make_conninfo(**ci, connect_timeout=45, application_name="e2e-quickstart-ops")
                p = ConnectionPool(
                    conninfo,
                    connection_class=_OAuthConnection,
                    kwargs={"autocommit": True},
                    min_size=0,
                    max_size=8,
                    max_idle=240,  # close idle connections before Lakebase's 5-minute scale-to-zero window
                    max_lifetime=40 * 60,  # OAuth credentials live 60 minutes
                    timeout=75,
                    open=False,
                    name="lakebase",
                    # Lakebase terminates connections when it scales to zero; validate on checkout (one tiny round
                    # trip, outside the timed query) so a dead connection is replaced instead of failing a request.
                    check=ConnectionPool.check_connection,
                )
                p.open(wait=False)
                _pool = p
    return _pool


@contextmanager
def connection(timeout: float = 75):
    with pool().connection(timeout=timeout) as conn:
        yield conn


def timed_connection(timeout: float = 75):
    """Acquire a pooled connection and report how long acquisition took (includes wake-up if suspended)."""
    t0 = time.perf_counter()
    cm = pool().connection(timeout=timeout)
    conn = cm.__enter__()
    return cm, conn, (time.perf_counter() - t0) * 1000


def table_ident(qualified: str) -> pgsql.Composable:
    parts = [p.strip().strip('"') for p in qualified.split(".") if p.strip()]
    return pgsql.SQL(".").join(pgsql.Identifier(p) for p in parts)


def bootstrap() -> dict:
    """Create app_orders / inventory (Postgres schema public) IF NOT EXISTS and record what this role may do."""
    s = settings()
    if s.mock:
        status.update(configured=True, bootstrapped=True, ops_ready=True, can_write_orders=True,
                      can_write_inventory=True, role="mock", checked_at=time.time())
        return status
    try:
        _conninfo()
        status["configured"] = True
    except Exception as exc:
        status.update(configured=False, error=str(exc), checked_at=time.time())
        return status
    try:
        with connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT current_user, to_regclass('app_orders') IS NOT NULL, "
                        "to_regclass('inventory') IS NOT NULL")
            role, has_orders, has_inv = cur.fetchone()
            status["role"] = role
            created = []
            # The launch job (lakebase_setup, running as the project owner) creates the app tables so the demo owner
            # owns them (Genie Code missions ALTER them) and the app gets DML grants. Creating them here would make
            # the app's service principal the owner, so it's opt-in for standalone use only.
            creates = os.environ.get("LP_APP_CREATES_TABLES", "false").strip().lower() == "true"
            if not (has_orders and has_inv) and not creates:
                status["error"] = ("Lakebase tables app_orders / inventory don't exist yet — the launch job's "
                                   "lakebase_setup step creates them (re-run the launch job if it failed).")
            if not (has_orders and has_inv) and creates:
                try:
                    if not has_orders:
                        cur.execute(DDL_APP_ORDERS)
                        created.append("app_orders")
                    if not has_inv:
                        cur.execute(DDL_INVENTORY)
                        created.append("inventory")
                except psycopg.errors.InsufficientPrivilege as exc:
                    status["error"] = (f"Role {role} cannot create the app tables ({exc.diag.message_primary}). "
                                       f"Run as the database owner: GRANT CREATE ON SCHEMA public TO \"{role}\";")
            status["created"] = created
            cur.execute(
                "SELECT to_regclass('app_orders') IS NOT NULL AND to_regclass('inventory') IS NOT NULL")
            ready = bool(cur.fetchone()[0])
            status["ops_ready"] = ready
            if ready:
                cur.execute(
                    "SELECT has_schema_privilege('public','USAGE'), "
                    "has_table_privilege('app_orders','INSERT') AND has_table_privilege('app_orders','SELECT'), "
                    "has_table_privilege('inventory','UPDATE') AND has_table_privilege('inventory','SELECT')")
                usage, w_orders, w_inv = cur.fetchone()
                status["can_write_orders"] = bool(usage and w_orders)
                status["can_write_inventory"] = bool(usage and w_inv)
                if not (usage and w_orders and w_inv) and not status.get("error"):
                    status["error"] = (
                        f"Role {role} lacks privileges on the app tables. Run as the owner: "
                        f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE app_orders, inventory TO \"{role}\";")
            status["bootstrapped"] = True
            if created:
                log.info("created %s as %s", created, role)
    except Exception as exc:
        log.warning("Lakebase bootstrap failed: %s", exc)
        status["error"] = str(exc)[:400]
    status["checked_at"] = time.time()
    return status


def bootstrap_async() -> None:
    threading.Thread(target=bootstrap, name="lakebase-bootstrap", daemon=True).start()


def fetch(query: str | pgsql.Composable, params: tuple | dict | None = None) -> list[dict]:
    with connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query, params)
        return list(cur.fetchall()) if cur.description else []
