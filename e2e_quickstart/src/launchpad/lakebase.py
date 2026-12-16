"""Lakebase (Autoscaling) helpers: endpoint resolution, OAuth connections, idempotent DDL, synced tables.

Works from notebooks/jobs (job identity via WorkspaceClient()) and locally (CLI profile). The psycopg import is
lazy so this module (and its pure helpers) import without the driver installed.

Resource paths (CONTRACTS 1, 6.3):
  project  <p>, branch `production`, endpoint `primary`, database `databricks_postgres` (built-in default DB,
  resource id `databricks-postgres`).
"""

from __future__ import annotations

import hashlib
from typing import Iterable

from . import naming

# The app's OLTP tables live in Postgres's default schema (public): the workshop creates no Postgres schema of its
# own and never writes outside its Lakebase project.
APP_SCHEMA = "public"
APP_TABLES = ("app_orders", "inventory")

APP_ORDERS_DDL = """
CREATE TABLE IF NOT EXISTS app_orders (
  order_id    UUID PRIMARY KEY,
  customer_id TEXT,
  product_id  TEXT,
  store_id    TEXT,
  quantity    INT,
  amount      NUMERIC(12, 2),
  status      TEXT,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

INVENTORY_DDL = """
CREATE TABLE IF NOT EXISTS inventory (
  store_id   TEXT NOT NULL,
  product_id TEXT NOT NULL,
  on_hand    INT NOT NULL,
  reserved   INT NOT NULL DEFAULT 0,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (store_id, product_id)
)
"""


def ddl_statements() -> list[str]:
    return [APP_ORDERS_DDL.strip(), INVENTORY_DDL.strip()]


# ---------------------------------------------------------------------------------------------
# resource names (pure)
# ---------------------------------------------------------------------------------------------
def branch_name(project: str, branch: str = naming.LAKEBASE_BRANCH) -> str:
    return f"projects/{project}/branches/{branch}"


def endpoint_name(project: str, branch: str = naming.LAKEBASE_BRANCH,
                  endpoint: str = naming.LAKEBASE_ENDPOINT) -> str:
    return f"{branch_name(project, branch)}/endpoints/{endpoint}"


def database_resource(project: str, database: str = naming.LAKEBASE_DATABASE,
                      branch: str = naming.LAKEBASE_BRANCH) -> str:
    """Resource path of a Postgres database. The resource id is the name with '_' -> '-' (databricks_postgres ->
    databricks-postgres)."""
    return f"{branch_name(project, branch)}/databases/{database.replace('_', '-')}"


def synced_table_resource(table_id: str) -> str:
    """Synced tables are top-level resources: synced_tables/{catalog}.{schema}.{table}. The project/branch is set in
    spec.branch."""
    return f"synced_tables/{table_id}"


def pg_table_name(schema: str, table: str) -> str:
    return f"{schema}.{table}"


# ---------------------------------------------------------------------------------------------
# connections
# ---------------------------------------------------------------------------------------------
def resolve_host(w, project: str, branch: str = naming.LAKEBASE_BRANCH,
                 endpoint: str = naming.LAKEBASE_ENDPOINT) -> str:
    ep = w.postgres.get_endpoint(name=endpoint_name(project, branch, endpoint))
    host = ep.status.hosts.host if ep.status and ep.status.hosts else None
    if not host:
        raise RuntimeError(f"Lakebase endpoint {endpoint_name(project, branch, endpoint)} has no host yet")
    return host


def login_user(w) -> str:
    return w.current_user.me().user_name


def connect(w, project: str, database: str = naming.LAKEBASE_DATABASE, branch: str = naming.LAKEBASE_BRANCH,
            endpoint: str = naming.LAKEBASE_ENDPOINT, user: str | None = None, autocommit: bool = True):
    """Open a psycopg connection with a fresh OAuth token (valid ~1h; open a new connection per task)."""
    import psycopg

    ename = endpoint_name(project, branch, endpoint)
    cred = w.postgres.generate_database_credential(endpoint=ename)
    host = resolve_host(w, project, branch, endpoint)
    return psycopg.connect(
        host=host, port=5432, dbname=database, user=user or login_user(w), password=cred.token,
        sslmode="require", autocommit=autocommit, connect_timeout=15,
    )


def run_ddl(conn, statements: Iterable[str]) -> None:
    with conn.cursor() as cur:
        for stmt in statements:
            cur.execute(stmt)


def ensure_app_tables(conn) -> None:
    """Idempotent: create the app tables in the public schema (CONTRACTS 6.3)."""
    run_ddl(conn, ddl_statements())


# ---------------------------------------------------------------------------------------------
# inventory seed (pure: deterministic on_hand 0..200 per (store, product))
# ---------------------------------------------------------------------------------------------
def inventory_on_hand(store_id: str, product_id: str, seed: str = "launchpad-inventory") -> int:
    digest = hashlib.sha256(f"{seed}|{store_id}|{product_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 201


def inventory_rows(store_ids: list[str], product_ids: list[str], seed: str = "launchpad-inventory") -> list[tuple]:
    return [(s, p, inventory_on_hand(s, p, seed), 0) for s in store_ids for p in product_ids]


def seed_inventory(conn, store_ids: list[str], product_ids: list[str], seed: str = "launchpad-inventory") -> int:
    rows = inventory_rows(store_ids, product_ids, seed)
    sql = ("INSERT INTO inventory (store_id, product_id, on_hand, reserved) VALUES (%s, %s, %s, %s) "
           "ON CONFLICT (store_id, product_id) DO NOTHING")
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    return len(rows)


# ---------------------------------------------------------------------------------------------
# synced tables (Lakebase Autoscaling, SNAPSHOT policy; refreshed by the daily job)
# ---------------------------------------------------------------------------------------------
def synced_table_spec(source_full_name: str, primary_keys: list[str], project: str, database: str,
                      branch: str = naming.LAKEBASE_BRANCH, policy: str = "SNAPSHOT") -> dict:
    return {
        "branch": branch_name(project, branch),
        "postgres_database": database,
        "source_table_full_name": source_full_name,
        "primary_key_columns": primary_keys,
        "scheduling_policy": policy,
        "create_database_objects_if_missing": True,
    }


def create_synced_table(w, source_full_name: str, table_id: str, primary_keys: list[str], project: str,
                        database: str = naming.LAKEBASE_DATABASE, branch: str = naming.LAKEBASE_BRANCH,
                        policy: str = "SNAPSHOT", wait: bool = True):
    """Create a synced table (UC -> Lakebase). Returns the SDK SyncedTable (or the operation when wait=False)."""
    from databricks.sdk.service import postgres as pg

    spec = pg.SyncedTableSyncedTableSpec(
        branch=branch_name(project, branch),
        postgres_database=database,
        source_table_full_name=source_full_name,
        primary_key_columns=primary_keys,
        scheduling_policy=pg.SyncedTableSyncedTableSpecSyncedTableSchedulingPolicy(policy),
        create_database_objects_if_missing=True,
    )
    table = pg.SyncedTable(name=synced_table_resource(table_id), spec=spec)
    op = w.postgres.create_synced_table(synced_table=table, synced_table_id=table_id)
    return op.wait() if wait else op


def get_synced_table(w, table_id: str):
    return w.postgres.get_synced_table(name=synced_table_resource(table_id))


def delete_synced_table(w, table_id: str) -> None:
    w.postgres.delete_synced_table(name=synced_table_resource(table_id)).wait()


def synced_table_state(table) -> str:
    st = getattr(table, "status", None)
    detailed = getattr(st, "detailed_state", None) if st else None
    return str(detailed.value if hasattr(detailed, "value") else detailed or "UNKNOWN")


def wait_synced_table_online(w, table_id: str, timeout_s: float = 1800, poll_s: float = 15.0) -> str:
    import time

    deadline = time.time() + timeout_s
    state = "UNKNOWN"
    while time.time() < deadline:
        state = synced_table_state(get_synced_table(w, table_id))
        if state.endswith("ONLINE") or "ONLINE_NO_PENDING" in state:
            return state
        if "FAILED" in state:
            raise RuntimeError(f"synced table {table_id} failed: {state}")
        time.sleep(poll_s)
    raise TimeoutError(f"synced table {table_id} not online after {timeout_s}s (last state {state})")


# ---------------------------------------------------------------------------------------------
# refresh in place + app access (coordinator additions)
# ---------------------------------------------------------------------------------------------
def refresh_synced_table(w, table_id: str, timeout_s: float = 1800, poll_s: float = 10.0) -> str:
    """Re-sync a SNAPSHOT synced table in place by starting an update of its managed pipeline (no downtime, grants
    survive). Returns the pipeline update state. Raises if the table or its pipeline is missing."""
    import time

    from . import api

    table = get_synced_table(w, table_id)
    pid = getattr(getattr(table, "status", None), "pipeline_id", None)
    if not pid:
        raise RuntimeError(f"synced table {table_id} has no managed pipeline id")
    upd = api.call(w, "POST", f"/api/2.0/pipelines/{pid}/updates", body={})
    deadline = time.time() + timeout_s
    while True:
        u = api.call(w, "GET", f"/api/2.0/pipelines/{pid}/updates/{upd['update_id']}")["update"]
        if u["state"] in ("COMPLETED", "FAILED", "CANCELED"):
            return u["state"]
        if time.time() > deadline:
            raise TimeoutError(f"synced table refresh {upd['update_id']} still {u['state']}")
        time.sleep(poll_s)


def app_grant_statements(app_role: str, synced_schema: str) -> list[str]:
    """Postgres privileges the app's service principal role needs: DML on its two OLTP tables (in public, which every
    role can already use) and read access to the synced serving table's schema."""
    r = '"' + app_role.replace('"', '') + '"'
    sch = '"' + synced_schema.replace('"', '') + '"'
    return [
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {', '.join(APP_TABLES)} TO {r}",
        f"GRANT USAGE ON SCHEMA {sch} TO {r}",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA {sch} TO {r}",
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA {sch} GRANT SELECT ON TABLES TO {r}",
    ]


def role_exists(conn, role: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        return cur.fetchone() is not None
