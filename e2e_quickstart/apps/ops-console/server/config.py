"""App settings from environment variables (docs/CONTRACTS.md §7).

Everything is optional except LP_CATALOG (outside mock mode): every feature degrades gracefully when its piece is
missing. Runtime-only values (Genie Agent id, synced table name, dashboard ids as a fallback) come from the state file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

_IDENT = re.compile(r"^[A-Za-z0-9_\-]+$")


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip()
    return v or default


def _bool(name: str, default: bool) -> bool:
    v = _env(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default)) or default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)) or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    catalog: str | None
    schema: str
    demo_id: str
    sql_warehouse_id: str | None
    rt_warehouse_id: str | None
    exec_dashboard_id: str | None
    finops_dashboard_id: str | None
    fit_dashboard_id: str | None
    fit_job_id: str | None
    daily_job_id: str | None
    pipeline_id: str | None
    lakebase_project: str
    lakebase_database: str
    chat_model: str
    fast_model: str
    budget_usd: float
    idle_stop_minutes: int
    state_path: str | None
    synced_table: str | None
    genie_space_id: str | None
    app_name: str
    in_app: bool
    mock: bool
    # Lakebase (injected by the `postgres` app resource; derived from the project when running locally)
    pg_host: str | None
    pg_port: int
    pg_database: str
    pg_user: str | None
    pg_sslmode: str
    endpoint_name: str
    # Optional integrations
    zerobus_mode: str  # auto | off
    zerobus_endpoint: str | None
    zerobus_table: str
    llm_route: str  # auto | gateway | serving
    self_stop: bool
    heartbeat: bool
    spend_cache_s: int
    fit_cache_s: int
    profile: str | None

    # ---- helpers ---------------------------------------------------------------------------------
    @property
    def has_schema(self) -> bool:
        return bool(self.catalog and self.schema)

    def fq(self, table: str) -> str:
        """Back-quoted, fully-qualified table name inside the demo schema."""
        return f"`{self.catalog}`.`{self.schema}`.`{table}`"

    def plain(self, table: str) -> str:
        return f"{self.catalog}.{self.schema}.{table}"

    @property
    def state_dir(self) -> str | None:
        if self.state_path:
            return self.state_path.rsplit("/", 1)[0]
        return None

    @property
    def heartbeat_path(self) -> str | None:
        d = self.state_dir
        return f"{d}/app_heartbeat.json" if d else None


@lru_cache(maxsize=1)
def settings() -> Settings:
    catalog = _env("LP_CATALOG")
    schema = _env("LP_SCHEMA", "e2e_quickstart_launchpad") or "e2e_quickstart_launchpad"
    for name, value in (("LP_CATALOG", catalog), ("LP_SCHEMA", schema)):
        if value and not _IDENT.match(value):
            raise ValueError(f"{name}={value!r} must match [A-Za-z0-9_-]+")
    state_path = _env("LP_STATE_PATH")
    if not state_path and catalog:
        state_path = f"/Volumes/{catalog}/{schema}/state/launchpad_state.json"
    in_app = bool(_env("DATABRICKS_APP_NAME")) and bool(_env("DATABRICKS_CLIENT_ID"))
    project = _env("LP_LAKEBASE_PROJECT", "e2e-quickstart-db") or "e2e-quickstart-db"
    database = _env("LP_LAKEBASE_DATABASE", "databricks_postgres") or "databricks_postgres"
    return Settings(
        catalog=catalog,
        schema=schema,
        demo_id=_env("LP_DEMO_ID", "e2e_quickstart") or "e2e_quickstart",
        sql_warehouse_id=_env("LP_SQL_WAREHOUSE_ID"),
        rt_warehouse_id=_env("LP_RT_WAREHOUSE_ID"),
        exec_dashboard_id=_env("LP_EXEC_DASHBOARD_ID"),
        finops_dashboard_id=_env("LP_FINOPS_DASHBOARD_ID"),
        fit_dashboard_id=_env("LP_FIT_DASHBOARD_ID"),
        fit_job_id=_env("LP_FIT_JOB_ID"),
        daily_job_id=_env("LP_DAILY_JOB_ID"),
        pipeline_id=_env("LP_PIPELINE_ID"),
        lakebase_project=project,
        lakebase_database=database,
        chat_model=_env("LP_CHAT_MODEL", "databricks-claude-sonnet-5-5") or "databricks-claude-sonnet-5-5",
        fast_model=_env("LP_FAST_MODEL", "databricks-claude-haiku-5-5") or "databricks-claude-haiku-5-5",
        budget_usd=_float("LP_BUDGET_USD", 1000.0),
        idle_stop_minutes=max(1, _int("LP_IDLE_STOP_MINUTES", 30)),
        state_path=state_path,
        synced_table=_env("LP_SYNCED_TABLE"),
        genie_space_id=_env("LP_GENIE_SPACE_ID"),
        app_name=_env("DATABRICKS_APP_NAME") or _env("LP_APP_NAME", "e2e-quickstart-ops") or "e2e-quickstart-ops",
        in_app=in_app,
        mock=_bool("LP_MOCK", False),
        pg_host=_env("PGHOST"),
        pg_port=_int("PGPORT", 5432),
        pg_database=_env("PGDATABASE") or database,
        pg_user=_env("PGUSER"),
        pg_sslmode=_env("PGSSLMODE", "require") or "require",
        endpoint_name=_env("ENDPOINT_NAME") or f"projects/{project}/branches/production/endpoints/primary",
        zerobus_mode=(_env("LP_ZEROBUS", "auto") or "auto").lower(),
        zerobus_endpoint=_env("LP_ZEROBUS_ENDPOINT"),
        zerobus_table=_env("LP_ZEROBUS_TABLE", "bronze_app_events") or "bronze_app_events",
        llm_route=(_env("LP_LLM_ROUTE", "auto") or "auto").lower(),
        self_stop=_bool("LP_SELF_STOP", in_app),
        heartbeat=_bool("LP_HEARTBEAT", in_app),
        spend_cache_s=max(600, _int("LP_SPEND_CACHE_SECONDS", 1800)),
        fit_cache_s=max(600, _int("LP_FIT_CACHE_SECONDS", 600)),
        profile=_env("DATABRICKS_CONFIG_PROFILE") or _env("DATABRICKS_PROFILE"),
    )
