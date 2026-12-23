"""Runtime configuration shared by every Quickstart component (see docs/CONTRACTS.md §3-4, §7)."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from . import naming

# Job-level parameter names every bundle job declares (CONTRACTS §4).
JOB_PARAMETERS = (
    "catalog",
    "schema",
    "demo_id",
    "files_root",
    "sql_warehouse_id",
    "rt_warehouse_id",
    "pipeline_id",
    "lakebase_project",
    "app_name",
    "budget_usd",
    "notification_email",
    "data_mode",
    "history_days",
    "scale",
    "chat_model",
    "fast_model",
)

_IDENT = re.compile(r"^[A-Za-z0-9_\-]+$")


def _clean(v: Any) -> Any:
    if isinstance(v, str):
        v = v.strip()
        return v or None
    return v


@dataclass
class LaunchpadConfig:
    catalog: str
    schema: str = naming.DEFAULT_SCHEMA
    demo_id: str = naming.DEFAULT_DEMO_ID
    files_root: str | None = None
    sql_warehouse_id: str | None = None
    rt_warehouse_id: str | None = None
    pipeline_id: str | None = None
    lakebase_project: str = naming.DEFAULT_LAKEBASE_PROJECT
    lakebase_branch: str = naming.LAKEBASE_BRANCH
    lakebase_endpoint: str = naming.LAKEBASE_ENDPOINT
    lakebase_database: str = naming.LAKEBASE_DATABASE
    app_name: str = naming.DEFAULT_APP_NAME
    budget_usd: float = 1000.0
    notification_email: str | None = None
    data_mode: str = "synthetic"
    history_days: int = 90
    scale: float = 1.0
    chat_model: str = "databricks-claude-sonnet-5-5"
    fast_model: str = "databricks-claude-haiku-5-5"
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.catalog:
            raise ValueError("catalog is required")
        for name in ("catalog", "schema", "demo_id"):
            value = getattr(self, name)
            if not _IDENT.match(value):
                raise ValueError(f"{name}={value!r} must match [A-Za-z0-9_-]+")
        if self.data_mode not in ("synthetic", "byod"):
            raise ValueError("data_mode must be 'synthetic' or 'byod'")
        self.budget_usd = float(self.budget_usd)
        self.history_days = int(self.history_days)
        self.scale = float(self.scale)

    # ---- naming helpers -------------------------------------------------
    @property
    def schema_fqn(self) -> str:
        return f"`{self.catalog}`.`{self.schema}`"

    def table(self, name: str) -> str:
        """Fully-qualified, quoted table name inside the demo schema."""
        return f"`{self.catalog}`.`{self.schema}`.`{name}`"

    def table_plain(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    def volume_path(self, volume: str, *parts: str) -> str:
        base = f"/Volumes/{self.catalog}/{self.schema}/{volume}"
        return "/".join([base, *[p.strip("/") for p in parts if p]])

    @property
    def landing_path(self) -> str:
        return self.volume_path(naming.VOLUME_LANDING)

    @property
    def reports_path(self) -> str:
        return self.volume_path(naming.VOLUME_REPORTS)

    @property
    def state_dir(self) -> str:
        return self.volume_path(naming.VOLUME_STATE)

    @property
    def lakebase_endpoint_name(self) -> str:
        return (
            f"projects/{self.lakebase_project}/branches/{self.lakebase_branch}"
            f"/endpoints/{self.lakebase_endpoint}"
        )

    def tags(self, module: str) -> dict:
        if module not in naming.MODULES:
            raise ValueError(f"unknown module {module!r}; expected one of {naming.MODULES}")
        return {naming.TAG_KEY: self.demo_id, naming.TAG_MODULE_KEY: module}

    def custom_tags_list(self, module: str) -> list[dict]:
        return [{"key": k, "value": v} for k, v in self.tags(module).items()]

    def to_dict(self) -> dict:
        return asdict(self)

    # ---- constructors ---------------------------------------------------
    @classmethod
    def from_params(cls, params: dict) -> LaunchpadConfig:
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in params.items():
            v = _clean(v)
            if v is None:
                continue
            if k in known and k != "extra":
                kwargs[k] = v
            else:
                extra[k] = v
        kwargs["extra"] = extra
        return cls(**kwargs)

    @classmethod
    def from_widgets(cls, dbutils, names: tuple[str, ...] = JOB_PARAMETERS, defaults: dict | None = None) -> LaunchpadConfig:
        """Read job parameters / notebook widgets. Creates text widgets with defaults if missing."""
        defaults = defaults or {}
        params: dict[str, Any] = {}
        for name in names:
            try:
                params[name] = dbutils.widgets.get(name)
            except Exception:  # widget not defined (interactive run) -> create it
                default = str(defaults.get(name, ""))
                try:
                    dbutils.widgets.text(name, default)
                    params[name] = dbutils.widgets.get(name)
                except Exception:
                    params[name] = default
        for k, v in defaults.items():
            if not _clean(params.get(k)):
                params[k] = v
        return cls.from_params(params)

    @classmethod
    def from_env(cls, env: dict | None = None) -> LaunchpadConfig:
        """For the Databricks App: LP_* environment variables (CONTRACTS §7)."""
        env = dict(os.environ if env is None else env)
        mapping = {
            "catalog": "LP_CATALOG",
            "schema": "LP_SCHEMA",
            "demo_id": "LP_DEMO_ID",
            "sql_warehouse_id": "LP_SQL_WAREHOUSE_ID",
            "rt_warehouse_id": "LP_RT_WAREHOUSE_ID",
            "pipeline_id": "LP_PIPELINE_ID",
            "lakebase_project": "LP_LAKEBASE_PROJECT",
            "lakebase_database": "LP_LAKEBASE_DATABASE",
            "app_name": "DATABRICKS_APP_NAME",
            "budget_usd": "LP_BUDGET_USD",
            "chat_model": "LP_CHAT_MODEL",
            "fast_model": "LP_FAST_MODEL",
        }
        params = {k: env.get(v) for k, v in mapping.items()}
        return cls.from_params(params)
