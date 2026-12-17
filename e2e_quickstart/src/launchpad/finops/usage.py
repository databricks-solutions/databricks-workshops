"""SQL builders for demo-attributed and workspace-wide usage (system.billing.usage x list prices).

Attribution rule (per usage row, first match wins):
  1. `custom_tags['launchpad'] = demo_id` (tag propagated to the usage record), module from `launchpad_module` tag
  2. `usage_metadata` id that the state file says belongs to this demo:
       warehouse_id (SQL / Lakehouse//RT), job_id / genie.job_id (jobs, Genie Code job task),
       dlt_pipeline_id (pipeline + AI Functions run in it), app_name (Apps), project_id (Lakebase),
       endpoint_name (serving / vector search / gateway endpoints created by or configured for the demo).
Rows matching none of these are not demo spend; they only appear in the workspace-wide view.

`system.billing.usage` is account-wide in shared accounts, so every query filters `workspace_id` first.
Unit prices come from prices.price_cte_sql() (exact sku_name join, product fallback).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..naming import DEFAULT_DEMO_ID, TAG_KEY, TAG_MODULE_KEY
from . import prices

# state.resources.jobs key -> module label (CONTRACTS §2 modules)
JOB_MODULES = {
    "setup": "jobs",      # deploy-time setup run (resources/setup.yml)
    "launch": "jobs",
    "daily": "jobs",
    "warehouse_fit": "fit",
    "evening_guard": "finops",
    "pulse": "jobs",       # steady pace (src/launchpad/pace.py)
}
ATTRIBUTION_ORDER = ("tag", "warehouse_id", "job_id", "pipeline_id", "app", "lakebase_project", "endpoint")


def sql_str(value: str) -> str:
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _in(expr: str, values: list[str]) -> str:
    vals = [str(v) for v in values if v not in (None, "")]
    if not vals:
        return "FALSE"
    return f"{expr} IN ({', '.join(sql_str(v) for v in vals)})"


@dataclass
class Scope:
    """Everything that identifies this demo's billable resources (ids are strings, as in usage_metadata)."""

    workspace_id: str
    demo_id: str
    sql_warehouse_ids: list[str] = field(default_factory=list)
    rt_warehouse_ids: list[str] = field(default_factory=list)
    job_modules: dict[str, str] = field(default_factory=dict)  # job id -> module
    pipeline_ids: list[str] = field(default_factory=list)
    app_names: list[str] = field(default_factory=list)
    lakebase_projects: list[str] = field(default_factory=list)
    endpoint_modules: dict[str, str] = field(default_factory=dict)  # endpoint name -> module (dedicated endpoints)
    # Shared pay-per-token endpoints (chat/fast models) are used by other workloads too: only usage whose
    # identity_metadata.run_as is one of `principals` (the app's service principal, the demo owner) is demo spend.
    shared_endpoints: list[str] = field(default_factory=list)
    principals: list[str] = field(default_factory=list)
    start_date: str | None = None  # ISO date; usage before the demo launched is never demo spend

    @property
    def job_ids(self) -> list[str]:
        return list(self.job_modules)

    @property
    def endpoint_names(self) -> list[str]:
        return list(self.endpoint_modules)


def scope_from_state(state: dict, workspace_id: str | None = None, lakebase_uid: str | None = None) -> Scope:
    """Build the attribution scope from a state dict (CONTRACTS §5). Missing ids are simply omitted.

    usage_metadata.project_id holds the Lakebase project *uid*, not its name, so pass `lakebase_uid` (resolved
    from GET /api/2.0/postgres/projects/<name>) to attribute Lakebase compute and storage.
    """
    res = state.get("resources", {}) or {}
    cfg = state.get("config", {}) or {}
    ws = str(workspace_id or state.get("workspace_id") or "")
    if not ws:
        raise ValueError("workspace_id is required to scope billing usage")
    job_modules: dict[str, str] = {}
    for key, jid in (res.get("jobs") or {}).items():
        if jid and str(jid) != "0":
            job_modules[str(jid)] = JOB_MODULES.get(key, "jobs")
    endpoint_modules: dict[str, str] = {}
    for e in state.get("registry", []) or []:
        rtype = str(e.get("type", ""))
        name = e.get("name")
        if not name:
            continue
        if "serving" in rtype or "vector" in rtype or "endpoint" in rtype:
            endpoint_modules[str(name)] = "optional" if _is_optional(e) else "ai"
    shared = [str(cfg[k]) for k in ("chat_model", "fast_model") if cfg.get(k)]
    app = res.get("app") or {}
    principals = [str(x) for x in (app.get("sp_client_id"), state.get("owner")) if x]
    app_names = [app["name"]] if app.get("name") else []
    lb = (res.get("lakebase") or {}).get("project")
    lb_ids = [str(x) for x in [lb, lakebase_uid] if x]
    pipeline = res.get("pipeline_id")
    sync_pipelines = [str((e.get("pipeline_id") or (e.get("extra") or {}).get("pipeline_id")))
                      for e in state.get("registry", []) or []
                      if e.get("type") == "synced_table" and (e.get("pipeline_id") or (e.get("extra") or {}).get("pipeline_id"))]
    return Scope(
        workspace_id=ws,
        demo_id=str(state.get("demo_id") or DEFAULT_DEMO_ID),
        sql_warehouse_ids=[str(x) for x in [res.get("sql_warehouse_id")] if x],
        rt_warehouse_ids=[str(x) for x in [res.get("rt_warehouse_id")] if x],
        job_modules=job_modules,
        pipeline_ids=([str(pipeline)] if pipeline else []) + [p for p in sync_pipelines if p != str(pipeline)],
        app_names=app_names,
        lakebase_projects=list(dict.fromkeys(lb_ids)),
        endpoint_modules=endpoint_modules,
        shared_endpoints=[e for e in dict.fromkeys(shared) if e not in endpoint_modules],
        principals=principals,
        start_date=(str(state["created_at"])[:10] if state.get("created_at") else None),
    )


def _is_optional(entry: dict) -> bool:
    return bool(entry.get("optional") is True or (entry.get("extra") or {}).get("optional") is True)


def _tag(key: str) -> str:
    return f"try_element_at(u.custom_tags, {sql_str(key)})"


def attribution_predicate(scope: Scope) -> str:
    """WHERE-clause fragment: workspace filter AND (any attribution rule). Use with alias `u`."""
    um = "u.usage_metadata"
    rules = [
        f"{_tag(TAG_KEY)} = {sql_str(scope.demo_id)}",
        _in(f"{um}.warehouse_id", scope.sql_warehouse_ids + scope.rt_warehouse_ids),
        _in(f"{um}.job_id", scope.job_ids),
        _in(f"{um}.genie.job_id", scope.job_ids),
        _in(f"{um}.dlt_pipeline_id", scope.pipeline_ids),
        _in(f"{um}.app_name", scope.app_names),
        _in(f"{um}.project_id", scope.lakebase_projects),
        _in(f"{um}.endpoint_name", scope.endpoint_names),
        _shared_endpoint_rule(scope),
    ]
    start = f"\n  AND u.usage_date >= DATE {sql_str(scope.start_date)}" if scope.start_date else ""
    return (
        f"u.workspace_id = {sql_str(scope.workspace_id)}\n  AND (\n    "
        + "\n    OR ".join(rules)
        + "\n  )" + start
    )


def _shared_endpoint_rule(scope: Scope) -> str:
    """Shared FMAPI endpoints count only when called by a demo principal."""
    if not scope.shared_endpoints or not scope.principals:
        return "FALSE"
    return (f"({_in('u.usage_metadata.endpoint_name', scope.shared_endpoints)} "
            f"AND {_in('u.identity_metadata.run_as', scope.principals)})")


def _before_start(scope: Scope, label: str) -> list[str]:
    if not scope.start_date:
        return []
    return [f"WHEN u.usage_date < DATE {sql_str(scope.start_date)} THEN {sql_str(label)}"]


def module_sql(scope: Scope) -> str:
    """CASE expression -> module label for an attributed usage row (alias `u`)."""
    um = "u.usage_metadata"
    whens = _before_start(scope, "unattributed") + [f"WHEN {_tag(TAG_KEY)} = {sql_str(scope.demo_id)} AND {_tag(TAG_MODULE_KEY)} IS NOT NULL "
             f"THEN {_tag(TAG_MODULE_KEY)}"]
    if scope.sql_warehouse_ids:
        whens.append(f"WHEN {_in(um + '.warehouse_id', scope.sql_warehouse_ids)} THEN 'warehousing'")
    if scope.rt_warehouse_ids:
        whens.append(f"WHEN {_in(um + '.warehouse_id', scope.rt_warehouse_ids)} THEN 'realtime'")
    for jid, module in scope.job_modules.items():
        whens.append(f"WHEN {um}.job_id = {sql_str(jid)} OR {um}.genie.job_id = {sql_str(jid)} THEN '{module}'")
    if scope.pipeline_ids:
        whens.append(f"WHEN {_in(um + '.dlt_pipeline_id', scope.pipeline_ids)} THEN 'pipeline'")
    if scope.app_names:
        whens.append(f"WHEN {_in(um + '.app_name', scope.app_names)} THEN 'app'")
    if scope.lakebase_projects:
        whens.append(f"WHEN {_in(um + '.project_id', scope.lakebase_projects)} THEN 'lakebase'")
    for name, module in scope.endpoint_modules.items():
        whens.append(f"WHEN {um}.endpoint_name = {sql_str(name)} THEN '{module}'")
    if scope.shared_endpoints and scope.principals:
        whens.append(f"WHEN {_shared_endpoint_rule(scope)} THEN 'ai'")
    return "CASE " + " ".join(whens) + " ELSE 'unattributed' END"


def attributed_by_sql(scope: Scope) -> str:
    um = "u.usage_metadata"
    whens = _before_start(scope, "none") + [f"WHEN {_tag(TAG_KEY)} = {sql_str(scope.demo_id)} THEN 'tag'"]
    if scope.sql_warehouse_ids or scope.rt_warehouse_ids:
        whens.append(f"WHEN {_in(um + '.warehouse_id', scope.sql_warehouse_ids + scope.rt_warehouse_ids)} "
                     "THEN 'warehouse_id'")
    if scope.job_ids:
        whens.append(f"WHEN {_in(um + '.job_id', scope.job_ids)} OR {_in(um + '.genie.job_id', scope.job_ids)} "
                     "THEN 'job_id'")
    if scope.pipeline_ids:
        whens.append(f"WHEN {_in(um + '.dlt_pipeline_id', scope.pipeline_ids)} THEN 'pipeline_id'")
    if scope.app_names:
        whens.append(f"WHEN {_in(um + '.app_name', scope.app_names)} THEN 'app'")
    if scope.lakebase_projects:
        whens.append(f"WHEN {_in(um + '.project_id', scope.lakebase_projects)} THEN 'lakebase_project'")
    if scope.endpoint_names:
        whens.append(f"WHEN {_in(um + '.endpoint_name', scope.endpoint_names)} THEN 'endpoint'")
    if scope.shared_endpoints and scope.principals:
        whens.append(f"WHEN {_shared_endpoint_rule(scope)} THEN 'endpoint_principal'")
    return "CASE " + " ".join(whens) + " ELSE 'none' END"


def daily_usage_select(scope: Scope, days: int = 35) -> str:
    """SELECT producing fin_usage_daily rows for the last `days` days.

    Covers ALL usage in the workspace: demo-attributed rows carry module + attributed_by (tag, warehouse_id, ...);
    everything else is module 'unattributed' with attributed_by 'none' so the platform view can use the same table.
    Demo spend is `attributed_by <> 'none'`.
    """
    return (
        "WITH " + prices.price_cte_sql(sql_str(scope.workspace_id)) + "\n"
        "SELECT\n"
        "  u.usage_date AS usage_date,\n"
        f"  {module_sql(scope)} AS module,\n"
        "  u.billing_origin_product AS billing_origin_product,\n"
        "  u.sku_name AS sku_name,\n"
        "  CAST(sum(u.usage_quantity) AS DOUBLE) AS dbus,\n"
        f"  CAST(sum(u.usage_quantity * {prices.unit_price_sql('p')}) AS DOUBLE) AS usd,\n"
        f"  {attributed_by_sql(scope)} AS attributed_by\n"
        "FROM system.billing.usage u\n"
        "LEFT JOIN prices p ON u.sku_name = p.sku_name\n"
        f"WHERE u.workspace_id = {sql_str(scope.workspace_id)}\n"
        f"  AND u.usage_date >= date_sub(current_date(), {int(days)})\n"
        "GROUP BY ALL"
    )


def unpriced_sql(workspace_id: str, days: int = 35) -> str:
    """Rows whose SKU had no list price (fallback used). Shown on the dashboard so fallbacks are visible."""
    ws = sql_str(workspace_id)
    return (
        "SELECT u.billing_origin_product, u.sku_name, CAST(sum(u.usage_quantity) AS DOUBLE) AS quantity\n"
        "FROM system.billing.usage u\n"
        "WHERE u.workspace_id = " + ws + "\n"
        f"  AND u.usage_date >= date_sub(current_date(), {int(days)})\n"
        "  AND u.sku_name NOT IN (\n"
        "    SELECT sku_name FROM system.billing.list_prices\n"
        "    WHERE price_end_time IS NULL AND currency_code = 'USD')\n"
        "GROUP BY 1, 2"
    )
