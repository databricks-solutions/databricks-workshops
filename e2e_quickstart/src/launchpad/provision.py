"""Launch-time provisioning helpers: resource discovery, app access, the Genie Agent's id, state population.

Everything here is idempotent: safe to re-run the launch job or `provision` notebook at any time.
"""

from __future__ import annotations

import json
import os
from typing import Any

from . import api, genie, log, naming
from .config import LaunchpadConfig


# ---------------------------------------------------------------- discovery
def _int(v) -> int | None:
    try:
        return int(str(v).strip()) if v not in (None, "") and not str(v).startswith("{{") else None
    except ValueError:
        return None


def job_ids_by_name(w) -> dict[str, int]:
    """Map Launchpad job names → ids (only jobs that follow the naming convention)."""
    out: dict[str, int] = {}
    for name in naming.ALL_JOBS:  # exact-name filter: never scans the customer's whole job list
        for j in w.jobs.list(name=name, expand_tasks=False):
            if j.settings and j.settings.name == name:
                out[name] = j.job_id
                break
    return out


def jobs_section(w) -> dict:
    return {naming.JOB_KEYS[n]: i for n, i in job_ids_by_name(w).items()}


def dashboards_section(w, user: str) -> dict:
    """Find the bundle-deployed Launchpad dashboards by display name (and owner folder when possible)."""
    want = {naming.DASHBOARD_EXECUTIVE: "executive", naming.DASHBOARD_FINOPS: "finops",
            naming.DASHBOARD_WAREHOUSE_FIT: "warehouse_fit"}
    found: dict[str, str] = {}
    token = None
    while True:
        resp = api.call(w, "GET", "/api/2.0/lakeview/dashboards",
                        query={"page_size": 200, **({"page_token": token} if token else {})}) or {}
        for d in resp.get("dashboards", []) or []:
            key = want.get(d.get("display_name"))
            path = d.get("path") or ""
            if key and (f"/Users/{user}/" in path or not found.get(key)):
                found[key] = d["dashboard_id"]
        token = resp.get("next_page_token")
        if not token:
            break
    return found


def app_section(w, app_name: str) -> dict:
    app = api.get_or_none(w, f"/api/2.0/apps/{app_name}")
    if not app:
        return {"name": app_name}
    return {
        "name": app_name,
        "url": app.get("url"),
        "sp_client_id": app.get("service_principal_client_id"),
        "sp_id": app.get("service_principal_id"),
        "sp_name": app.get("service_principal_name"),
        "compute_state": (app.get("compute_status") or {}).get("state"),
    }


def lakebase_section(w, cfg: LaunchpadConfig) -> dict:
    out = {"project": cfg.lakebase_project, "branch": cfg.lakebase_branch, "endpoint": cfg.lakebase_endpoint,
           "database": cfg.lakebase_database}
    ep = api.get_or_none(w, f"/api/2.0/postgres/{cfg.lakebase_endpoint_name}")
    if ep:
        hosts = (ep.get("status") or {}).get("hosts") or {}
        out["host"] = hosts.get("host")
        out["endpoint_state"] = (ep.get("status") or {}).get("current_state")
    return out


def populate_state(w, cfg: LaunchpadConfig, s: dict) -> dict:
    """Fill state['resources'] and identity/config fields from the live workspace."""
    user = api.current_user(w)
    s["demo_id"] = cfg.demo_id
    s["catalog"], s["schema"] = cfg.catalog, cfg.schema
    s["workspace_host"] = w.config.host
    s["workspace_id"] = api.workspace_id(w)
    s["owner"] = s.get("owner") or user
    s["config"] = {
        "budget_usd": cfg.budget_usd, "notification_email": cfg.notification_email, "data_mode": cfg.data_mode,
        "history_days": cfg.history_days, "scale": cfg.scale, "chat_model": cfg.chat_model,
        "fast_model": cfg.fast_model, "files_root": cfg.files_root,
        "app_idle_stop_minutes": _int(cfg.extra.get("app_idle_stop_minutes")) or 30,
    }
    r = s.setdefault("resources", {})
    r["sql_warehouse_id"] = cfg.sql_warehouse_id or r.get("sql_warehouse_id")
    r["rt_warehouse_id"] = cfg.rt_warehouse_id or r.get("rt_warehouse_id")
    r["pipeline_id"] = cfg.pipeline_id or r.get("pipeline_id")
    # Exact ids passed by the jobs (bundle resource references) win over name lookups. The deploy-time setup job
    # can't pass the launch job's id or the Genie Agent's (both are created after it), so those are looked up or
    # filled in by the launch.
    explicit_jobs = {k: _int(cfg.extra.get(f"{k}_job_id")) for k in naming.JOB_KEYS.values()}
    explicit_dash = {k: cfg.extra.get(f"{k}_dashboard_id") for k in ("executive", "finops", "warehouse_fit")}
    explicit_jobs = {k: v for k, v in explicit_jobs.items() if v}
    explicit_dash = {k: v for k, v in explicit_dash.items() if v}
    r["jobs"] = {**r.get("jobs", {}), **(jobs_section(w) if len(explicit_jobs) < len(naming.JOB_KEYS) else {}),
                 **explicit_jobs}
    r["dashboards"] = {**r.get("dashboards", {}), **(dashboards_section(w, user) if len(explicit_dash) < 3 else {}),
                       **explicit_dash}
    space_id = str(cfg.extra.get("genie_space_id") or "").strip()
    if space_id and not space_id.startswith("${"):
        r["genie_space_id"] = space_id
    r["app"] = {**r.get("app", {}), **app_section(w, cfg.app_name)}
    r["lakebase"] = {**r.get("lakebase", {}), **lakebase_section(w, cfg)}
    return s


# ---------------------------------------------------------------- app access
def app_grant_statements(cfg: LaunchpadConfig, sp_client_id: str) -> list[str]:
    """UC grants the app's service principal needs (CONTRACTS §7; verified by the app build)."""
    p = f"`{sp_client_id}`"
    return [
        f"GRANT USE CATALOG ON CATALOG `{cfg.catalog}` TO {p}",
        f"GRANT USE SCHEMA, SELECT ON SCHEMA {cfg.schema_fqn} TO {p}",
        f"GRANT MODIFY ON TABLE {cfg.table('bronze_app_events')} TO {p}",
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {cfg.schema_fqn}.`{naming.VOLUME_STATE}` TO {p}",
        f"GRANT READ VOLUME ON VOLUME {cfg.schema_fqn}.`{naming.VOLUME_REPORTS}` TO {p}",
    ]


def grant_app_manage_self(w, app_name: str, sp_client_id: str) -> None:
    """Let the app stop itself when idle (CAN_MANAGE on its own app object)."""
    api.call(w, "PATCH", f"/api/2.0/permissions/apps/{app_name}", body={
        "access_control_list": [{"service_principal_name": sp_client_id, "permission_level": "CAN_MANAGE"}]
    })


def grant_genie_space(w, space_id: str, sp_client_id: str, level: str = "CAN_RUN") -> None:
    api.call(w, "PATCH", f"/api/2.0/permissions/genie/{space_id}", body={
        "access_control_list": [{"service_principal_name": sp_client_id, "permission_level": level}]
    })


# ---------------------------------------------------------------- genie
def load_definition(files_root: str, name: str = "lakeshore_analyst.json") -> dict:
    path = os.path.join(files_root, "src", "genie", name)
    with open(path) as fh:
        return json.load(fh)


def record_genie_space(w, cfg: LaunchpadConfig, s: dict) -> str:
    """Record the bundle's Genie Agent (resources/genie.yml) in the state and return its id. The deploy creates it
    after the setup job built its tables; the launch job passes its id (`genie_space_id`). Without that parameter
    (a notebook run by hand) it's found by its deployed title in the workshop's UI folder."""
    r = s.setdefault("resources", {})
    space_id = str(cfg.extra.get("genie_space_id") or "").strip()
    if not space_id or space_id.startswith("${"):
        user = api.current_user(w)
        found = genie.find_space_by_title(w, naming.GENIE_SPACE_TITLE,
                                          parent_path=f"/Workspace/Users/{user}/{naming.UI_FOLDER}")
        space_id = (found or {}).get("space_id") or r.get("genie_space_id") or ""
    if not space_id:
        raise RuntimeError(f"Genie Agent {naming.GENIE_SPACE_TITLE!r} not found: it's created by `bundle deploy` "
                           "(resources/genie.yml) — re-run the deploy (START_HERE step 4)")
    if not api.get_or_none(w, f"/api/2.0/genie/spaces/{space_id}"):
        raise RuntimeError(f"Genie Agent {space_id} doesn't exist — re-run the deploy (START_HERE step 4)")
    r["genie_space_id"] = space_id
    return space_id


def publish_dashboards(w, dashboard_ids: dict, warehouse_id: str) -> dict[str, Any]:
    """Make sure every dashboard is published with embedded credentials (needed for the app embed)."""
    out = {}
    for key, did in (dashboard_ids or {}).items():
        try:
            api.call(w, "POST", f"/api/2.0/lakeview/dashboards/{did}/published",
                     body={"embed_credentials": True, "warehouse_id": warehouse_id})
            out[key] = "published"
        except api.ApiError as e:
            log.warn(f"publish {key} ({did}) failed: {e}")
            out[key] = f"error: {e}"
    return out
