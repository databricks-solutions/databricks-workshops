"""Preflight: can this workspace run the Quickstart? PASS / WARN / FAIL with a fix hint per check.

`run_preflight(w, cfg, fix=False)` runs the checks in parallel (< 60 s), prints a table, records the result under
state `preflight`, and raises `PreflightFailed` when any check FAILs. With fix=True it enables the workspace
previews/settings it can change, recording each change in `settings_changes` so teardown restores it.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import html
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from . import api, log, naming
from . import state as state_mod

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"

# (name, severity when off)
PREVIEWS: tuple[tuple[str, str], ...] = (
    ("lakehouse_rt", FAIL),
    ("alerts_v2", FAIL),
    ("alertv2_genie_analysis", WARN),
    ("datascience_agent", WARN),
    ("zerobus_ingest_core", WARN),
    ("lakebase_cdf", WARN),
    ("dataclassificationws", WARN),
    ("anomaly_detection_ws", WARN),
    ("databricks_one", WARN),
    # used by optional further-exploration prompts; turn them on up front too
    ("genie_inspect_answer", WARN),
    ("genie_agent_subagents", WARN),
    ("ai_top_drivers", WARN),
)
# previews we turn on with fix=True (others are reported only)
FIXABLE_PREVIEWS = ("alertv2_genie_analysis",)
# Display names for the preview keys above, used only in printed and HTML output (keys stay in the state file).
# The names these previews have on the workspace's Previews page. README.md's "Previews to turn on" lists the same
# 12: the user turns all of them on before starting.
PREVIEW_LABELS = {
    "lakehouse_rt": "Lakehouse RT",
    "alerts_v2": "SQL Alerts V2",
    "alertv2_genie_analysis": "Alertv2 Genie Analysis",
    "datascience_agent": "Genie Code",
    "zerobus_ingest_core": "Lakeflow Connect Zerobus Ingest",
    "lakebase_cdf": "Lakebase CDF",
    "dataclassificationws": "Data Classification",
    "anomaly_detection_ws": "Data quality monitoring with anomaly detection (workspace level)",
    "databricks_one": "Databricks One",
    "genie_inspect_answer": "Genie Answer Inspection",
    "genie_agent_subagents": "Genie Agent Subagents",
    "ai_top_drivers": "Predictive AI Functions",
}


def _label(name: str) -> str:
    """'preview:<key>' -> 'preview: <public name>'; other check names are returned unchanged."""
    if name.startswith("preview:"):
        key = name.split(":", 1)[1]
        return f"preview: {PREVIEW_LABELS.get(key, 'preview feature')}"
    return name
# record/restore keys (inner field names) and the REST setting names they live under
EMBED_POLICY = "aibi_dashboard_embedding_access_policy"
EMBED_DOMAINS = "aibi_dashboard_embedding_approved_domains"
EMBED_POLICY_SETTING = "aibi_dash_embed_ws_acc_policy"
EMBED_DOMAINS_SETTING = "aibi_dash_embed_ws_apprvd_domains"
FM_ENDPOINTS = ("chat_model", "fast_model")
SYSTEM_TABLES = (
    "system.billing.usage", "system.billing.list_prices", "system.query.history",
    "system.access.table_lineage", "system.compute.warehouse_events",
)
APP_NAME_DEFAULT = naming.DEFAULT_APP_NAME


class PreflightFailed(RuntimeError):
    def __init__(self, results: list[Result]):
        self.results = results
        names = ", ".join(_label(r.name) for r in results if r.status == FAIL)
        super().__init__(f"preflight failed: {names}")


@dataclass
class Result:
    name: str
    status: str
    detail: str
    hint: str = ""
    fixed: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Ctx:
    w: Any
    cfg: Any
    host: str
    me: str
    state: dict


def _r(name, status, detail, hint="") -> Result:
    return Result(name, status, detail, hint)


def preview_status(w=None) -> dict:
    """Every preview the workshop uses, by its Previews-page name -> True (on), False (off) or None (not readable).
    Read-only; skills call it before suggesting a prompt that needs a preview."""
    if w is None:
        w = api.client()
    return {PREVIEW_LABELS.get(name, name): _preview_value(w, name) for name, _ in PREVIEWS}


def _preview_value(w, name: str) -> bool | None:
    got = api.get_or_none(w, f"/api/2.1/settings/{name}")
    if not got:
        return None
    eff = got.get("effective_boolean_val") or got.get("boolean_val") or {}
    return bool(eff.get("value")) if isinstance(eff, dict) else None


def _embed_policy(w) -> dict | None:
    got = api.get_or_none(w, f"/api/2.0/settings/types/{EMBED_POLICY_SETTING}/names/default")
    return ((got or {}).get(EMBED_POLICY) or {}) if got else None


def _embed_domains(w) -> list[str] | None:
    got = api.get_or_none(w, f"/api/2.0/settings/types/{EMBED_DOMAINS_SETTING}/names/default")
    if not got:
        return None
    return list(((got.get(EMBED_DOMAINS) or {}).get("approved_domains")) or [])


def app_domain_pattern(url: str) -> str | None:
    """'https://<app>-<wsid>.aws.databricksapps.com' -> '*.aws.databricksapps.com'."""
    host = url.split("://", 1)[-1].split("/", 1)[0]
    if "." not in host:
        return None
    return "*." + host.split(".", 1)[1]


# ---------------------------------------------------------------- checks ---------------------------------------------
def check_identity(c: Ctx) -> Result:
    try:
        me = c.w.current_user.me()
    except Exception as exc:
        return _r("identity", FAIL, f"cannot authenticate: {exc}", "Check the CLI profile / token")
    admin = any((g.display or "").lower() == "admins" for g in (me.groups or []))
    if admin:
        return _r("identity", PASS, f"{c.me} (workspace admin)")
    return _r("identity", WARN, f"{c.me} is not a workspace admin",
              "Previews, app deployment and some teardown steps need admin rights")


def check_catalog(c: Ctx) -> Result:
    try:
        cat = c.w.catalogs.get(c.cfg.catalog)
    except Exception:
        return _r("catalog", FAIL, f"catalog {c.cfg.catalog} not found",
                  "Create a catalog with a real storage root (not UC Default Storage) and set catalog on the "
                  "dev target in databricks.yml (README.md, \"Deploy in an existing workspace\")")
    try:
        eff = c.w.grants.get_effective(securable_type="catalog", full_name=c.cfg.catalog,
                                       principal=c.me)
        privs = {p.privilege.value if hasattr(p.privilege, "value") else str(p.privilege)
                 for a in (eff.privilege_assignments or []) for p in (a.privileges or [])}
    except Exception:
        privs = set()
    owner = cat.owner == c.me
    can_build = owner or "ALL_PRIVILEGES" in privs or {"USE_CATALOG", "CREATE_SCHEMA"} <= privs
    if not can_build:
        return _r("catalog", WARN, f"{c.cfg.catalog} exists; USE CATALOG and schema-creation rights not confirmed",
                  "ask the catalog owner for the catalog permissions listed under Requirements in README.md")
    return _r("catalog", PASS, f"{c.cfg.catalog} (owner {cat.owner})")


def check_storage(c: Ctx) -> Result:
    try:
        cat = c.w.catalogs.get(c.cfg.catalog)
    except Exception:
        return _r("catalog_storage", WARN, "catalog missing; storage not checked")
    root = getattr(cat, "storage_root", None) or getattr(cat, "storage_location", None)
    if not root:
        return _r("catalog_storage", WARN,
                  "storage root unknown (may be UC Default Storage)",
                  "Lakehouse//RT may not read Default Storage tables: use a catalog with its own storage root")
    if "default" in str(root).lower():
        return _r("catalog_storage", FAIL, f"catalog storage is default: {root}",
                  "Lakehouse//RT may not read default-storage tables; pick a catalog with a real storage root and "
                  "set it on the dev target in databricks.yml (README.md, \"Deploy in an existing workspace\")")
    return _r("catalog_storage", PASS, f"storage root {root}")


def check_warehouses(c: Ctx) -> Result:
    try:
        whs = list(c.w.warehouses.list())
    except Exception as exc:
        return _r("serverless_sql", FAIL, f"cannot list warehouses: {exc}")
    serverless = [w_ for w_ in whs if w_.enable_serverless_compute]
    if serverless:
        return _r("serverless_sql", PASS, f"{len(serverless)} serverless warehouse(s) visible")
    return _r("serverless_sql", WARN, "no serverless warehouse visible; the launch job will create one",
              "Enable serverless SQL for the workspace")


def check_serverless_compute(c: Ctx) -> Result:
    # Serverless jobs/notebooks are validated by the launch job (environment version 4); here we only report.
    return _r("serverless_jobs", INFO, "checked by the launch job (environment_version 4)")


def check_previews(c: Ctx) -> list[Result]:
    out = []
    for name, severity in PREVIEWS:
        val = _preview_value(c.w, name)
        if val is None:
            out.append(_r(f"preview:{name}", WARN, "setting not readable", "Check the settings API access"))
        elif val:
            out.append(_r(f"preview:{name}", PASS, "on"))
        else:
            fixable = name in FIXABLE_PREVIEWS
            where = f"a workspace admin turns on {PREVIEW_LABELS.get(name, name)} under Previews"
            if name == "lakehouse_rt":
                where += " (if it isn't on the Previews page, check that Lakehouse//RT is available in this region)"
            hint = (where + " (or run preflight with fix=True)" if fixable else where) + \
                "; turn on every preview in README.md's list before you start"
            out.append(_r(f"preview:{name}", severity, "off", hint))
    return out


def check_lakebase(c: Ctx) -> Result:
    got = api.get_or_none(c.w, "/api/2.0/postgres/projects")
    if got is None:
        return _r("lakebase", FAIL, "Lakebase Autoscaling API not reachable",
                  "Lakebase Autoscaling must be enabled for this workspace")
    return _r("lakebase", PASS, f"{len(got.get('projects', []) or [])} project(s) visible")


def check_apps(c: Ctx) -> Result:
    name = c.cfg.app_name or APP_NAME_DEFAULT
    try:
        c.w.apps.list()
    except Exception as exc:
        return _r("apps", FAIL, f"Apps API unavailable: {exc}")
    existing = api.get_or_none(c.w, f"/api/2.0/apps/{name}")
    if existing is None:
        return _r("apps", PASS, f"Apps available; name {name} is free")
    ours = (c.state.get("resources", {}).get("app") or {}).get("name") == name
    # First launch: the bundle has just created the app but the state file isn't populated yet.
    ours = ours or (existing.get("creator") == c.me
                    and any(tag in (existing.get("description") or "") for tag in ("Launchpad", naming.DISPLAY_PREFIX)))
    if ours:
        return _r("apps", PASS, f"Apps available; {name} already belongs to this deployment")
    return _r("apps", FAIL, f"app name {name} is already used by another app",
              "Choose another app_name (bundle variable app_name)")


def check_fmapi(c: Ctx) -> Result:
    bad = []
    for key in FM_ENDPOINTS:
        model = getattr(c.cfg, key, None)
        if not model:
            continue
        try:
            ep = c.w.serving_endpoints.get(model)
            state = ep.state.ready.value if ep.state and ep.state.ready else "UNKNOWN"
        except Exception as exc:
            state = f"missing ({type(exc).__name__})"
        if state != "READY":
            bad.append(f"{key}={model}:{state}")
    if bad:
        return _r("fmapi", FAIL, "; ".join(bad),
                  "Check Serving in your region (preflight checks it); pick READY foundation model endpoints "
                  "(chat_model, fast_model)")
    return _r("fmapi", PASS, f"{c.cfg.chat_model}, {c.cfg.fast_model} READY")


def check_ai_functions(c: Ctx) -> Result:
    res = api.run_sql(c.w, c.cfg.sql_warehouse_id, "SELECT ai_classify('refund request', ARRAY('returns', 'billing'))",
                      raise_on_error=False) if c.cfg.sql_warehouse_id else None
    if res is None:
        return _r("ai_functions", WARN, "no SQL warehouse to test ai_classify")
    if res.ok:
        return _r("ai_functions", PASS, "ai_classify works")
    return _r("ai_functions", WARN, f"ai_classify failed: {str(res.error)[:120]}",
              "AI Functions run in the pipeline; check that AI Functions are available in your region")


def check_system_tables(c: Ctx) -> list[Result]:
    out = []
    for t in SYSTEM_TABLES:
        if not c.cfg.sql_warehouse_id:
            out.append(_r(f"system:{t}", WARN, "no warehouse to probe"))
            continue
        res = api.run_sql(c.w, c.cfg.sql_warehouse_id, f"SELECT 1 FROM {t} LIMIT 1", raise_on_error=False)
        if res.ok:
            out.append(_r(f"system:{t}", PASS, "readable"))
        else:
            out.append(_r(f"system:{t}", WARN, f"not readable: {str(res.error)[:100]}",
                          "FinOps and Warehouse Fit degrade without it (ask an account admin to enable it)"))
    return out


def check_embedding(c: Ctx) -> Result:
    policy = _embed_policy(c.w)
    if policy is None:
        return _r("dashboard_embedding", WARN, "embedding policy not readable")
    kind = policy.get("access_policy_type")
    if kind == "ALLOW_ALL_DOMAINS":
        return _r("dashboard_embedding", PASS, "ALLOW_ALL_DOMAINS")
    domains = _embed_domains(c.w) or []
    app_url = ((c.state.get("resources", {}) or {}).get("app") or {}).get("url") or ""
    pattern = app_domain_pattern(app_url) if app_url else None
    if pattern is None:
        # no deployment yet: use any running app in this workspace as the reference domain
        for app in c.w.apps.list():
            if app.url:
                pattern = app_domain_pattern(app.url)
                break
    if pattern and pattern in domains:
        return _r("dashboard_embedding", PASS, f"{kind}; {pattern} approved")
    return _r("dashboard_embedding", WARN, f"{kind}; {pattern} not in approved domains",
              f"Add {pattern} to approved embedding domains (preflight fix=True)")


def check_existing(c: Ctx) -> Result:
    st = c.state
    if st.get("created_at") and st.get("demo_id") == c.cfg.demo_id:
        return _r("existing_deployment", INFO, f"state found for demo {c.cfg.demo_id}; deploy will update it")
    if st.get("created_at"):
        return _r("existing_deployment", WARN, f"state for demo {st.get('demo_id')} exists in this schema",
                  "Use another schema, or tear that deployment down first")
    return _r("existing_deployment", PASS, "no Quickstart deployment in this schema")


# ---------------------------------------------------------------- fixes ------------------------------------------------
def _fix(c: Ctx, results: list[Result], record_state: bool = True) -> None:
    def record(setting: str, before: Any, after: Any) -> None:
        if not record_state:
            return
        # first 'before' wins (teardown restores it); later changes only update 'after'
        c.state = state_mod.update(
            c.w, c.cfg.catalog, c.cfg.schema,
            lambda s: state_mod.record_setting_change(s, setting, before, after),
        )

    by_name = {r.name: r for r in results}
    for name in FIXABLE_PREVIEWS:
        r = by_name.get(f"preview:{name}")
        if r and r.status != PASS:
            before = _preview_value(c.w, name)
            # flat body: the wrapped {"setting": {...}} form is rejected for these preview settings
            api.call(c.w, "PATCH", f"/api/2.1/settings/{name}",
                     body={"name": name, "boolean_val": {"value": True}})
            if _preview_value(c.w, name):
                record(name, bool(before), True)
                r.status, r.detail, r.fixed = PASS, "on (enabled by preflight fix)", True

    er = by_name.get("dashboard_embedding")
    policy = _embed_policy(c.w)
    if er and er.status != PASS and policy and policy.get("access_policy_type") == "ALLOW_APPROVED_DOMAINS":
        domains = _embed_domains(c.w) or []
        app_url = ((c.state.get("resources", {}) or {}).get("app") or {}).get("url") or ""
        pattern = app_domain_pattern(app_url) if app_url else None
        if pattern and pattern not in domains:
            api.call(c.w, "PATCH", f"/api/2.0/settings/types/{EMBED_DOMAINS_SETTING}/names/default",
                     body={"setting": {"name": "default", EMBED_DOMAINS: {"approved_domains": domains + [pattern]}}})
            record(EMBED_DOMAINS, domains, domains + [pattern])
            er.status, er.detail, er.fixed = PASS, f"{pattern} added", True


# ---------------------------------------------------------------- runner ----------------------------------------------
def run_preflight(
    w,
    cfg,
    *,
    fix: bool = False,
    raise_on_fail: bool = True,
    display_html: Callable[[str], None] | None = None,
    record: bool = True,
) -> dict:
    """record=False: do not write the summary or setting changes to the state file (used by dev tests)."""
    t0 = dt.datetime.now()
    st = state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    host = (w.config.host or "").rstrip("/")
    ctx = Ctx(w=w, cfg=cfg, host=host, me=api.current_user(w), state=st)

    def _serial(fn: Callable[[Ctx], Result]) -> list[Result]:
        try:
            return [fn(ctx)]
        except Exception as exc:
            return [_r(fn.__name__, FAIL, f"check crashed: {type(exc).__name__}: {str(exc)[:160]}")]

    groups: list[Callable[[], list[Result]]] = [
        lambda: _serial(check_identity),
        lambda: _serial(check_catalog),
        lambda: _serial(check_storage),
        lambda: _serial(check_warehouses),
        lambda: _serial(check_serverless_compute),
        lambda: check_previews(ctx),
        lambda: _serial(check_lakebase),
        lambda: _serial(check_apps),
        lambda: _serial(check_fmapi),
        lambda: _serial(check_ai_functions),
        lambda: check_system_tables(ctx),
        lambda: _serial(check_embedding),
        lambda: _serial(check_existing),
    ]
    results: list[Result] = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for part in pool.map(lambda g: g(), groups):
            results.extend(part)

    if fix:
        _fix(ctx, results, record_state=record)

    failed = [r for r in results if r.status == FAIL]
    summary = {
        "ran_at": t0.isoformat(timespec="seconds"),
        "seconds": round((dt.datetime.now() - t0).total_seconds(), 1),
        "ok": not failed,
        "counts": {s: sum(r.status == s for r in results) for s in (PASS, WARN, FAIL, INFO)},
        "checks": [r.as_dict() for r in results],
    }
    # record in state (only when a state volume exists; preflight may run before deploy)
    if record:
        try:
            def _mut(s):
                s["preflight"] = summary
            state_mod.update(w, cfg.catalog, cfg.schema, _mut)
        except Exception as exc:
            log.warn(f"preflight result not saved to state: {exc}")

    print_table(results)
    if display_html is not None:
        display_html(table_html(results))
    if failed and raise_on_fail:
        raise PreflightFailed(failed)
    return summary


def print_table(results: list[Result]) -> None:
    width = max(len(_label(r.name)) for r in results) if results else 10
    for r in results:
        mark = {"PASS": "✔", "WARN": "⚠", "FAIL": "✖", "INFO": "·"}[r.status]
        fixed = " (fixed)" if r.fixed else ""
        print(f"{mark} {r.status:<4} {_label(r.name):<{width}}  {r.detail}{fixed}")
        if r.hint and r.status != PASS:
            print(f"{'':<11}{'':<{width}}  → {r.hint}")


def table_html(results: list[Result]) -> str:
    colors = {"PASS": "#00A972", "WARN": "#FFAB00", "FAIL": "#FF3621", "INFO": "#919191"}
    rows = "".join(
        f"<tr><td style='color:{colors[r.status]};font-weight:600'>{r.status}</td>"
        f"<td>{html.escape(_label(r.name))}</td><td>{html.escape(r.detail)}{(' · ' + html.escape(r.hint)) if r.hint and r.status != 'PASS' else ''}</td></tr>"
        for r in results
    )
    return ("<h3>Quickstart preflight</h3><table><thead><tr><th>Status</th><th>Check</th><th>Detail</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")
