"""Full teardown: discover -> plan -> execute -> verify (DEMO.md §4.1, CONTRACTS §1, §5, §8, TASKS Phase 4).

Safety rule (every destructive step):
    eligible  <=>  name matches the Launchpad convention
                   AND (tag launchpad=<demo_id>  OR  listed in the state file  OR  inside a Launchpad folder)
Anything else is reported as KEPT and never touched. The state file is read first and kept in memory because the
schema (and the state file with it) is dropped during execution.

Dry-run is the default. A real run requires `confirm == "DELETE LAUNCHPAD"`.
"""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import api, log, naming
from . import state as state_mod

CONFIRM_PHRASE = "DELETE LAUNCHPAD"

# Execution order (TEARDOWN plan). Schema drop runs before the warehouses because DROP ... CASCADE needs a
# running SQL warehouse; the warehouses are deleted immediately afterwards.
ORDER = (
    "job_run",
    "app",
    "job",
    "pipeline",
    "alert",
    "dashboard",
    "genie_space",
    "synced_table",
    "metric_view",
    "serving_endpoint",
    "vector_search_index",
    "vector_search_endpoint",
    "lakebase_branch",
    "lakebase_project",
    "share",
    "recipient",
    "registered_model",
    "experiment",
    "schema",
    "catalog",
    "warehouse",
    "notification_destination",
    "skill_folder",
    "ui_folder",
    "bundle_root",
)
# Registry type -> teardown kind. Unknown registry types are reported, never deleted.
REGISTRY_KIND = {
    "genie_space": "genie_space", "synced_table": "synced_table",
    "metric_view": "metric_view", "serving_endpoint": "serving_endpoint",
    "vector_search_index": "vector_search_index", "vector_search_endpoint": "vector_search_endpoint",
    "lakebase_branch": "lakebase_branch", "lakebase_project": "lakebase_project", "share": "share",
    "recipient": "recipient", "registered_model": "registered_model", "experiment": "experiment",
    "catalog": "catalog", "lakebase_catalog": "catalog", "genie_code_skill": "skill_folder",
    "dashboard": "dashboard", "alert": "alert", "job": "job", "pipeline": "pipeline", "app": "app",
    "warehouse": "warehouse", "notification_destination": "notification_destination",
}
# Registry entries the cost guard may delete in safe mode / time boxes (CONTRACTS, coordinator).
OPTIONAL_TYPES = ("serving_endpoint", "vector_search_endpoint", "vector_search_index")
SETTINGS_STEP = "settings"


# ---------------------------------------------------------------- pure eligibility ---------------------------------
def is_eligible(name_ok: bool, tag_ok: bool = False, in_registry: bool = False, in_folder: bool = False) -> bool:
    """The safety rule in one place. Name convention is always required."""
    return bool(name_ok and (tag_ok or in_registry or in_folder))


def evidence(name_ok: bool, tag_ok: bool, in_registry: bool, in_folder: bool) -> list[str]:
    out = []
    if name_ok:
        out.append("name")
    if tag_ok:
        out.append("tag")
    if in_registry:
        out.append("state")
    if in_folder:
        out.append("folder")
    return out


@dataclass
class Target:
    kind: str
    key: str  # identifier used for deletion (id or full name or path)
    name: str
    eligible: bool
    evidence: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def label(self) -> str:
        return f"{self.kind}:{self.name or self.key}"


@dataclass
class Discovery:
    eligible: list[Target] = field(default_factory=list)
    kept: list[Target] = field(default_factory=list)  # name looked like Launchpad but failed the safety rule
    errors: list[str] = field(default_factory=list)  # discovery failures (skipped, never fatal)

    def by_kind(self, kind: str) -> list[Target]:
        return [t for t in self.eligible if t.kind == kind]


@dataclass
class Result:
    kind: str
    name: str
    key: str
    action: str  # delete | cancel | stop | restore | drop | skip
    status: str  # planned | deleted | gone | failed | kept | restored
    detail: str = ""

    def as_row(self) -> dict:
        return dc.asdict(self)


def _paged(w, path: str, items_key: str, query: dict | None = None) -> list[dict]:
    out: list[dict] = []
    token = None
    for _ in range(200):
        q = dict(query or {})
        if token:
            q["page_token"] = token
        resp = api.call(w, "GET", path, query=q) or {}
        out.extend(resp.get(items_key, []) or [])
        token = resp.get("next_page_token")
        if not token:
            break
    return out


def _tag_value(tags: Any, key: str) -> str | None:
    """Tags come as dict {k: v}, list [{key, value}] or SDK objects with custom_tags."""
    if not tags:
        return None
    if isinstance(tags, dict):
        return tags.get(key)
    if isinstance(tags, list):
        for t in tags:
            k = t.get("key") if isinstance(t, dict) else getattr(t, "key", None)
            if k == key:
                return t.get("value") if isinstance(t, dict) else getattr(t, "value", None)
    return None


def _state_index(state: dict) -> set[tuple[str, str]]:
    """(type, id) pairs the state file vouches for (registry entries + bundle resources)."""
    idx: set[tuple[str, str]] = set()
    res = state.get("resources", {}) or {}
    for key in ("sql_warehouse_id", "rt_warehouse_id"):
        if res.get(key):
            idx.add(("warehouse", str(res[key])))
    if res.get("pipeline_id"):
        idx.add(("pipeline", str(res["pipeline_id"])))
    for jid in (res.get("jobs") or {}).values():
        if jid:
            idx.add(("job", str(jid)))
    for did in (res.get("dashboards") or {}).values():
        if did:
            idx.add(("dashboard", str(did)))
    if res.get("genie_space_id"):
        idx.add(("genie_space", str(res["genie_space_id"])))
    app = res.get("app") or {}
    if app.get("name"):
        idx.add(("app", str(app["name"])))
    lb = res.get("lakebase") or {}
    if lb.get("project"):
        idx.add(("lakebase_project", str(lb["project"])))
    for e in state.get("registry", []) or []:
        if e.get("type") and e.get("id") is not None:
            idx.add((str(e["type"]), str(e["id"])))
    return idx


def _registered(idx: set, kinds: tuple[str, ...], ident: str) -> bool:
    return any((k, str(ident)) in idx for k in kinds)


def _ui_folder(me: str) -> str:
    return f"/Workspace/Users/{me}/{naming.UI_FOLDER}"


def _bundle_root(me: str) -> str:
    return f"/Workspace/Users/{me}/.bundle/{naming.BUNDLE_NAME}"


def _skills_root(me: str) -> str:
    return f"/Workspace/Users/{me}/.assistant/skills"


def _norm_path(path: str | None) -> str:
    """Lakeview reports /Users/...; the workspace file API reports /Workspace/Users/... -> one form."""
    p = (path or "").rstrip("/")
    return p[len("/Workspace"):] if p.startswith("/Workspace/") else p


def _in_folder(path: str | None, folder: str) -> bool:
    p, f = _norm_path(path), _norm_path(folder)
    return bool(p) and (p == f or p.startswith(f + "/"))


def _sdk_tags(tags_obj) -> dict:
    """SDK EndpointTags(custom_tags=[...]) -> {key: value}."""
    if not tags_obj:
        return {}
    return {t.key: t.value for t in (getattr(tags_obj, "custom_tags", None) or [])}


def _created_by_demo(entry: dict) -> bool:
    return entry.get("created_by_demo") is True or (entry.get("extra") or {}).get("created_by_demo") is True


def _fq(full: str) -> str:
    """Backtick-quote a dotted UC name: a.b.c -> `a`.`b`.`c`."""
    return ".".join("`" + part.replace("`", "") + "`" for part in full.split("."))


def _object_exists(w, kind: str, key: str) -> bool:
    """Existence check for a registry-listed object. Errors other than not-found propagate."""
    getters = {
        "genie_space": lambda: api.call(w, "GET", f"/api/2.0/genie/spaces/{key}"),
        "synced_table": lambda: w.tables.get(key),
        "metric_view": lambda: w.tables.get(key),
        "serving_endpoint": lambda: w.serving_endpoints.get(key),
        "vector_search_index": lambda: w.vector_search_indexes.get_index(index_name=key),
        "vector_search_endpoint": lambda: w.vector_search_endpoints.get_endpoint(endpoint_name=key),
        "lakebase_branch": lambda: api.call(w, "GET", f"/api/2.0/postgres/{key}"),
        "lakebase_project": lambda: api.call(w, "GET", f"/api/2.0/postgres/projects/{key}"),
        "share": lambda: w.shares.get(name=key),
        "recipient": lambda: w.recipients.get(name=key),
        "registered_model": lambda: w.registered_models.get(full_name=key),
        "experiment": lambda: w.experiments.get_experiment(experiment_id=key),
        "catalog": lambda: w.catalogs.get(key),
        "skill_folder": lambda: w.workspace.get_status(key),
        "dashboard": lambda: api.call(w, "GET", f"/api/2.0/lakeview/dashboards/{key}"),
        "alert": lambda: api.call(w, "GET", f"/api/2.0/alerts/{key}"),
        "job": lambda: w.jobs.get(int(key)),
        "pipeline": lambda: w.pipelines.get(key),
        "app": lambda: w.apps.get(key),
        "warehouse": lambda: w.warehouses.get(key),
    }
    get = getters.get(kind)
    if get is None:  # no cheap existence probe (e.g. notification destinations): let the delete decide
        return True
    try:
        got = get()
    except Exception as exc:
        if _is_not_found(exc):
            return False
        raise
    return got is not None


def _exists(get: Callable[[], Any]) -> bool:
    try:
        get()
        return True
    except Exception as exc:
        if _is_not_found(exc):
            return False
        raise


def _safe(errors: list[str], label: str, fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception as exc:
        errors.append(f"{label}: {type(exc).__name__}: {str(exc)[:200]}")


# ---------------------------------------------------------------- discovery ----------------------------------------
def discover(w, cfg, state: dict, *, me: str | None = None, include_bundle_root: bool = True) -> Discovery:
    """Find every Launchpad object for this demo_id. Read-only."""
    me = me or api.current_user(w)
    demo = cfg.demo_id
    idx = _state_index(state)
    ui = _ui_folder(me)
    disc = Discovery()
    add = disc.eligible.append

    def consider(kind, key, name, name_ok, tag_ok=False, kinds=(), in_folder=False, meta=None):
        in_reg = _registered(idx, kinds, key) if kinds else False
        ok = is_eligible(name_ok, tag_ok, in_reg, in_folder)
        t = Target(kind, str(key), name or "", ok, evidence(name_ok, tag_ok, in_reg, in_folder), meta or {})
        if ok:
            add(t)
        elif name_ok:
            disc.kept.append(t)

    # apps: no tags; eligible by name AND state
    def _apps():
        for app in w.apps.list():
            if _app_state(app) == "DELETING":  # already on its way out
                continue
            consider("app", app.name, app.name, naming.is_launchpad_name(app.name), kinds=("app",))

    # jobs and pipelines: tag AND name, or state
    def _jobs():
        for job in w.jobs.list(limit=100):
            s = job.settings
            name = (s.name if s else "") or ""
            tags = s.tags if s else None
            consider("job", job.job_id, name, naming.strip_workshop_prefix(name).lower().startswith("launchpad-"),
                     tag_ok=_tag_value(tags, naming.TAG_KEY) == demo, kinds=("job",))

    def _pipelines():
        for p in w.pipelines.list_pipelines(max_results=100):
            name = p.name or ""
            if not naming.strip_workshop_prefix(name).lower().startswith("launchpad"):
                continue
            tags = None
            try:
                tags = w.pipelines.get(p.pipeline_id).spec.tags
            except Exception:
                pass
            consider("pipeline", p.pipeline_id, name, True,
                     tag_ok=_tag_value(tags, naming.TAG_KEY) == demo, kinds=("pipeline",))

    def _warehouses():
        for wh in w.warehouses.list():
            name = wh.name or ""
            tags = _sdk_tags(wh.tags)
            consider("warehouse", wh.id, name, naming.is_launchpad_name(name),
                     tag_ok=_tag_value(tags, naming.TAG_KEY) == demo, kinds=("warehouse",))

    def _dashboards():
        for d in _paged(w, "/api/2.0/lakeview/dashboards", "dashboards"):
            name = d.get("display_name") or ""
            if not naming.is_launchpad_name(name) or d.get("lifecycle_state") == "TRASHED":
                continue
            full = api.get_or_none(w, f"/api/2.0/lakeview/dashboards/{d['dashboard_id']}") or {}
            path = full.get("path") or d.get("path")
            parent = full.get("parent_path") or (path.rsplit("/", 1)[0] if path else "")
            consider("dashboard", d["dashboard_id"], name, True, kinds=("dashboard",),
                     in_folder=_in_folder(parent, ui), meta={"path": path})

    def _alerts():
        for a in _paged(w, "/api/2.0/alerts", "alerts"):
            name = a.get("display_name") or ""
            if not naming.is_launchpad_name(name) or a.get("lifecycle_state") == "TRASHED":
                continue
            full = api.get_or_none(w, f"/api/2.0/alerts/{a['id']}") or {}
            parent = full.get("parent_path") or ""
            consider("alert", a["id"], name, True, kinds=("alert",),
                     in_folder=_in_folder(parent, ui), meta={"parent_path": parent})

    def _genie():
        # The Lakeshore Analyst is a bundle resource (Destroy removes it too); TEARDOWN deletes it like the other
        # bundle resources. Evidence: the state file (the launch records its id) or, when the API reports it, the
        # workshop's UI folder as its parent.
        for s_ in _paged(w, "/api/2.0/genie/spaces", "spaces"):
            title = s_.get("title") or ""
            if naming.is_launchpad_name(title):
                consider("genie_space", s_["space_id"], title, True, kinds=("genie_space",),
                         in_folder=_in_folder(s_.get("parent_path"), ui))

    def _serving():
        for e in w.serving_endpoints.list():
            name = e.name or ""
            consider("serving_endpoint", e.name, name, naming.is_launchpad_name(name),
                     tag_ok=_tag_value(e.tags and {t.key: t.value for t in e.tags}, naming.TAG_KEY) == demo,
                     kinds=("serving_endpoint",))

    def _vector():
        for v in w.vector_search_endpoints.list_endpoints():
            name = v.name or ""
            tags = {t.key: t.value for t in (v.custom_tags or [])}
            consider("vector_search_endpoint", v.name, name, naming.is_launchpad_name(name),
                     tag_ok=_tag_value(tags, naming.TAG_KEY) == demo, kinds=("vector_search_endpoint",))

    def _lakebase():
        for p in _paged(w, "/api/2.0/postgres/projects", "projects"):
            pid = p.get("project_id") or ""
            consider("lakebase_project", pid, pid, naming.is_launchpad_name(pid), kinds=("lakebase_project",))

    def _registry_entry(e: dict) -> None:
        rtype = str(e.get("type", ""))
        key = e.get("id")
        if key is None:
            return
        kind = REGISTRY_KIND.get(rtype)
        if kind is None:
            disc.errors.append(f"registry entry type {rtype!r} ({key}) is not handled: left in place")
            return
        if kind == "catalog" and not _created_by_demo(e):
            disc.kept.append(Target("catalog", str(key), e.get("name") or str(key), False, ["state"],
                                    {"reason": "catalog not created by this demo"}))
            return
        if any(t.kind == kind and t.key == str(key) for t in disc.eligible):
            return
        if _object_exists(w, kind, str(key)):
            add(Target(kind, str(key), e.get("name") or str(key), True, ["state"],
                       {"registry": True, "created_by": e.get("created_by")}))

    def _registry():
        for e in state.get("registry", []) or []:
            # one bad entry must not hide the others: each is handled and any error recorded
            _safe(disc.errors, f"registry {e.get('type')}:{e.get('id')}", lambda entry=e: _registry_entry(entry))

    def _destinations():
        for d in w.notification_destinations.list():
            name = d.display_name or ""
            if naming.strip_workshop_prefix(name).lower().startswith("launchpad"):
                consider("notification_destination", d.id, name, True, kinds=("notification_destination",))

    def _schema():
        ok = (state.get("catalog") == cfg.catalog and state.get("schema") == cfg.schema
              and str(state.get("demo_id")) == demo)
        full = f"{cfg.catalog}.{cfg.schema}"
        if ok and _exists(lambda: w.schemas.get(full)):
            add(Target("schema", full, cfg.schema, True, ["state"]))

    def _ui():
        try:
            children = list(w.workspace.list(ui))
        except Exception:
            return
        add(Target("ui_folder", ui, naming.UI_FOLDER, True, ["folder"],
                   {"children": [c.path for c in children]}))

    def _skills():
        root = _skills_root(me)
        canonical = set()
        if cfg.files_root:
            try:
                canonical = {o.path.rsplit("/", 1)[-1] for o in w.workspace.list(f"{cfg.files_root}/.agents/skills")}
            except Exception:
                canonical = set()
        try:
            children = list(w.workspace.list(root))
        except Exception:
            return
        for c in children:
            base = c.path.rsplit("/", 1)[-1]
            if not base.startswith(naming.SKILL_PREFIX):
                continue
            if any(t.kind == "skill_folder" and t.key == c.path for t in disc.eligible):
                continue  # already planned from the registry
            in_reg = any((k, c.path) in idx or (k, base) in idx for k in ("genie_code_skill", "skill"))
            ok = is_eligible(True, False, in_reg or base in canonical, False)
            t = Target("skill_folder", c.path, base, ok, evidence(True, False, in_reg or base in canonical, False))
            (add if ok else disc.kept.append)(t)

    def _bundle():
        if include_bundle_root:
            try:
                w.workspace.get_status(_bundle_root(me))
            except Exception:
                return
            add(Target("bundle_root", _bundle_root(me), "bundle root", True, ["folder"]))

    steps = [
        ("apps", _apps), ("jobs", _jobs), ("pipelines", _pipelines), ("warehouses", _warehouses),
        ("dashboards", _dashboards), ("alerts", _alerts), ("genie", _genie), ("serving", _serving),
        ("vector", _vector), ("lakebase", _lakebase), ("registry", _registry),
        ("destinations", _destinations), ("schema", _schema), ("ui_folder", _ui), ("skills", _skills),
        ("bundle_root", _bundle),
    ]
    for label, fn in steps:
        _safe(disc.errors, label, fn)
    return disc


# ---------------------------------------------------------------- planning -----------------------------------------
def _kept_reason(t: Target) -> str:
    if "name" in t.evidence and len(t.evidence) == 1:
        return "name matches, but no tag, state entry or Launchpad folder ties it to this demo: kept"
    return "failed the ownership rule: " + (", ".join(t.evidence) or "no evidence")


def plan(disc: Discovery) -> list[Result]:
    rows: list[Result] = []
    for kind in ORDER:
        for t in disc.by_kind(kind):
            action = "cancel" if kind == "job_run" else ("drop" if kind == "schema" else "delete")
            rows.append(Result(kind, t.name, t.key, action, "planned", ", ".join(t.evidence)))
    for t in disc.kept:
        rows.append(Result(t.kind, t.name, t.key, "skip", "kept", _kept_reason(t)))
    return rows


# ---------------------------------------------------------------- execution ----------------------------------------
GONE = ("gone", "already deleted")


def _app_state(app) -> str:
    cs = getattr(app, "compute_status", None)
    st = getattr(cs, "state", None)
    return str(getattr(st, "value", st) or "").upper()


def _delete_app(w, name: str, attempts: int = 8, pause_s: float = 15.0) -> None:
    """Stop (and WAIT for STOPPED), then delete; an app can't be deleted while it's STARTING/STOPPING."""
    import time

    try:
        app = w.apps.get(name)
    except Exception as exc:
        if _is_not_found(exc):
            return
        raise
    if _app_state(app) == "DELETING":
        return
    if _app_state(app) not in ("STOPPED", "ERROR", ""):
        try:
            w.apps.stop(name)
        except Exception as exc:
            if _is_not_found(exc):
                return
    for attempt in range(attempts):
        try:
            w.apps.delete(name)
            return
        except Exception as exc:
            if _is_not_found(exc):
                return
            if attempt == attempts - 1:
                raise
            time.sleep(pause_s)  # still STOPPING / deployment in flight: retry


def _is_not_found(exc: Exception) -> bool:
    if isinstance(exc, api.ApiError):
        return exc.not_found
    if type(exc).__name__ in ("NotFound", "ResourceDoesNotExist", "NoSuchDirectoryException"):
        return True
    if getattr(exc, "status_code", None) == 404:
        return True
    msg = str(exc).lower()
    return "not found" in msg or "does not exist" in msg or "doesn't exist" in msg or "404" in msg[:60]


def delete_registry_entry(w, entry: dict, sql_warehouse_id: str | None = None) -> str:
    """Delete one registry resource (cost guard: optional endpoints, expired time boxes).

    Returns deleted | gone | unsupported:<type> | failed:<error>. Unknown types are reported, never guessed.
    """
    rtype = str(entry.get("type", ""))
    kind = REGISTRY_KIND.get(rtype)
    if kind is None:
        log.warn(f"registry entry of unknown type {rtype!r} left in place: {entry}")
        return f"unsupported:{rtype}"
    key = str(entry.get("id"))
    try:
        _delete_kind(w, kind, key, entry.get("name") or key, sql_warehouse_id=sql_warehouse_id)
        return "deleted"
    except _Kept as exc:
        return f"kept:{exc}"
    except Exception as exc:
        if _is_not_found(exc):
            return "gone"
        return f"failed:{type(exc).__name__}:{str(exc)[:160]}"


def _delete_vs_endpoint(w, name: str) -> None:
    for ix in list(w.vector_search_indexes.list_indexes(endpoint_name=name)):
        w.vector_search_indexes.delete_index(index_name=ix.name)
    w.vector_search_endpoints.delete_endpoint(endpoint_name=name)


def _delete_kind(w, kind: str, key: str, name: str = "", *, sql_warehouse_id: str | None = None,
                 folders: dict | None = None) -> None:
    """Delete one object of a teardown kind. Raises on failure; not-found is raised so callers can mark it gone."""
    folders = folders or {}

    def sql(statement: str) -> None:
        if not sql_warehouse_id:
            raise RuntimeError("no SQL warehouse to run " + statement.split()[0] + " " + statement.split()[1])
        api.run_sql(w, sql_warehouse_id, statement)

    if kind == "job":
        try:
            w.jobs.cancel_all_runs(job_id=int(key))
        except Exception as exc:
            if not _is_not_found(exc):
                log.warn(f"cancel runs for job {key}: {exc}")
        w.jobs.delete(job_id=int(key))
    elif kind == "app":
        _delete_app(w, key)
    elif kind == "pipeline":
        try:
            w.pipelines.stop(key)
        except Exception:
            pass
        w.pipelines.delete(key)
    elif kind == "alert":
        w.alerts_v2.trash_alert(id=key)
    elif kind == "dashboard":
        w.lakeview.trash(dashboard_id=key)
    elif kind == "genie_space":
        api.call(w, "DELETE", f"/api/2.0/genie/spaces/{key}")
    elif kind == "synced_table":
        # Lakebase synced tables are deleted through the Postgres API; fall back to the UC table.
        try:
            api.call(w, "DELETE", f"/api/2.0/postgres/synced_tables/{key}")
        except api.ApiError as exc:
            if not exc.not_found:
                raise
            w.tables.delete(key)
    elif kind == "metric_view":
        # The Unity Catalog API needs no warehouse (teardown may already have deleted ours); SQL is the fallback.
        try:
            w.tables.delete(key)
        except Exception as exc:
            if _is_not_found(exc) or not sql_warehouse_id:
                raise
            sql(f"DROP VIEW IF EXISTS {_fq(key)}")
    elif kind == "serving_endpoint":
        w.serving_endpoints.delete(key)
    elif kind == "vector_search_index":
        w.vector_search_indexes.delete_index(index_name=key)
    elif kind == "vector_search_endpoint":
        _delete_vs_endpoint(w, key)
    elif kind == "lakebase_branch":
        api.call(w, "DELETE", f"/api/2.0/postgres/{key}")
    elif kind == "lakebase_project":
        api.call(w, "DELETE", f"/api/2.0/postgres/projects/{key}", query={"purge": "true"})
    elif kind == "share":
        w.shares.delete(name=key)
    elif kind == "recipient":
        w.recipients.delete(name=key)
    elif kind == "registered_model":
        w.registered_models.delete(full_name=key)
    elif kind == "experiment":
        w.experiments.delete_experiment(experiment_id=key)
    elif kind == "schema":
        # force=True drops the schema with its tables, views and volumes, like DROP SCHEMA ... CASCADE, without a warehouse
        try:
            w.schemas.delete(key, force=True)
        except Exception as exc:
            if _is_not_found(exc) or not sql_warehouse_id:
                raise
            sql(f"DROP SCHEMA IF EXISTS {_fq(key)} CASCADE")
    elif kind == "catalog":
        sql(f"DROP CATALOG IF EXISTS {_fq(key)} CASCADE")
    elif kind == "warehouse":
        w.warehouses.delete(key)
    elif kind == "notification_destination":
        w.notification_destinations.delete(key)
    elif kind == "skill_folder":
        w.workspace.delete(key, recursive=True)
    elif kind == "ui_folder":
        import time

        planned = set(folders.get("dash_paths", set()))
        unknown: list[str] = []
        for attempt in range(4):  # the listing can lag a trashed object by a few seconds
            children = [c.path for c in w.workspace.list(key)]
            for c in children:
                if _norm_path(c) in planned:
                    try:
                        w.workspace.delete(c)
                    except Exception as exc:
                        if not _is_not_found(exc):
                            raise
            unknown = [c for c in children if _norm_path(c) not in planned]
            if not unknown:
                break
            if attempt < 3:
                time.sleep(2)
        if unknown:
            raise _Kept(f"folder not empty, kept: {', '.join(unknown)[:300]}")
        w.workspace.delete(key)
    elif kind == "bundle_root":
        w.workspace.delete(key, recursive=True)
    else:
        raise _Kept(f"no executor for {kind}")


class _Kept(Exception):
    """Raised for an object deliberately left in place (reported as kept, not failed)."""


def _execute_one(w, cfg, state: dict, t: Target, folders: dict, results: list[Result]) -> None:
    action = "drop" if t.kind == "schema" else "delete"
    try:
        _delete_kind(w, t.kind, t.key, t.name, sql_warehouse_id=cfg.sql_warehouse_id, folders=folders)
    except _Kept as exc:
        results.append(Result(t.kind, t.name, t.key, action, "kept", str(exc)))
        return
    results.append(Result(t.kind, t.name, t.key, action, "deleted"))


def _restore_settings(w, state: dict, results: list[Result]) -> None:
    """Undo workspace settings recorded in state.settings_changes (restores each `before`)."""
    for change in state.get("settings_changes", []) or []:
        name = change.get("setting", "")
        before = change.get("before")
        try:
            restore_setting(w, name, before)
            results.append(Result("setting", name, name, "restore", "restored", f"before={before}"))
        except Exception as exc:
            results.append(Result("setting", name, name, "restore", "failed",
                                  f"{type(exc).__name__}: {str(exc)[:200]} (restore manually to {before})"))


def restore_setting(w, name: str, before: Any) -> None:
    """Restore one recorded setting to its `before` value (embedding settings: body shape not yet verified live)."""
    if name == "aibi_dashboard_embedding_access_policy":
        api.call(w, "PATCH", "/api/2.0/settings/types/aibi_dash_embed_ws_acc_policy/names/default",
                 body={"setting": {"name": "default", "aibi_dashboard_embedding_access_policy": before}})
        return
    if name == "aibi_dashboard_embedding_approved_domains":
        api.call(w, "PATCH", "/api/2.0/settings/types/aibi_dash_embed_ws_apprvd_domains/names/default",
                 body={"setting": {"name": "default", "aibi_dashboard_embedding_approved_domains": before}})
        return
    if isinstance(before, bool):
        # flat body with the recorded value (verified live: false and true both restore)
        api.call(w, "PATCH", f"/api/2.1/settings/{name}", body={"name": name, "boolean_val": {"value": before}})
        return
    raise RuntimeError(f"no restore rule for setting {name!r}")


def run(
    w,
    cfg,
    *,
    confirm: str | None = None,
    dry_run: bool = True,
    state: dict | None = None,
    include_bundle_root: bool = True,
    wait_s: float = 0.0,
) -> dict:
    """Plan, (optionally) execute, then re-discover and report leftovers. Returns a summary dict.

    dry_run=True (default) only plans. A real run requires confirm == CONFIRM_PHRASE.
    """
    if not dry_run and confirm != CONFIRM_PHRASE:
        raise PermissionError(f"real teardown requires confirm={CONFIRM_PHRASE!r}")
    st = state if state is not None else state_mod.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    me = api.current_user(w)
    disc = discover(w, cfg, st, me=me, include_bundle_root=include_bundle_root)
    planned = plan(disc)
    summary: dict[str, Any] = {
        "demo_id": cfg.demo_id, "catalog": cfg.catalog, "schema": cfg.schema, "dry_run": dry_run,
        "planned": [r.as_row() for r in planned], "errors": list(disc.errors),
        "settings": [c.get("setting") for c in st.get("settings_changes", []) or []],
        "results": [], "leftovers": [], "remaining_kept": [],
    }
    if dry_run:
        summary["results"] = [r.as_row() for r in planned]
        return summary

    results: list[Result] = []
    folders = {"dash_paths": {_norm_path(t.meta.get("path")) for t in disc.eligible
                              if t.kind == "dashboard" and t.meta.get("path")}}
    for kind in ORDER:
        for t in disc.by_kind(kind):
            try:
                _execute_one(w, cfg, st, t, folders, results)
            except Exception as exc:
                if _is_not_found(exc):
                    results.append(Result(kind, t.name, t.key, "delete", "gone", "already deleted"))
                else:
                    results.append(Result(kind, t.name, t.key, "delete", "failed",
                                          f"{type(exc).__name__}: {str(exc)[:300]}"))
    _restore_settings(w, st, results)
    if wait_s:
        import time

        time.sleep(wait_s)
    after = discover(w, cfg, st, me=me, include_bundle_root=include_bundle_root)
    leftovers = [t for t in after.eligible]
    summary["results"] = [r.as_row() for r in results]
    summary["deleted"] = sum(1 for r in results if r.status in ("deleted", "gone", "restored"))
    summary["failed"] = [r.as_row() for r in results if r.status == "failed"]
    summary["leftovers"] = [dc.asdict(t) for t in leftovers]
    summary["remaining_kept"] = [dc.asdict(t) for t in after.kept]
    summary["discovery_errors_after"] = list(after.errors)
    summary["clean"] = not leftovers and not summary["failed"]
    return summary


def format_table(rows: list[dict]) -> str:
    if not rows:
        return "(nothing)"
    cols = ["kind", "name", "action", "status", "detail"]
    width = {c: max(len(c), *(len(str(r.get(c, ""))[:70]) for r in rows)) for c in cols}
    lines = [" | ".join(c.ljust(width[c]) for c in cols)]
    lines.append("-+-".join("-" * width[c] for c in cols))
    for r in rows:
        lines.append(" | ".join(str(r.get(c, ""))[:70].ljust(width[c]) for c in cols))
    return "\n".join(lines)


__all__ = [
    "CONFIRM_PHRASE", "Discovery", "Result", "Target", "delete_registry_entry", "discover", "format_table",
    "is_eligible", "plan", "restore_setting", "run",
]
