"""Teardown: the planner never selects non-Launchpad resources. Fake workspace, no network."""

import re
from types import SimpleNamespace as NS

import pytest

from launchpad import teardown
from launchpad.config import LaunchpadConfig

ME = "user@example.com"
UI = f"/Workspace/Users/{ME}/e2e_quickstart"
DEMO = "lpdev-td"


class FakeError(Exception):
    def __init__(self, msg, status=404):
        super().__init__(msg)
        self.status = status


class Store:
    """In-memory workspace. Every destructive call is recorded and removes the object."""

    def __init__(self):
        self.jobs = {}        # job_id -> NS(settings=NS(name, tags))
        self.apps = {}        # name -> NS(name)
        self.warehouses = {}  # id -> NS(id, name, tags)
        self.pipelines = {}   # id -> NS(pipeline_id, name, tags)
        self.serving = {}     # name -> NS(name, tags)
        self.vs = {}          # name -> NS(name, custom_tags)
        self.lakeview = {}    # id -> dict(dashboard_id, display_name, path)
        self.alerts = {}      # id -> dict(id, display_name, parent_path)
        self.genie = {}       # id -> dict(space_id, title)
        self.projects = {}    # id -> dict(project_id)
        self.folders = {}     # path -> [child paths]
        self.skill_dirs = set()
        self.schemas = set()
        self.tables = set()
        self.catalogs = set()
        self.destinations = {}  # id -> NS(id, display_name)
        self.calls = []

    def _rec(self, *a):
        self.calls.append(a)


class _Ns:
    def __init__(self, store):
        self.s = store


class FakeWS:
    def __init__(self, store: Store):
        self.s = store
        self.current_user = NS(me=lambda: NS(user_name=ME))
        self.apps = _Apps(store)
        self.jobs = _Jobs(store)
        self.pipelines = _Pipelines(store)
        self.warehouses = _Warehouses(store)
        self.serving_endpoints = _Serving(store)
        self.vector_search_endpoints = _VS(store)
        self.vector_search_indexes = _VSIndexes(store)
        self.notification_destinations = _Dest(store)
        self.workspace = _Workspace(store)
        self.catalogs = _Catalogs(store)
        self.schemas = _Schemas(store)
        self.tables = _Tables(store)
        self.lakeview = _Lakeview(store)
        self.alerts_v2 = _Alerts(store)
        self.api_client = _REST(store)


class _Apps(_Ns):
    def list(self):
        return [NS(name=n) for n in list(self.s.apps)]

    def delete(self, name):
        self.s._rec("app.delete", name)
        self.s.apps.pop(name, None)

    def stop(self, name):
        self.s._rec("app.stop", name)

    def get(self, name):  # mirrors the SDK: compute_status.state, NotFound once deleted
        if name not in self.s.apps:
            raise RuntimeError(f"App {name} does not exist (404 RESOURCE_DOES_NOT_EXIST)")
        return NS(name=name, compute_status=NS(state=NS(value="STOPPED")))


class _Jobs(_Ns):
    def list(self, limit=None):
        return [NS(job_id=k, settings=v.settings) for k, v in list(self.s.jobs.items())]

    def cancel_all_runs(self, job_id):
        self.s._rec("job.cancel_runs", job_id)

    def delete(self, job_id):
        self.s._rec("job.delete", job_id)
        self.s.jobs.pop(job_id, None)


class _Pipelines(_Ns):
    def list_pipelines(self, max_results=None):
        return [NS(pipeline_id=k, name=v.name) for k, v in list(self.s.pipelines.items())]

    def get(self, pid):
        return NS(spec=NS(tags=self.s.pipelines[pid].tags))

    def stop(self, pid):
        self.s._rec("pipeline.stop", pid)

    def delete(self, pid):
        self.s._rec("pipeline.delete", pid)
        self.s.pipelines.pop(pid, None)


class _Warehouses(_Ns):
    def list(self):
        out = []
        for v in list(self.s.warehouses.values()):
            out.append(NS(id=v.id, name=v.name, tags=NS(as_dict=lambda t=v.tags: dict(t))))
        return out

    def delete(self, wid):
        self.s._rec("warehouse.delete", wid)
        self.s.warehouses.pop(wid, None)


class _Serving(_Ns):
    def list(self):
        return [NS(name=v.name, tags=[NS(key=k, value=val) for k, val in v.tags.items()])
                for v in list(self.s.serving.values())]

    def delete(self, name):
        if name not in self.s.serving:
            raise FakeError("not found")
        self.s._rec("serving.delete", name)
        self.s.serving.pop(name, None)


class _VS(_Ns):
    def list_endpoints(self):
        return [NS(name=v.name, custom_tags=[NS(key=k, value=val) for k, val in v.custom_tags.items()])
                for v in list(self.s.vs.values())]

    def delete_endpoint(self, endpoint_name):
        self.s._rec("vs.delete", endpoint_name)
        self.s.vs.pop(endpoint_name, None)


class _VSIndexes(_Ns):
    def list_indexes(self, endpoint_name):
        return []

    def delete_index(self, index_name):
        self.s._rec("vs.index.delete", index_name)


class _Dest(_Ns):
    def list(self):
        return list(self.s.destinations.values())

    def delete(self, did):
        self.s._rec("destination.delete", did)
        self.s.destinations.pop(did, None)


class _Workspace(_Ns):
    def list(self, path):
        if path in self.s.folders:
            return [NS(path=c) for c in self.s.folders[path]]
        raise FakeError(f"{path} does not exist")

    def get_status(self, path):
        if path in self.s.folders:
            return NS(path=path)
        raise FakeError(f"{path} does not exist")

    def delete(self, path, recursive=False):
        self.s._rec("workspace.delete", path, recursive)
        self.s.folders.pop(path, None)
        self.s.skill_dirs.discard(path)
        for children in self.s.folders.values():
            if path in children:
                children.remove(path)


class _Catalogs(_Ns):
    def get(self, name):
        if name not in self.s.catalogs:
            raise FakeError("not found")
        return NS(name=name)

    def delete(self, name, force=None):
        self.s._rec("catalog.delete", name)
        self.s.catalogs.discard(name)


class _Schemas(_Ns):
    def get(self, full):
        if full not in self.s.schemas:
            raise FakeError("not found")
        return NS(full_name=full)


class _Tables(_Ns):
    def get(self, full):
        if full not in self.s.tables:
            raise FakeError("not found")
        return NS(full_name=full)

    def delete(self, full):
        self.s._rec("table.delete", full)
        self.s.tables.discard(full)


class _Lakeview(_Ns):
    def trash(self, dashboard_id):
        self.s._rec("lakeview.trash", dashboard_id)
        self.s.lakeview.pop(dashboard_id, None)


class _Alerts(_Ns):
    def trash_alert(self, id):
        self.s._rec("alert.trash", id)
        self.s.alerts.pop(id, None)


class _REST:
    """Serves the REST routes teardown uses (lakeview/alerts/genie/postgres + deletes)."""

    def __init__(self, store):
        self.s = store

    def do(self, method, path, query=None, body=None):
        s = self.s
        if method == "GET" and path == "/api/2.0/lakeview/dashboards":
            return {"dashboards": [{"dashboard_id": k, "display_name": v["display_name"]}
                                   for k, v in s.lakeview.items()]}
        if method == "GET" and path.startswith("/api/2.0/lakeview/dashboards/"):
            did = path.rsplit("/", 1)[-1]
            if did not in s.lakeview:
                raise FakeError("not found")
            return dict(s.lakeview[did], dashboard_id=did)
        if method == "GET" and path == "/api/2.0/alerts":
            return {"alerts": [{"id": k, "display_name": v["display_name"]} for k, v in s.alerts.items()]}
        if method == "GET" and path.startswith("/api/2.0/alerts/"):
            aid = path.rsplit("/", 1)[-1]
            return dict(s.alerts[aid])
        if method == "GET" and path == "/api/2.0/genie/spaces":
            return {"spaces": [{"space_id": k, "title": v["title"],
                                **({"parent_path": v["parent_path"]} if v.get("parent_path") else {})}
                               for k, v in s.genie.items()]}
        if method == "GET" and path == "/api/2.0/postgres/projects":
            return {"projects": [{"project_id": k} for k in s.projects]}
        if method == "DELETE" and path.startswith("/api/2.0/postgres/synced_tables/"):
            raise FakeError("synced table not found")
        if method == "DELETE" and path.startswith("/api/2.0/genie/spaces/"):
            sid = path.rsplit("/", 1)[-1]
            s._rec("genie.delete", sid)
            s.genie.pop(sid, None)
            return {}
        if method == "DELETE" and path.startswith("/api/2.0/postgres/projects/"):
            pid = path.rsplit("/", 1)[-1]
            s._rec("lakebase.purge", pid, (query or {}).get("purge"))
            s.projects.pop(pid, None)
            return {}
        if method == "POST" and path == "/api/2.0/sql/statements":
            stmt = body["statement"]
            s._rec("sql", stmt)
            m = re.match(r"DROP SCHEMA IF EXISTS `([^`]+)`\.`([^`]+)` CASCADE$", stmt)
            if m:
                s.schemas.discard(f"{m.group(1)}.{m.group(2)}")
            m = re.match(r"DROP CATALOG IF EXISTS `([^`]+)` CASCADE$", stmt)
            if m:
                s.catalogs.discard(m.group(1))
            m = re.match(r"DROP VIEW IF EXISTS `([^`]+)`\.`([^`]+)`\.`([^`]+)`$", stmt)
            if m:
                s.tables.discard(f"{m.group(1)}.{m.group(2)}.{m.group(3)}")
            return {"statement_id": "x", "status": {"state": "SUCCEEDED"}}
        raise AssertionError(f"unexpected REST call {method} {path}")


def _cfg():
    return LaunchpadConfig(catalog="my_catalog", schema="lpdev_td", demo_id=DEMO,
                           sql_warehouse_id="sqlwh-td")


def _state():
    return {
        "demo_id": DEMO, "catalog": "my_catalog", "schema": "lpdev_td",
        "workspace_id": "1234567890123456",
        "resources": {"sql_warehouse_id": "wh-td-sql", "rt_warehouse_id": "wh-td-rt",
                      "jobs": {"launch": 0, "daily": 101}, "dashboards": {"finops": "dash-owned"},
                      "app": {"name": "launchpad-ops"}, "lakebase": {"project": "launchpad-td-db"}},
        "registry": [
            {"type": "skill", "id": "launchpad-td-test", "name": "launchpad-td-test"},
            {"type": "synced_table", "id": "my_catalog.lpdev_td.gold_customer_360", "name": "x"},
            {"type": "catalog", "id": "scratch_cat", "name": "scratch_cat", "created_by": "launch",
             "created_by_demo": True},
            {"type": "metric_view", "id": "my_catalog.lpdev_td.mv_td", "name": "mv_td"},
            {"type": "serving_endpoint", "id": "launchpad-td-gone-ep", "name": "Launchpad endpoint (gone)", "optional": True},
            {"type": "mystery_thing", "id": "m1", "name": "unknown"},
        ],
        "settings_changes": [],
    }


def _populated_store() -> Store:
    s = Store()
    # ---- OWNED (must be eligible)
    s.jobs[101] = NS(settings=NS(name="launchpad-02-daily", tags={"launchpad": DEMO}))
    s.jobs[102] = NS(settings=NS(name="launchpad-zz-td-test", tags={"launchpad": DEMO}))         # tag only
    s.warehouses["wh-td-sql"] = NS(id="wh-td-sql", name="Launchpad Serverless SQL", tags={"launchpad": DEMO})
    s.warehouses["wh-td-rt"] = NS(id="wh-td-rt", name="Launchpad Lakehouse RT", tags={})   # state only
    s.apps["launchpad-ops"] = NS(name="launchpad-ops")
    s.lakeview["dash-owned"] = {"display_name": "Launchpad · FinOps & Spend", "path": f"{UI}/finops.lvdash.json"}
    s.lakeview["dash-td"] = {"display_name": "Launchpad · TD Test", "path": f"{UI}/td.lvdash.json"}
    s.alerts["al-td"] = {"id": "al-td", "display_name": "Launchpad · TD Test", "parent_path": UI}
    s.folders[UI] = [f"{UI}/td.lvdash.json"]
    s.skill_dirs.add(f"/Workspace/Users/{ME}/.assistant/skills/launchpad-td-test")
    s.folders[f"/Workspace/Users/{ME}/.assistant/skills"] = [
        f"/Workspace/Users/{ME}/.assistant/skills/launchpad-td-test",
    ]
    s.serving["launchpad-opt-ep"] = NS(name="launchpad-opt-ep", tags={"launchpad": DEMO})
    s.vs["launchpad-vs-td"] = NS(name="launchpad-vs-td", custom_tags={"launchpad": DEMO})
    s.projects["launchpad-td-db"] = {"project_id": "launchpad-td-db"}
    s.schemas.add("my_catalog.lpdev_td")
    s.tables.add("my_catalog.lpdev_td.gold_customer_360")
    s.catalogs.add("scratch_cat")
    s.tables.add("my_catalog.lpdev_td.mv_td")
    s.destinations["d1"] = NS(id="d1", display_name="Launchpad · Alerts")
    s.genie["g-td"] = {"space_id": "g-td", "title": "Launchpad · Lakeshore Analyst"}
    # ---- DECOYS (must never be selected)
    s.jobs[201] = NS(settings=NS(name="launchpad-zz-similar", tags={}))                          # name only
    s.jobs[202] = NS(settings=NS(name="launchpad-other-demo", tags={"launchpad": "lpdev"}))       # other demo
    s.jobs[203] = NS(settings=NS(name="Nightly ETL", tags={"launchpad": DEMO}))                   # tag but no name
    s.warehouses["wh-xl"] = NS(id="wh-xl", name="XL - Serverless SQL", tags={})
    s.warehouses["wh-dev"] = NS(id="wh-dev", name="lpdev-sql", tags={"launchpad": "lpdev"})
    s.warehouses["wh-decoy"] = NS(id="wh-decoy", name="Launchpad Serverless SQL", tags={"launchpad": "lpdev"})
    s.apps["launchpad-other"] = NS(name="launchpad-other")                                       # not in state
    s.apps["cart-rescue"] = NS(name="cart-rescue")
    s.lakeview["dash-decoy-outside"] = {"display_name": "Launchpad · Decoy outside",
                                        "path": f"/Workspace/Users/{ME}/decoys/x.lvdash.json"}
    s.lakeview["dash-other-name"] = {"display_name": "Sales overview", "path": f"{UI}/sales.lvdash.json"}
    s.alerts["al-decoy"] = {"id": "al-decoy", "display_name": "Launchpad · Decoy alert",
                            "parent_path": f"/Workspace/Users/{ME}/decoys"}
    s.serving["cart-rescue-policy"] = NS(name="cart-rescue-policy", tags={})
    s.serving["launchpad-tagged-other"] = NS(name="launchpad-tagged-other", tags={"launchpad": "lpdev"})
    s.vs["cart-rescue-vs"] = NS(name="cart-rescue-vs", custom_tags={})
    s.projects["lpdev-db"] = {"project_id": "lpdev-db"}          # dev project, not in state
    s.projects["cart-rescue-db"] = {"project_id": "cart-rescue-db"}
    s.genie["g-decoy"] = {"space_id": "g-decoy", "title": "Launchpad · Decoy space"}
    s.destinations["d2"] = NS(id="d2", display_name="Slack alerts")
    s.skill_dirs.add(f"/Workspace/Users/{ME}/.assistant/skills/launchpad-decoy-skill")
    s.folders[f"/Workspace/Users/{ME}/.assistant/skills"].append(
        f"/Workspace/Users/{ME}/.assistant/skills/launchpad-decoy-skill")
    s.schemas.add("my_catalog.launchpad")   # another schema, not this demo's
    s.catalogs.add("my_catalog")            # the user's real catalog
    s.catalogs.add("other_team_catalog")
    return s


def _ws(store):
    return FakeWS(store)


def _ids(items):
    return {(t.kind, t.key) for t in items}


def test_eligibility_truth_table():
    # name convention is always required
    assert teardown.is_eligible(False, True, True, True) is False
    assert teardown.is_eligible(True, False, False, False) is False
    assert teardown.is_eligible(True, True, False, False) is True
    assert teardown.is_eligible(True, False, True, False) is True
    assert teardown.is_eligible(True, False, False, True) is True


def test_discovery_selects_only_owned_objects():
    store = _populated_store()
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    eligible = _ids(disc.eligible)
    assert ("job", "101") in eligible            # state job
    assert ("job", "102") in eligible            # tag + name
    assert ("warehouse", "wh-td-sql") in eligible
    assert ("warehouse", "wh-td-rt") in eligible  # in state
    assert ("app", "launchpad-ops") in eligible
    assert ("dashboard", "dash-owned") in eligible
    assert ("dashboard", "dash-td") in eligible   # in our folder
    assert ("alert", "al-td") in eligible
    assert ("serving_endpoint", "launchpad-opt-ep") in eligible
    assert ("vector_search_endpoint", "launchpad-vs-td") in eligible
    assert ("lakebase_project", "launchpad-td-db") in eligible
    assert ("schema", "my_catalog.lpdev_td") in eligible
    assert ("ui_folder", UI) in eligible
    assert ("catalog", "scratch_cat") in eligible
    assert ("synced_table", "my_catalog.lpdev_td.gold_customer_360") in eligible
    assert ("skill_folder", f"/Workspace/Users/{ME}/.assistant/skills/launchpad-td-test") in eligible


def test_decoys_are_never_eligible():
    store = _populated_store()
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    eligible = _ids(disc.eligible)
    forbidden = {
        ("job", "201"), ("job", "202"), ("job", "203"),
        ("warehouse", "wh-xl"), ("warehouse", "wh-dev"), ("warehouse", "wh-decoy"),
        ("app", "launchpad-other"), ("app", "cart-rescue"),
        ("dashboard", "dash-decoy-outside"), ("dashboard", "dash-other-name"),
        ("alert", "al-decoy"),
        ("serving_endpoint", "cart-rescue-policy"), ("serving_endpoint", "launchpad-tagged-other"),
        ("vector_search_endpoint", "cart-rescue-vs"),
        ("lakebase_project", "lpdev-db"), ("lakebase_project", "cart-rescue-db"),
        ("genie_space", "g-decoy"), ("notification_destination", "d2"),
        ("skill_folder", f"/Workspace/Users/{ME}/.assistant/skills/launchpad-decoy-skill"),
        ("schema", "my_catalog.launchpad"),
        ("catalog", "my_catalog"), ("catalog", "other_team_catalog"),
    }
    assert not (forbidden & eligible), forbidden & eligible


def test_name_matches_without_ownership_are_reported_as_kept():
    store = _populated_store()
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    kept = {(t.kind, t.key) for t in disc.kept}
    assert ("app", "launchpad-other") in kept
    assert ("warehouse", "wh-decoy") in kept
    assert ("dashboard", "dash-decoy-outside") in kept
    assert ("alert", "al-decoy") in kept
    assert ("job", "202") in kept        # name matches, another demo's tag: kept, never deleted
    assert ("job", "203") not in kept    # our tag but a non-Launchpad name: not even considered


def test_genie_space_eligible_only_when_in_state():
    store = _populated_store()
    st = _state()
    st["resources"]["genie_space_id"] = "g-td"
    disc = teardown.discover(_ws(store), _cfg(), st, me=ME)
    assert ("genie_space", "g-td") in _ids(disc.eligible)
    assert ("genie_space", "g-decoy") not in _ids(disc.eligible)


def test_bundle_genie_space_in_the_ui_folder_is_eligible_without_state():
    """The Genie Agent is a bundle resource: a deploy whose launch never ran has no genie_space_id in the state, but
    the space sits in the workshop's UI folder. A same-named space elsewhere stays kept."""
    store = _populated_store()
    store.genie["g-bundle"] = {"space_id": "g-bundle", "title": "[e2e_quickstart] Launchpad · Lakeshore Analyst",
                               "parent_path": f"/Workspace/Users/{ME}/e2e_quickstart"}
    store.genie["g-elsewhere"] = {"space_id": "g-elsewhere", "title": "[e2e_quickstart] Launchpad · Lakeshore Analyst",
                                  "parent_path": f"/Workspace/Users/{ME}/other"}
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    assert ("genie_space", "g-bundle") in _ids(disc.eligible)
    assert ("genie_space", "g-elsewhere") not in _ids(disc.eligible)
    assert ("genie_space", "g-elsewhere") in {(t.kind, t.key) for t in disc.kept}


def test_catalog_without_creator_in_registry_is_never_deleted():
    store = _populated_store()
    st = _state()
    st["registry"].append({"type": "catalog", "id": "preexisting_cat", "name": "x", "created_by": "launch"})
    store.catalogs.add("preexisting_cat")
    disc = teardown.discover(_ws(store), _cfg(), st, me=ME)
    assert ("catalog", "preexisting_cat") not in _ids(disc.eligible)


def test_dry_run_is_default_and_makes_no_writes():
    store = _populated_store()
    summary = teardown.run(_ws(store), _cfg(), state=_state())
    assert summary["dry_run"] is True
    assert store.calls == []
    assert any(r["status"] == "planned" for r in summary["planned"])


def test_real_run_requires_confirmation_phrase():
    store = _populated_store()
    with pytest.raises(PermissionError):
        teardown.run(_ws(store), _cfg(), state=_state(), dry_run=False, confirm="yes")
    assert store.calls == []


def test_real_run_deletes_only_owned_objects_and_leaves_no_leftovers(monkeypatch):
    store = _populated_store()
    monkeypatch.setattr(teardown.api, "current_user", lambda w: ME)
    summary = teardown.run(_ws(store), _cfg(), state=_state(), dry_run=False, confirm=teardown.CONFIRM_PHRASE)
    touched = {str(a) for c in store.calls for a in c[1:]}
    decoys = {"cart-rescue", "launchpad-other", "wh-xl", "wh-dev", "wh-decoy", "lpdev-db", "cart-rescue-db",
              "other_team_catalog", "my_catalog", "g-decoy", "d2", "dash-decoy-outside", "al-decoy",
              "202", "201", "203", "launchpad-tagged-other", "cart-rescue-policy", "cart-rescue-vs",
              "my_catalog.launchpad", "scratch_cat_other"}
    assert not (decoys & touched), decoys & touched
    assert not any("decoy-skill" in str(a) for c in store.calls for a in c[1:])
    # owned resources are gone
    assert 101 not in store.jobs and 102 not in store.jobs
    assert "wh-td-sql" not in store.warehouses and "launchpad-ops" not in store.apps
    assert not summary["leftovers"], summary["leftovers"]
    assert summary["clean"] is True, summary["failed"]
    names = [c[0] for c in store.calls]
    # schema is dropped (needs a running warehouse) before the warehouses are deleted
    assert names.index("sql") < names.index("warehouse.delete")
    assert "my_catalog.lpdev_td" not in store.schemas


def test_unknown_registry_types_are_reported_and_never_deleted():
    store = _populated_store()
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    assert any("mystery_thing" in e for e in disc.errors)
    assert teardown.delete_registry_entry(_ws(store), {"type": "mystery_thing", "id": "m1"}).startswith("unsupported")
    assert not any(t.kind == "mystery_thing" for t in disc.eligible)


def test_registry_metric_view_and_catalog_follow_the_created_by_demo_rule():
    store = _populated_store()
    disc = teardown.discover(_ws(store), _cfg(), _state(), me=ME)
    eligible = _ids(disc.eligible)
    assert ("metric_view", "my_catalog.lpdev_td.mv_td") in eligible
    assert ("catalog", "scratch_cat") in eligible  # created_by_demo: true
    assert ("catalog", "preexisting_cat") not in eligible


def test_registry_optional_entries_only_for_optional_types():
    from launchpad.finops import guard

    st = _state()
    st["registry"].append({"type": "metric_view", "id": "x.y.z", "optional": True})
    assert [e["type"] for e in guard.optional_entries(st)] == ["serving_endpoint"]


def test_delete_registry_entry_maps_types():
    store = _populated_store()
    ws = _ws(store)
    assert teardown.delete_registry_entry(ws, {"type": "serving_endpoint", "id": "launchpad-opt-ep"}) == "deleted"
    assert teardown.delete_registry_entry(ws, {"type": "synced_table", "id": "my_catalog.lpdev_td.gold_customer_360"}) == "deleted"
    assert teardown.delete_registry_entry(ws, {"type": "serving_endpoint", "id": "gone-already"}) == "gone"
    assert teardown.delete_registry_entry(ws, {"type": "bogus", "id": "1"}).startswith("unsupported")


def test_format_table_has_headers():
    out = teardown.format_table([{"kind": "job", "name": "x", "action": "delete", "status": "planned", "detail": ""}])
    assert out.splitlines()[0].startswith("kind")



def test_schema_and_metric_view_drop_without_a_warehouse():
    """TEARDOWN deletes the warehouses too, so the schema and the metric view must not need one: they go through the
    Unity Catalog API (live test 2026-12-16: 'no SQL warehouse to run DROP SCHEMA' before this fix)."""
    from types import SimpleNamespace

    from launchpad import teardown

    calls = []
    w = SimpleNamespace(
        schemas=SimpleNamespace(delete=lambda full_name, force=None: calls.append(("schema", full_name, force))),
        tables=SimpleNamespace(delete=lambda full_name: calls.append(("table", full_name))),
    )
    teardown._delete_kind(w, "metric_view", "my_catalog.e2e_quickstart_launchpad.mv_lakeshore_sales")
    teardown._delete_kind(w, "schema", "my_catalog.e2e_quickstart_launchpad")
    assert calls == [("table", "my_catalog.e2e_quickstart_launchpad.mv_lakeshore_sales"),
                     ("schema", "my_catalog.e2e_quickstart_launchpad", True)]
