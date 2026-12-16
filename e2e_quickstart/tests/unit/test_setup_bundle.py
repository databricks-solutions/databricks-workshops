"""The deploy-time setup run and the bundle's Genie Agent (decision 9, option B; the dbsql_workshop pattern).

The deploy runs `jobs.setup` through `job_runs.setup_run` and waits for it; the Genie Agent (`genie_spaces`) is created
after it, because Genie refuses tables that don't exist. These checks need no workspace.
"""

import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

import yaml

from launchpad import genie, naming, provision
from launchpad.config import LaunchpadConfig
from launchpad.datagen import core

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "resources"
REF = re.compile(r"\$\{resources\.(\w+)\.([\w-]+)\.")


def _resources() -> dict:
    out: dict = {}
    for f in sorted(RES.glob("*.yml")):
        for rtype, items in ((yaml.safe_load(f.read_text()) or {}).get("resources") or {}).items():
            out.setdefault(rtype, {}).update(items or {})
    return out


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _deps(res: dict) -> dict[str, set[str]]:
    """resource -> resources it waits for (field references and lifecycle.depends_on)."""
    graph: dict[str, set[str]] = {}
    for rtype, items in res.items():
        for key, body in items.items():
            node = f"{rtype}.{key}"
            deps = {f"{t}.{k}" for s in _strings(body) for t, k in REF.findall(s)}
            deps |= {d["resource"] for d in ((body or {}).get("lifecycle") or {}).get("depends_on", []) or []}
            graph[node] = deps - {node}
    return graph


def test_genie_resource_matches_its_generator():
    spec = importlib.util.spec_from_file_location("build_genie_resource", REPO / "scripts" / "build_genie_resource.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (RES / "genie.yml").read_text() == mod.render(), "resources/genie.yml is stale: run scripts/build_genie_resource.py"


def test_genie_agent_waits_for_the_setup_run_and_uses_bundle_references():
    res = _resources()
    g = res["genie_spaces"][naming.GENIE_RESOURCE_KEY]
    assert {"resource": "job_runs.setup_run"} in g["lifecycle"]["depends_on"]
    assert g["title"] == naming.GENIE_SPACE_BASE_TITLE  # presets.name_prefix adds "[e2e_quickstart] "
    assert g["warehouse_id"] == "${resources.sql_warehouses.sql.id}"
    # same folder as the dashboards (written out: the CLI prefixes /Workspace to a referenced genie parent_path)
    assert g["parent_path"] == res["dashboards"]["executive_dashboard"]["parent_path"]
    ids = [t["identifier"] for t in g["serialized_space"]["data_sources"]["tables"]]
    assert ids and all(i.startswith("${var.catalog}.${resources.schemas.launchpad.name}.") for i in ids)
    assert "{catalog}" not in json.dumps(g) and "{schema}" not in json.dumps(g)


def test_setup_run_runs_the_setup_job_and_its_triggers_match_files():
    run = _resources()["job_runs"]["setup_run"]
    assert run["job_id"] == "${resources.jobs.setup.id}"
    triggers = run["lifecycle"]["triggers"]
    for trig in triggers:
        if "on_file_change" not in trig:
            continue
        pattern = trig["on_file_change"]
        assert "**" not in pattern  # the CLI only supports a single-level *
        assert list(RES.glob(pattern)), f"trigger {pattern} matches no file"
    # a new catalog re-runs the setup, so the Genie Agent never points at tables that don't exist there yet
    assert {"on_value_change": "${var.catalog}"} in triggers


def test_setup_job_builds_today_then_the_tables_then_the_metric_view():
    job = _resources()["jobs"]["setup"]
    assert job["name"] == "launchpad-00-setup" and naming.JOB_SETUP == naming.deployed(job["name"])
    tasks = {t["task_key"]: t for t in job["tasks"]}
    order = ["preflight", "bootstrap", "generate_today", "pipeline_update", "metric_view"]
    assert list(tasks) == order
    for prev, cur in zip(order, order[1:]):
        assert tasks[cur]["depends_on"] == [{"task_key": prev}]
    assert tasks["preflight"]["notebook_task"]["base_parameters"]["fix"] == "true"
    assert tasks["generate_today"]["notebook_task"]["base_parameters"]["mode"] == "increment"
    assert not tasks["pipeline_update"]["pipeline_task"].get("full_refresh")
    assert job["tags"]["launchpad_module"] in naming.MODULES


def test_no_dependency_cycle_and_the_setup_job_never_waits_for_the_genie_agent():
    graph = _deps(_resources())
    seen, stack = set(), set()

    def visit(n, path):
        assert n not in stack, f"dependency cycle: {' -> '.join(path + [n])}"
        if n in seen:
            return
        stack.add(n)
        for d in graph.get(n, ()):
            visit(d, path + [n])
        stack.discard(n)
        seen.add(n)

    for node in graph:
        visit(node, [])

    def upstream(n, acc=None):
        acc = set() if acc is None else acc
        for d in graph.get(n, ()):
            if d not in acc:
                acc.add(d)
                upstream(d, acc)
        return acc

    setup_needs = upstream("job_runs.setup_run")
    assert f"genie_spaces.{naming.GENIE_RESOURCE_KEY}" not in setup_needs
    assert "jobs.launch" not in setup_needs  # the launch job waits for the Genie Agent
    assert "job_runs.setup_run" in upstream("jobs.launch")


def test_launch_records_the_bundle_genie_agent():
    launch = _resources()["jobs"]["launch"]
    tasks = {t["task_key"]: t for t in launch["tasks"]}
    for key in ("bootstrap", "provision"):
        params = tasks[key]["notebook_task"]["base_parameters"]
        assert params["genie_space_id"] == f"${{resources.genie_spaces.{naming.GENIE_RESOURCE_KEY}.id}}"
        assert params["setup_job_id"] == "${resources.jobs.setup.id}"


def test_every_genie_table_is_built_by_the_setup_run():
    """Genie refuses tables that don't exist: each one must come from the pipeline or the metric view."""
    built = set()
    for f in (REPO / "src" / "pipeline").glob("*.sql"):
        built |= set(re.findall(r"CREATE OR REFRESH (?:STREAMING TABLE|MATERIALIZED VIEW)\s+(\w+)", f.read_text()))
    built |= set(re.findall(r"CREATE OR REPLACE VIEW \{catalog\}\.\{schema\}\.(\w+)",
                            (REPO / "src/sql/metric_views/mv_lakeshore_sales.sql").read_text()))
    definition = json.loads((REPO / "src/genie/lakeshore_analyst.json").read_text())
    tables = {i.rsplit(".", 1)[-1] for i in genie.table_identifiers(definition, "c", "s")}
    assert tables and tables <= built, f"not built at deploy: {sorted(tables - built)}"


def test_setup_day_and_launch_history_never_overlap():
    today = dt.date(2026, 12, 15)
    setup_days = core.emit_days("increment", today, 90)
    history = core.emit_days("history", today, 90)
    assert setup_days == [today] and today not in history and history[-1] == today - dt.timedelta(days=1)
    # a launch that starts after midnight UTC: yesterday's setup day already has data, so the history skips it
    later = today + dt.timedelta(days=1)
    assert core.days_to_entity_skip({today.isoformat()}, core.emit_days("history", later, 90), force=False)[-1] \
        == today - dt.timedelta(days=1)


class _W:
    class config:
        host = "https://example.cloud.databricks.com"


def test_populate_state_takes_the_genie_id_and_ignores_unresolved_references(monkeypatch):
    monkeypatch.setattr(provision.api, "current_user", lambda w: "user@example.com")
    monkeypatch.setattr(provision.api, "workspace_id", lambda w: "1")
    monkeypatch.setattr(provision, "app_section", lambda w, name: {"name": name})
    monkeypatch.setattr(provision, "lakebase_section", lambda w, cfg: {"project": cfg.lakebase_project})
    looked_up = []
    monkeypatch.setattr(provision, "jobs_section", lambda w: looked_up.append(1) or {"launch": 5})
    monkeypatch.setattr(provision, "dashboards_section", lambda w, user: {})
    ids = {f"{k}_job_id": str(i) for i, k in enumerate(naming.JOB_KEYS.values(), start=1)}
    cfg = LaunchpadConfig(catalog="my_catalog", extra={**ids, "genie_space_id": "g-1"})
    s = provision.populate_state(_W(), cfg, {})
    assert s["resources"]["genie_space_id"] == "g-1"
    assert s["resources"]["jobs"] == {k: i for i, k in enumerate(naming.JOB_KEYS.values(), start=1)}
    assert not looked_up  # every job id was passed: no name lookups
    # the setup job can't pass the launch job's id or the Genie Agent's: the launch is looked up, the id isn't set
    cfg = LaunchpadConfig(catalog="my_catalog",
                          extra={"setup_job_id": "9", "genie_space_id": "${resources.genie_spaces.x.id}"})
    s = provision.populate_state(_W(), cfg, {})
    assert "genie_space_id" not in s["resources"] and s["resources"]["jobs"] == {"launch": 5, "setup": 9}


def test_record_genie_space_uses_the_parameter_else_the_title_in_the_ui_folder(monkeypatch):
    import pytest

    monkeypatch.setattr(provision.api, "current_user", lambda w: "user@example.com")
    monkeypatch.setattr(provision.api, "get_or_none", lambda w, path, query=None: {"space_id": path.rsplit("/", 1)[-1]})
    searched = []

    def find(w, title, parent_path=None):
        searched.append((title, parent_path))
        return {"space_id": "g-found"}

    monkeypatch.setattr(provision.genie, "find_space_by_title", find)
    s = {}
    assert provision.record_genie_space(None, LaunchpadConfig(catalog="c", extra={"genie_space_id": "g-param"}), s) \
        == "g-param" and not searched
    assert s["resources"]["genie_space_id"] == "g-param"
    assert provision.record_genie_space(None, LaunchpadConfig(catalog="c"), {}) == "g-found"
    assert searched == [(naming.GENIE_SPACE_TITLE, "/Workspace/Users/user@example.com/e2e_quickstart")]
    monkeypatch.setattr(provision.genie, "find_space_by_title", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="created by `bundle deploy`"):
        provision.record_genie_space(None, LaunchpadConfig(catalog="c"), {})
