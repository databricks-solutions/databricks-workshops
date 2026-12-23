"""The Genie-first front door: launchpad.context (what every skill's Step 0 sees), the guided build's chapters
(task subsets of the launch job) and the daily job's gate. No workspace: a fake client stands in for the REST API
and the Files API."""

import io
import json
import re
from pathlib import Path

import pytest
import yaml

from launchpad import chapters, context, naming, state, verify

REPO = Path(__file__).resolve().parents[2]
JOBS = yaml.safe_load((REPO / "resources" / "jobs.yml").read_text())["resources"]["jobs"]


# ------------------------------------------------------------------------------------------- fake workspace
class _Resp:
    def __init__(self, raw: bytes):
        self.contents = io.BytesIO(raw)


class FakeFiles:
    def __init__(self, files: dict):
        self.files = files

    def download(self, path):
        if path not in self.files:
            raise RuntimeError(f"NOT_FOUND: {path} does not exist")
        return _Resp(self.files[path])

    def upload(self, path, data, overwrite=True):
        self.files[path] = data.read()


class FakeApi:
    def __init__(self, ws):
        self.ws = ws

    def do(self, method, path, query=None, body=None):
        return self.ws.handle(method, path, query or {}, body or {})


class FakeWS:
    """Just enough of WorkspaceClient: jobs list/get/run-now/runs, apps get, files, current user."""

    def __init__(self, job=None, state_doc=None, catalog="cat", schema=naming.DEFAULT_SCHEMA):
        self.config = type("C", (), {"host": "https://example.cloud.databricks.com/"})()
        self.current_user = type("U", (), {"me": lambda _self: type("M", (), {"user_name": "user@example.com"})()})()
        self.job = job
        self.state_path = f"/Volumes/{catalog}/{schema}/state/launchpad_state.json"
        self.files = FakeFiles({self.state_path: json.dumps(state_doc).encode()} if state_doc is not None else {})
        self.api_client = FakeApi(self)
        self.runs: dict[int, dict] = {}
        self.run_now_calls: list[dict] = []
        self.active: list[int] = []

    def handle(self, method, path, query, body):
        if path == "/api/2.2/jobs/list":
            return {"jobs": [self.job]} if self.job and query.get("name") == naming.JOB_LAUNCH else {}
        if path == "/api/2.2/jobs/get":
            return self.job
        if path == "/api/2.2/jobs/run-now":
            self.run_now_calls.append(body)
            rid = 100 + len(self.run_now_calls)
            self.runs[rid] = {"run_id": rid, "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
                              "tasks": [{"task_key": t, "state": {"result_state": "SUCCESS"}} for t in body.get("only", [])]}
            return {"run_id": rid}
        if path == "/api/2.2/jobs/runs/get":
            return self.runs[int(query["run_id"])]
        if path == "/api/2.2/jobs/runs/list":
            return {"runs": [{"run_id": r} for r in self.active]}
        if path.startswith("/api/2.0/apps/"):
            return {"url": "https://app.example"}
        raise AssertionError(f"unexpected call {method} {path}")

    def state(self) -> dict:
        return json.loads(self.files.files[self.state_path])


def launch_job(catalog="cat"):
    """The deployed launch job as jobs/list returns it: resolved parameter defaults and the bootstrap task's ids."""
    params = [{"name": "catalog", "default": catalog}, {"name": "schema", "default": naming.DEFAULT_SCHEMA},
              {"name": "demo_id", "default": naming.DEFAULT_DEMO_ID},
              {"name": "files_root", "default": "/Workspace/Users/u/.bundle/e2e_quickstart/dev/files"},
              {"name": "sql_warehouse_id", "default": "wh1"}, {"name": "rt_warehouse_id", "default": "wh2"},
              {"name": "pipeline_id", "default": "p1"}, {"name": "lakebase_project", "default": "e2e-quickstart-db"},
              {"name": "app_name", "default": "e2e-quickstart-ops"}, {"name": "budget_usd", "default": "1000"},
              {"name": "history_days", "default": "90"}]
    bootstrap = {"task_key": "bootstrap", "notebook_task": {"base_parameters": {
        "launch_job_id": "{{job.id}}", "setup_job_id": "11", "daily_job_id": "12", "warehouse_fit_job_id": "13",
        "genie_space_id": "g1", "executive_dashboard_id": "d1"}}}
    return {"job_id": 10, "created_time": 1, "settings": {"name": naming.JOB_LAUNCH, "parameters": params,
                                                         "tasks": [{"task_key": "preflight"}, bootstrap]}}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(state.time, "sleep", lambda s: None)


# ------------------------------------------------------------------------------------------- context
def test_context_when_nothing_is_deployed(capsys):
    ctx = context.show(FakeWS())
    assert set(ctx) == set(context.KEYS)
    assert ctx["deployed"] is False and ctx["launch_complete"] is False and ctx["catalog"] is None
    assert ctx["quickstart_root"] == str(REPO)            # from the module's own path: the Git folder
    assert "launchpad-start" in capsys.readouterr().out


def test_context_reads_the_launch_job_then_the_state_file():
    doc = {"resources": {"genie_space_id": "g2", "app": {"url": "https://app.state"}, "jobs": {"daily": "12"}},
           "chapters": {"1": {"status": "done"}, "2": {"status": "running"}}, "missions": {"M0": {"status": "pending"}}}
    ctx = context.find(FakeWS(job=launch_job(), state_doc=doc))
    assert ctx["deployed"] and ctx["catalog"] == "cat" and ctx["schema"] == naming.DEFAULT_SCHEMA
    assert ctx["launch_job_id"] == "10" and ctx["setup_job_id"] == "11" and ctx["fit_job_id"] == "13"
    assert ctx["genie_space_id"] == "g2"                  # the state file wins over the job's parameter
    assert ctx["app_url"] == "https://app.state" and ctx["user"] == "user@example.com"
    assert ctx["state_path"] == f"/Volumes/cat/{naming.DEFAULT_SCHEMA}/state/launchpad_state.json"
    assert ctx["chapters"] == {"1": "done", "2": "running"} and ctx["launch_complete"] is False
    assert "chapter 2 of 5" in context.next_step(ctx)


def test_context_before_the_launch_has_written_a_state_file():
    ctx = context.find(FakeWS(job=launch_job()))
    assert ctx["deployed"] and ctx["genie_space_id"] == "g1" and ctx["app_url"] == "https://app.example"
    assert ctx["chapters"] == {} and ctx["missions"] == {} and "chapter 1 of 5" in context.next_step(ctx)


def test_launch_complete_once_m0_passed_and_it_stays_complete():
    s = state.empty_state("c", "s")
    assert not state.launch_complete(s)
    verify.merge_mission_result(s, "M0", "done", "all pass", [])
    stamp = s["launch_complete_at"]
    assert stamp and state.launch_complete(s)
    verify.merge_mission_result(s, "M0", "failed", "app gone", [])   # M0 is a live check; the launch still happened
    assert s["launch_complete_at"] == stamp and state.launch_complete(s)
    assert state.launch_complete({"missions": {"M0": {"status": "done"}}})   # older deployments


# ------------------------------------------------------------------------------------------- chapters
def _deps(job: dict) -> dict[str, set[str]]:
    return {t["task_key"]: {d["task_key"] for d in t.get("depends_on") or []} for t in job["tasks"]}


def test_chapters_cover_every_launch_task_once():
    tasks = [t["task_key"] for t in JOBS["launch"]["tasks"]]
    assert sorted(chapters.ALL_TASKS) == sorted(tasks)
    assert len(chapters.ALL_TASKS) == len(set(chapters.ALL_TASKS))
    assert [c.n for c in chapters.CHAPTERS] == [1, 2, 3, 4, 5]


def test_each_chapters_upstream_tasks_are_in_it_or_an_earlier_chapter():
    deps = _deps(JOBS["launch"])
    chapter_of = {t: c.n for c in chapters.CHAPTERS for t in c.tasks}
    for c in chapters.CHAPTERS:
        for t in c.tasks:
            late = [d for d in deps[t] if chapter_of[d] > c.n]
            assert not late, f"chapter {c.n} task {t} depends on {late}, built in a later chapter"


def test_chapter_checks_and_explore_areas_exist():
    known = {c.id for m in ("M0", "C1", "C2") for c in verify.REGISTRY.get(m, [])}
    areas = {"01_ingestion", "02_pipelines", "03_jobs", "04_sql_warehousing", "05_lakehouse_rt", "06_dashboards",
             "07_genie_agent", "08_alerts", "09_lakebase", "10_apps", "11_ai", "12_governance", "13_finops",
             "14_your_own_data"}
    for c in chapters.CHAPTERS:
        assert set(c.checks) <= known, (c.n, set(c.checks) - known)
        assert set(c.explore) <= areas
        links = chapters.links("https://h", chapters.config_from_job(launch_job()), {}, 10, 101)
        assert all(chapters.tour(c, links))               # every {placeholder} in a tour has a link


def test_run_starts_the_chapters_task_subset_and_records_it(monkeypatch):
    ws = FakeWS(job=launch_job(), state_doc=state.empty_state("cat", naming.DEFAULT_SCHEMA))
    monkeypatch.setattr(chapters, "checkpoint", lambda w, cfg, n, s=None: [{"id": "x", "status": "pass", "detail": ""}])
    r = chapters.run(ws, 1)
    assert ws.run_now_calls == [{"job_id": 10, "only": ["preflight", "bootstrap", "generate_history"]}]
    assert r["status"] == "done" and r["run_url"] == "https://example.cloud.databricks.com/jobs/10/runs/101"
    assert ws.state()["chapters"]["1"]["status"] == "done"
    again = chapters.run(ws, 1)                           # idempotent: no second run
    assert again["note"] == "already done" and len(ws.run_now_calls) == 1


def test_chapters_run_in_order(monkeypatch):
    ws = FakeWS(job=launch_job(), state_doc=state.empty_state("cat", naming.DEFAULT_SCHEMA))
    monkeypatch.setattr(chapters, "checkpoint", lambda *a, **k: [])
    with pytest.raises(chapters.ChapterError, match="run chapter 1 first"):
        chapters.run(ws, 2)
    assert not ws.run_now_calls


def test_run_attaches_to_its_own_run_and_refuses_another(monkeypatch):
    doc = state.empty_state("cat", naming.DEFAULT_SCHEMA)
    state.set_chapter(doc, 1, "running", run_id=55)
    ws = FakeWS(job=launch_job(), state_doc=doc)
    ws.runs[55] = {"run_id": 55, "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}, "tasks": []}
    monkeypatch.setattr(chapters, "checkpoint", lambda *a, **k: [])
    ws.active = [55]
    assert chapters.run(ws, 1)["run_id"] == 55 and not ws.run_now_calls    # attached, didn't start another
    ws2 = FakeWS(job=launch_job(), state_doc=state.empty_state("cat", naming.DEFAULT_SCHEMA))
    ws2.active = [77]                                                         # e.g. the whole launch job running
    with pytest.raises(chapters.ChapterError, match="Another run of the launch job"):
        chapters.run(ws2, 1)


def test_a_failed_run_is_recorded_and_explained(monkeypatch):
    ws = FakeWS(job=launch_job(), state_doc=state.empty_state("cat", naming.DEFAULT_SCHEMA))
    orig = ws.handle

    def failing(method, path, query, body):
        out = orig(method, path, query, body)
        if path == "/api/2.2/jobs/run-now":
            ws.runs[out["run_id"]] = {"state": {"life_cycle_state": "TERMINATED", "result_state": "FAILED"},
                                      "tasks": [{"task_key": "generate_history", "state": {"result_state": "FAILED"}}]}
        return out

    ws.handle = failing
    with pytest.raises(chapters.ChapterError, match="Diagnose Error"):
        chapters.run(ws, 1)
    assert ws.state()["chapters"]["1"]["status"] == "failed"
    assert ws.state()["chapters"]["1"]["failed_tasks"] == ["generate_history (FAILED)"]


def test_after_the_whole_launch_job_every_chapter_is_built():
    doc = state.empty_state("cat", naming.DEFAULT_SCHEMA)
    doc["launch_complete_at"] = "2026-12-15T00:00:00+00:00"
    ws = FakeWS(job=launch_job(), state_doc=doc)
    for n in (1, 2, 3, 4, 5):
        assert chapters.run(ws, n)["note"] == "already built by the launch job"
    assert not ws.run_now_calls
    assert all(v["status"] == "done" for v in chapters.status(ws).values())


def test_start_here_has_one_cell_per_chapter():
    text = (REPO / "START_HERE.py").read_text()
    for c in chapters.CHAPTERS:
        assert f"# MAGIC ### Chapter {c.n} · {c.title}" in text
        assert re.search(rf"chapters\.run\(w, {c.n}, rerun=RERUN", text)
    assert text.index("### 4 · Deploy the bundle") < text.index("### Chapter 1 ·") < text.index("### Your Launch card")


# ------------------------------------------------------------------------------------------- the daily gate
def test_daily_job_skips_its_data_tasks_until_the_launch_is_complete():
    daily = JOBS["daily"]
    tasks = {t["task_key"]: t for t in daily["tasks"]}
    assert daily["tasks"][0]["task_key"] == "launch_gate"
    assert tasks["launch_gate"]["notebook_task"]["notebook_path"] == "../src/notebooks/ops/gate.py"
    for cond in ("launched", "alerts_ready"):
        c = tasks[cond]["condition_task"]
        assert c == {"op": "EQUAL_TO", "left": "{{tasks.launch_gate.values.launched}}", "right": "true"}
    # data tasks hang off the true branch (Excluded when false, and the exclusion cascades)
    for t in ("generate_increment", "lakebase_export"):
        assert {"task_key": "launched", "outcome": "true"} in tasks[t]["depends_on"]
    for t in ("alert_revenue_drop", "alert_sentiment_spike", "alert_data_quality"):
        assert {"task_key": "alerts_ready", "outcome": "true"} in tasks[t]["depends_on"]
    # the cost guard always runs: one dependency (the gate) is never excluded
    assert {"task_key": "launch_gate"} in tasks["cost_guard"]["depends_on"]
    assert tasks["cost_guard"]["run_if"] == "ALL_DONE"
    for t in ("alert_spend_50", "alert_spend_80", "alert_spend_100"):
        assert tasks[t]["depends_on"] == [{"task_key": "cost_guard"}]
    gate = (REPO / "src/notebooks/ops/gate.py").read_text()
    assert 'taskValues.set(key="launched"' in gate and "state.launch_complete(" in gate


def test_set_chapter_keeps_earlier_fields():
    s = state.empty_state("c", "s")
    state.set_chapter(s, 2, "running", run_id=5, started_at="t0")
    state.set_chapter(s, 2, "done", finished_at="t1")
    rec = s["chapters"]["2"]
    assert rec["run_id"] == 5 and rec["started_at"] == "t0" and rec["status"] == "done" and rec["done_at"]
    with pytest.raises(ValueError):
        state.set_chapter(s, 2, "maybe")


def test_terminal_cli_picks_the_bundle_target_by_workspace_host(monkeypatch):
    """`launchpad deploy/destroy` from a terminal must use the same target as START_HERE: a target whose host matches
    the workspace (so it manages that deployment, not a second copy), `dev` everywhere else."""
    from types import SimpleNamespace

    from launchpad import cli, deployer

    pinned_host = "https://example-workspace.cloud.databricks.com"
    targets = {"dev": {"default": True}, "pinned": {"workspace": {"host": pinned_host}}}
    monkeypatch.setattr(deployer, "bundle_targets", lambda root: targets)
    for host, expected in ((pinned_host, "pinned"), (pinned_host + "/", "pinned"),
                           ("https://some-trial-workspace.cloud.databricks.com", "dev")):
        monkeypatch.setattr(cli.api, "client", lambda profile, h=host: SimpleNamespace(config=SimpleNamespace(host=h)))
        assert cli._target("any") == expected, host

    def broken(profile):
        raise RuntimeError("expired login")

    monkeypatch.setattr(cli.api, "client", broken)
    assert cli._target("any") == "dev"


def test_preview_status_reports_every_preview_by_its_previews_page_name(monkeypatch):
    from launchpad import preflight

    on = {"lakehouse_rt", "genie_inspect_answer"}
    monkeypatch.setattr(preflight, "_preview_value", lambda w, name: name in on)
    status = preflight.preview_status(w=object())
    assert len(status) == len(preflight.PREVIEWS) == 12
    assert status["Lakehouse RT"] is True and status["Genie Answer Inspection"] is True
    assert status["Genie Agent Subagents"] is False and status["Predictive AI Functions"] is False
