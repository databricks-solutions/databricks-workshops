"""Steady pace: pure decisions (pace, plan, guard, briefing, store traffic) and the bundle wiring of the pulse job."""

import datetime as dt
import random
import sys
from pathlib import Path

import pytest
import yaml

from launchpad import briefing, naming, pace
from launchpad.config import LaunchpadConfig
from launchpad.finops import guard, plan, writers

REPO = Path(__file__).resolve().parents[2]
UTC = dt.timezone.utc


def _steady(**over):
    rec = {"mode": "steady", "timezone": "America/New_York", "start_hour": 8, "end_hour": 18, "briefing_hour": 8}
    rec.update(over)
    return {"pace": rec}


# ---- pace record ---------------------------------------------------------------------------------
def test_default_is_lean_and_unknown_modes_fall_back_to_lean():
    assert pace.get({}) == pace.DEFAULTS
    assert pace.mode({"pace": {"mode": "turbo"}}) == pace.LEAN
    assert pace.is_steady(_steady()) and not pace.is_steady(None)


@pytest.mark.parametrize("over, msg", [
    ({"start_hour": 19}, "store hours"),
    ({"end_hour": 24}, "store hours"),
    ({"briefing_hour": 7}, "briefing_hour"),
    ({"timezone": "Mars/Olympus"}, "unknown timezone"),
    ({"mode": "turbo"}, "pace must be"),
])
def test_validate_rejects_bad_records(over, msg):
    rec = {**pace.DEFAULTS, "mode": "steady", **over}
    with pytest.raises(pace.PaceError, match=msg):
        pace.validate(rec)


def test_cron_runs_at_half_past_each_store_hour():
    assert pace.cron(pace.get(_steady())) == "0 30 8-18 * * ?"
    assert pace.cron(pace.get(_steady(start_hour=9, end_hour=17))) == "0 30 9-17 * * ?"


def test_store_hours_use_the_pace_time_zone():
    rec = pace.get(_steady())
    # 12:30 UTC is 07:30 in New York in December (before opening); 13:30 UTC is 08:30 (open)
    assert not pace.in_store_hours(rec, dt.datetime(2026, 12, 16, 12, 30, tzinfo=UTC))
    assert pace.in_store_hours(rec, dt.datetime(2026, 12, 16, 13, 30, tzinfo=UTC))
    assert not pace.in_store_hours(rec, dt.datetime(2026, 12, 17, 0, 30, tzinfo=UTC))  # 19:30 local


def test_briefing_is_due_once_per_local_day_after_the_briefing_hour():
    rec = pace.get(_steady())
    morning = dt.datetime(2026, 12, 16, 13, 30, tzinfo=UTC)  # 08:30 New York
    assert pace.briefing_due(rec, morning, None)
    assert pace.briefing_due(rec, morning, dt.date(2026, 12, 15))
    assert not pace.briefing_due(rec, morning, dt.date(2026, 12, 16))
    assert not pace.briefing_due(rec, morning, "2026-12-16")
    # 02:30 UTC on the 17th is still the 16th in New York (21:30): already briefed that local day
    assert not pace.briefing_due(rec, dt.datetime(2026, 12, 17, 2, 30, tzinfo=UTC), dt.date(2026, 12, 16))
    assert not pace.briefing_due(rec, dt.datetime(2026, 12, 16, 12, 30, tzinfo=UTC), None)  # 07:30, too early


def test_pulse_decision_branches():
    morning = dt.datetime(2026, 12, 16, 13, 30, tzinfo=UTC)
    d = pace.pulse_decision(_steady(), morning, launched=False)
    assert not d["steady"] and "launch" in d["reason"]
    d = pace.pulse_decision({"pace": {"mode": "lean"}}, morning, launched=True)
    assert not d["steady"] and not d["pipeline_idle"] and not d["briefing_due"]
    d = pace.pulse_decision(_steady(), morning, launched=True, pipeline_busy=False, last_briefing_date=None)
    assert d["steady"] and d["pipeline_idle"] and d["briefing_due"]
    d = pace.pulse_decision(_steady(), morning, launched=True, pipeline_busy=True,
                            last_briefing_date=dt.date(2026, 12, 16))
    assert d["steady"] and not d["pipeline_idle"] and not d["briefing_due"]


def test_schedule_follows_the_pace():
    steady = pace.get(_steady())
    want = pace.schedule_for(steady, {"quartz_cron_expression": "0 30 8-18 * * ?", "timezone_id": "UTC",
                                      "pause_status": "PAUSED"})
    assert want == {"quartz_cron_expression": "0 30 8-18 * * ?", "timezone_id": "America/New_York",
                    "pause_status": "UNPAUSED"}
    assert pace.schedule_matches(steady, want)
    assert not pace.schedule_matches(steady, {**want, "pause_status": "PAUSED"})
    lean = pace.get({})
    assert pace.schedule_matches(lean, {"quartz_cron_expression": "anything", "pause_status": "PAUSED"})
    assert not pace.schedule_matches(lean, want)


class _RecordingClient:
    def __init__(self, schedule):
        self.schedule = schedule
        self.calls = []
        self.api_client = self

    def do(self, method, path, query=None, body=None):
        self.calls.append((method, path, body))
        if path == "/api/2.2/jobs/get":
            return {"settings": {"schedule": self.schedule}}
        return {}


def test_apply_schedule_updates_only_when_needed():
    w = _RecordingClient({"quartz_cron_expression": "0 30 8-18 * * ?", "timezone_id": "UTC",
                          "pause_status": "PAUSED"})
    assert pace.apply_schedule(w, 55, pace.get({})) == "noop"
    assert pace.apply_schedule(w, 55, pace.get(_steady())) == "updated"
    method, path, body = w.calls[-1]
    assert (method, path) == ("POST", "/api/2.2/jobs/update")
    assert body["new_settings"]["schedule"]["pause_status"] == "UNPAUSED"
    assert pace.apply_schedule(w, None, pace.get(_steady())) == "missing"


def test_estimates_match_the_story_in_budget_md():
    lean = pace.estimate(pace.get({}))
    steady = pace.estimate(pace.get(_steady()))
    assert lean["automated_usd"] == 95.0
    assert 740 <= steady["automated_usd"] <= 820, steady
    labels = [k for k, _ in steady["lines"]]
    assert any("App always on" in k for k in labels) and any("Genie" in k for k in labels)
    shorter = pace.estimate(pace.get(_steady(start_hour=9, end_hour=17)))
    assert shorter["automated_usd"] < steady["automated_usd"]


# ---- budget plan ---------------------------------------------------------------------------------
def test_steady_plan_keeps_the_buckets_and_the_total():
    lean = {r["bucket"]: r["planned_usd"] for r in plan.scaled_plan(1000)}
    steady = {r["bucket"]: r["planned_usd"] for r in plan.scaled_plan(1000, "steady")}
    assert set(lean) == set(steady)
    assert sum(steady.values()) == pytest.approx(1000)
    assert steady["apps"] > lean["apps"] and steady["reserve"] < lean["reserve"]
    est = pace.estimate(pace.get(_steady()))["automated_usd"]
    assert est <= sum(steady.values()) - steady["reserve"]
    sql = writers.plan_refresh_sql("c", "e2e_quickstart_s", 1000, "steady")
    assert "Apps (always on)" in sql and sql.count("\n(") == (len(plan.PLAN_BUCKETS) + 1) * 31


# ---- cost guard ----------------------------------------------------------------------------------
class _NoCalls:
    class _Api:
        def do(self, method, path, query=None, body=None):
            if method != "GET":
                raise AssertionError(f"dry-run attempted {method} {path}")
            return {}

    def __init__(self):
        self.api_client = self._Api()


def _guard_state(pace_rec=None):
    st = {"demo_id": "lpdev", "workspace_id": "1", "created_at": "2026-12-01T00:00:00+00:00",
          "config": {"app_idle_stop_minutes": 30},
          "resources": {"sql_warehouse_id": "sqlwh1", "rt_warehouse_id": "rtwh1",
                        "jobs": {"daily": 22, "pulse": 66}, "app": {"name": "launchpad-ops"}},
          "registry": []}
    if pace_rec:
        st["pace"] = pace_rec
    return st


def _ctx(state, dry_run=True):
    cfg = LaunchpadConfig(catalog="c", schema="lpdev", demo_id="lpdev", budget_usd=1000, sql_warehouse_id="sqlwh1")
    return guard.GuardContext(w=_NoCalls(), cfg=cfg, state=state, now=dt.datetime(2026, 12, 16, 22, 0),
                              dry_run=dry_run,
                              heartbeat_reader=lambda: {"last_activity": "2026-12-16T12:00:00+00:00"},  # idle 10 h
                              warehouse_probe=lambda wid: (1, 0), app_probe=lambda n: (True, None))


def test_evening_guard_keeps_the_app_on_with_steady_pace():
    lean = guard.plan_actions(_ctx(_guard_state()), "evening", 0.3)
    assert [a.name for a in lean] == ["stop_app"]  # an idle app is stopped with lean pace
    steady = guard.plan_actions(_ctx(_guard_state(_steady()["pace"])), "evening", 0.3)
    assert steady == []


def test_safe_mode_switches_steady_back_to_lean():
    st = _guard_state(_steady()["pace"])
    acts = guard.plan_actions(_ctx(st), "daily", 0.95)
    names = [a.name for a in acts]
    assert names[:3] == ["pause_daily_schedule", "set_pace_lean", "stop_app"]
    # lean deployments don't get the extra action
    assert "set_pace_lean" not in [a.name for a in guard.plan_actions(_ctx(_guard_state()), "daily", 0.95)]


def test_set_pace_lean_rewrites_the_state_and_pauses_the_pulse():
    st = _guard_state(_steady()["pace"])
    w = _RecordingClient({"quartz_cron_expression": "0 30 8-18 * * ?", "timezone_id": "America/New_York",
                          "pause_status": "UNPAUSED"})
    ctx = _ctx(st, dry_run=False)
    ctx.w = w
    act = guard.Action("set_pace_lean", "pace", "spend at 95% of budget (>= 90%)")
    guard._set_pace_lean(ctx, act)
    assert act.status == "done" and st["pace"]["mode"] == "lean" and st["pace"]["set_by"] == "cost guard"
    assert w.calls[-1][2]["new_settings"]["schedule"]["pause_status"] == "PAUSED"


# ---- Genie briefing ------------------------------------------------------------------------------
def test_briefing_questions_load_and_stay_short():
    qs = briefing.load_questions()
    assert 3 <= len(qs) <= 10 and all(q.endswith("?") for q in qs)


def test_answer_prefers_genie_text_and_adds_small_results():
    msg = {"status": "COMPLETED", "attachments": [
        {"attachment_id": "a1", "query": {"query": "SELECT 1", "description": "Revenue by day"}},
        {"text": {"content": "Net revenue was **$41,230**, up 4%."}}]}
    res = {"statement_response": {"manifest": {"schema": {"columns": [{"name": "day"}, {"name": "revenue"}]}},
                                  "result": {"data_array": [["2026-12-16", "41230.5"]]}}}
    a = briefing.answer_from(msg, res)
    assert a["status"] == "answered" and a["sql"] == "SELECT 1"
    assert a["answer"].startswith("Net revenue was $41,230, up 4%.") and "revenue: 41,230.50" in a["answer"]


def test_answer_from_a_query_only_message_and_from_a_failure():
    msg = {"status": "COMPLETED", "attachments": [{"attachment_id": "a1", "query": {"description": "Top 3"}}]}
    res = {"manifest": {"schema": {"columns": [{"name": "category"}]}},
           "result": {"data_array": [["Camping"], ["Hiking"], ["Footwear"]]}}
    assert briefing.answer_from(msg, res)["answer"] == "Top 3 — category: Camping; category: Hiking; category: Footwear"
    bad = briefing.answer_from({"status": "FAILED", "error": {"error": "table not found"}})
    assert bad["status"] == "failed" and "table not found" in bad["answer"]


def test_rows_text_truncates():
    out = briefing.rows_text(["n"], [[i] for i in range(9)])
    assert out.endswith("(+4 more)") and out.count("n:") == 5


# ---- store traffic (the app) ---------------------------------------------------------------------
def _traffic():
    sys.path.insert(0, str(REPO / "apps" / "ops-console"))
    try:
        from server import traffic  # noqa: PLC0415
    except ImportError as exc:  # the app's own dependencies (psycopg_pool, fastapi) aren't in the test env
        pytest.skip(f"app dependencies not installed: {exc}")
    return traffic


def test_store_traffic_rate_and_hours():
    traffic = _traffic()
    rng = random.Random(7)
    per_hour = sum(traffic.orders_this_minute(30, rng) for _ in range(60 * 200)) / 200
    assert 25 <= per_hour <= 35
    rec = {"mode": "steady", "timezone": "America/New_York", "start_hour": 8, "end_hour": 18}
    assert traffic.store_open(rec, dt.datetime(2026, 12, 16, 13, 30, tzinfo=UTC))
    assert not traffic.store_open(rec, dt.datetime(2026, 12, 16, 12, 30, tzinfo=UTC))


# ---- bundle wiring -------------------------------------------------------------------------------
def _yaml(name):
    return yaml.safe_load((REPO / "resources" / name).read_text())["resources"]


def test_pulse_job_is_paused_by_default_and_gated():
    job = _yaml("jobs.yml")["jobs"]["pulse"]
    assert job["name"] == naming.strip_workshop_prefix(naming.JOB_PULSE)
    assert job["schedule"]["pause_status"] == "PAUSED"
    assert job["schedule"]["quartz_cron_expression"] == pace.cron(pace.get({}))
    tasks = {t["task_key"]: t for t in job["tasks"]}
    assert tasks["pulse_gate"]["notebook_task"]["base_parameters"]["job"] == "pulse"
    first = [t for t in tasks.values() if not t.get("depends_on")]
    assert [t["task_key"] for t in first] == ["pulse_gate"]
    # everything after the gate hangs off the steady condition
    assert {"task_key": "steady", "outcome": "true"} in tasks["lakebase_export"]["depends_on"]
    assert {"task_key": "steady", "outcome": "true"} in tasks["briefing_due"]["depends_on"]
    # no Genie Agent reference: it would make a cycle with the deploy-time setup run
    assert "genie_spaces" not in yaml.safe_dump(job)


def test_pulse_alerts_are_paused_and_the_briefing_email_carries_the_answers():
    alerts = _yaml("pulse.yml")["alerts"]
    assert set(alerts) == {"live_orders", "genie_briefing"}
    assert all(a["schedule"]["pause_status"] == "PAUSED" for a in alerts.values())
    assert "{{QUERY_RESULT_TABLE}}" in alerts["genie_briefing"]["custom_description"]
    assert alerts["genie_briefing"]["evaluation"]["empty_result_state"] == "OK"


def test_launch_records_the_pulse_job_id():
    tasks = {t["task_key"]: t for t in _yaml("jobs.yml")["jobs"]["launch"]["tasks"]}
    for key in ("bootstrap", "provision"):
        assert tasks[key]["notebook_task"]["base_parameters"]["pulse_job_id"] == "${resources.jobs.pulse.id}"
    assert "pulse" in naming.JOB_KEYS.values()


class _AppClient:
    """Fake client for the app start path: the app reports the states in `states`, one per GET."""

    def __init__(self, states):
        self.states = list(states)
        self.started = False
        self.api_client = self

    def do(self, method, path, query=None, body=None):
        if method == "POST" and path.endswith("/start"):
            if self.states and self.states[0] == "STOPPING":
                raise RuntimeError("Cannot start app as its compute is in STOPPING state")
            self.started = True
            return {}
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {"compute_status": {"state": state}}


def test_app_start_waits_for_a_stopping_app(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert pace.ensure_app_running(_AppClient(["ACTIVE"]), "app") == "running"
    assert pace.ensure_app_running(_AppClient(["STOPPING"]), "app") == "stopping"  # the pulse retries next hour
    w = _AppClient(["STOPPING", "STOPPING", "STOPPED"])
    assert pace.ensure_app_running(w, "app", wait=True) == "starting" and w.started
    w = _AppClient(["STOPPED"])
    assert pace.ensure_app_running(w, "app") == "starting" and w.started
