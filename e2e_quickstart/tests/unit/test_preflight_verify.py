"""Preflight helpers and the verify framework (no workspace)."""

from types import SimpleNamespace as NS

from launchpad import preflight, verify


def test_app_domain_pattern_from_app_url():
    url = "https://example-app-1234567890123456.aws.databricksapps.com"
    assert preflight.app_domain_pattern(url) == "*.aws.databricksapps.com"
    assert preflight.app_domain_pattern("https://localhost") is None


def test_preview_severity_table():
    sev = dict(preflight.PREVIEWS)
    assert sev["lakehouse_rt"] == preflight.FAIL
    assert sev["alerts_v2"] == preflight.FAIL
    assert sev["alertv2_genie_analysis"] == preflight.WARN
    assert "alertv2_genie_analysis" in preflight.FIXABLE_PREVIEWS


def test_table_html_escapes_details():
    html = preflight.table_html([preflight.Result("x", preflight.WARN, "<script>alert(1)</script>", "fix it")])
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_verify_registry_m0_checks_have_unique_ids():
    ids = [c.id for c in verify.REGISTRY["M0"]]
    assert len(ids) == len(set(ids)) >= 12
    assert "warehouses" in ids and "state_complete" in ids


def test_evaluate_checks_turns_crashes_into_failures():
    def boom(_ctx):
        raise RuntimeError("nope")

    def ok(_ctx):
        return verify.CheckResult(verify.PASS, "fine")

    checks = [verify.Check("a", "T", "boom", boom), verify.Check("b", "T", "ok", ok)]
    rows = verify.evaluate_checks(checks, ctx=None)
    by_id = {r["id"]: r for r in rows}
    assert by_id["a"]["status"] == verify.FAIL and "RuntimeError" in by_id["a"]["detail"]
    assert by_id["b"]["status"] == verify.PASS


def test_mission_status_rules():
    assert verify.mission_status([])[0] == "pending"
    assert verify.mission_status([{"status": "pass"}, {"status": "warn"}])[0] == "done"
    assert verify.mission_status([{"status": "pass"}, {"status": "fail"}])[0] == "failed"


def test_launch_card_links_and_escapes(monkeypatch):
    cfg = NS(demo_id="lpdev", catalog="c", schema="s", state_dir="/Volumes/c/s/state")
    st = {"resources": {"app": {"url": "https://app.example"}, "dashboards": {"finops": "d1"},
                        "jobs": {"launch": 7}, "pipeline_id": "p1", "sql_warehouse_id": "w1",
                        "rt_warehouse_id": "w2", "genie_space_id": "g1"}}
    ctx = verify.Ctx(w=None, cfg=cfg, state=st)
    card = verify.launch_card_html(ctx, "https://host.example/")
    assert "https://app.example" in card
    assert "https://host.example/dashboardsv3/d1" in card
    assert "https://host.example/#job/7" in card
    assert "<script" not in card


def test_mission_results_are_sticky_except_m0():
    from launchpad import verify as v
    s = {"missions": {}}
    assert v.merge_mission_result(s, "M7", "done", "1/1 pass; 0 fail", [{"status": "PASS"}]) == "done"
    first = s["missions"]["M7"]["first_done_at"]
    # alert back to OK the next day -> still done, latest result kept aside
    assert v.merge_mission_result(s, "M7", "failed", "0/1 pass; 1 fail", []) == "done"
    assert s["missions"]["M7"]["status"] == "done" and s["missions"]["M7"]["last_check"]["status"] == "failed"
    assert s["missions"]["M7"]["first_done_at"] == first
    # M0 is a health check: it reflects the latest result
    v.merge_mission_result(s, "M0", "done", "", [])
    assert v.merge_mission_result(s, "M0", "failed", "app down", []) == "failed"
    assert s["missions"]["M0"]["status"] == "failed"
    # pending missions just record the result
    assert v.merge_mission_result(s, "M9", "failed", "no branch", []) == "failed"


def test_track_missions_ticks_passes_and_never_marks_failures(monkeypatch):
    import copy

    store = {"missions": {"M2": {"status": "done", "verified_at": "2026-12-01T00:00:00Z"}}}
    monkeypatch.setattr(verify.state_mod, "load", lambda *a, **k: copy.deepcopy(store))
    monkeypatch.setattr(verify.state_mod, "save", lambda w, c, s, st: store.update(copy.deepcopy(st)))
    ok = verify.Check("x", "M1", "ok", lambda ctx: verify.CheckResult(verify.PASS, "yes"))
    bad = verify.Check("y", "M3", "bad", lambda ctx: verify.CheckResult(verify.FAIL, "not yet"))
    regressed = verify.Check("z", "M2", "bad", lambda ctx: verify.CheckResult(verify.FAIL, "alert back to OK"))
    monkeypatch.setattr(verify, "REGISTRY", {"M1": [ok], "M2": [regressed], "M3": [bad]})
    cfg = NS(catalog="c", schema="s", demo_id="d")
    out = verify.track_missions(NS(config=NS(host="h")), cfg, ("M1", "M2", "M3"))
    assert out["M1"]["status"] == "done" and store["missions"]["M1"]["status"] == "done"
    assert out["M2"]["status"] == "done" and store["missions"]["M2"]["status"] == "done"   # sticky
    assert out["M3"]["status"] == "todo" and "M3" not in store["missions"]                  # untouched
