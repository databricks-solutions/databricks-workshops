"""FinOps: usage SQL scope and guard decisions (no workspace; the fake client fails on any API call)."""

import datetime as dt

import pytest

from launchpad.config import LaunchpadConfig
from launchpad.finops import guard, usage

NOW = dt.datetime(2026, 12, 10, 18, 0, 0)  # naive UTC, as run_finops passes it


class ReadOnlyClient:
    """Stands in for WorkspaceClient: GET returns an empty body, any write fails the test."""

    class _Api:
        writes: list = []

        def do(self, method, path, query=None, body=None):
            if method != "GET":
                raise AssertionError(f"dry-run attempted {method} {path}")
            return {}

    def __init__(self):
        self.api_client = self._Api()


NoCallsClient = ReadOnlyClient


def _state(**over):
    st = {
        "demo_id": "lpdev",
        "workspace_id": "1234567890123456",
        "created_at": "2026-12-01T00:00:00+00:00",
        "config": {"chat_model": "databricks-claude-sonnet-5-5", "fast_model": "databricks-claude-haiku-5-5",
                   "app_idle_stop_minutes": 30},
        "resources": {
            "sql_warehouse_id": "sqlwh1",
            "rt_warehouse_id": "rtwh1",
            "pipeline_id": "pipe1",
            "jobs": {"launch": 11, "daily": 22, "warehouse_fit": 33, "evening_guard": 44},
            "app": {"name": "launchpad-ops", "url": "https://x"},
            "lakebase": {"project": "lpdev-db"},
        },
        "registry": [
            {"type": "serving_endpoint", "id": "ep1", "name": "lp-opt-endpoint", "optional": True},
            {"type": "genie_space", "id": "g1", "name": "Launchpad · Lakeshore Analyst"},
        ],
    }
    st.update(over)
    return st


def _cfg():
    return LaunchpadConfig(catalog="my_catalog", schema="lpdev", demo_id="lpdev", budget_usd=1000,
                           sql_warehouse_id="sqlwh1")


# ---- scope and SQL -------------------------------------------------------------------------------
def test_scope_collects_state_ids_and_modules():
    sc = usage.scope_from_state(_state())
    assert sc.workspace_id == "1234567890123456"
    assert sc.sql_warehouse_ids == ["sqlwh1"] and sc.rt_warehouse_ids == ["rtwh1"]
    assert sc.job_modules == {"11": "jobs", "22": "jobs", "33": "fit", "44": "finops"}
    assert sc.lakebase_projects == ["lpdev-db"] and sc.app_names == ["launchpad-ops"]
    assert sc.endpoint_modules["lp-opt-endpoint"] == "optional"
    # shared pay-per-token models are attributed only when a demo principal called them
    assert "databricks-claude-sonnet-5-5" in sc.shared_endpoints
    assert "databricks-claude-sonnet-5-5" not in sc.endpoint_modules
    pred = usage.attribution_predicate(sc)
    assert "lpdev-db" in pred
    if sc.principals:
        assert "identity_metadata.run_as" in pred


def test_scope_requires_workspace_id():
    with pytest.raises(ValueError):
        usage.scope_from_state({"demo_id": "x", "resources": {}}, workspace_id="")


def test_attribution_predicate_filters_workspace_and_tag_and_ids():
    sql = usage.attribution_predicate(usage.scope_from_state(_state()))
    assert sql.startswith("u.workspace_id = '1234567890123456'")
    assert "try_element_at(u.custom_tags, 'launchpad') = 'lpdev'" in sql
    for needle in ("u.usage_metadata.warehouse_id IN ('sqlwh1', 'rtwh1')",
                   "u.usage_metadata.job_id IN ('11', '22', '33', '44')",
                   "u.usage_metadata.dlt_pipeline_id IN ('pipe1')",
                   "u.usage_metadata.app_name IN ('launchpad-ops')",
                   "u.usage_metadata.project_id IN ('lpdev-db')"):
        assert needle in sql


def test_empty_id_lists_match_nothing_instead_of_everything():
    sc = usage.Scope(workspace_id="1", demo_id="x")
    sql = usage.attribution_predicate(sc)
    assert "FALSE" in sql
    assert "IN ()" not in sql


def test_quotes_in_ids_are_escaped():
    sc = usage.Scope(workspace_id="1", demo_id="o'brien", app_names=["a'b"])
    sql = usage.attribution_predicate(sc)
    assert "'o\\'brien'" in sql and "'a\\'b'" in sql


def test_daily_usage_select_covers_all_workspace_rows_and_labels_unattributed():
    sc = usage.scope_from_state(_state())
    sql = usage.daily_usage_select(sc, 35)
    assert "WHERE u.workspace_id = '1234567890123456'" in sql
    assert "date_sub(current_date(), 35)" in sql
    assert "ELSE 'unattributed'" in sql and "ELSE 'none'" in sql
    assert "LEFT JOIN prices p ON u.sku_name = p.sku_name" in sql
    assert "system.billing.list_prices" in sql
    assert "price_end_time IS NULL" in sql


def test_module_sql_maps_each_resource_kind():
    sql = usage.module_sql(usage.scope_from_state(_state()))
    assert "THEN 'warehousing'" in sql and "THEN 'realtime'" in sql
    assert "u.usage_metadata.job_id = '44' OR u.usage_metadata.genie.job_id = '44' THEN 'finops'" in sql
    assert "THEN 'lakebase'" in sql and "THEN 'app'" in sql and "THEN 'optional'" in sql


def test_unit_price_falls_back_by_product_and_storage():
    from launchpad.finops import prices

    expr = prices.unit_price_sql("p")
    assert "coalesce(p.unit_price," in expr
    assert "WHEN upper(u.billing_origin_product) = 'APPS' THEN 0.95" in expr
    assert "LIKE '%STORAGE%' THEN 0.023" in expr
    assert prices.fallback_price("SQL", "ENTERPRISE_SERVERLESS_SQL_COMPUTE_X") == 0.70
    assert prices.fallback_price("GENIE", "GENIE_FREE_USAGE") == 0.0
    assert prices.fallback_price("UNKNOWN", "X") == 0.0


def test_unpriced_query_compares_against_list_prices():
    sql = usage.unpriced_sql("1234567890123456")
    assert "NOT IN" in sql and "price_end_time IS NULL" in sql


# ---- guard thresholds ----------------------------------------------------------------------------
@pytest.mark.parametrize("pct,level,thr", [
    (0.0, "ok", 0.0), (0.49, "ok", 0.0), (0.5, "warn_50", 0.5), (0.79, "warn_50", 0.5),
    (0.8, "warn_80", 0.8), (0.9, "safe_mode_90", 0.9), (0.99, "safe_mode_90", 0.9),
    (1.0, "exceeded_100", 1.0), (2.5, "exceeded_100", 1.0),
])
def test_level_thresholds(pct, level, thr):
    assert guard.level_for(pct) == (level, thr)


def test_effective_pct_uses_higher_of_actual_and_projected():
    assert guard.effective_pct(100, 950, 1000) == pytest.approx(0.95)
    assert guard.effective_pct(920, 300, 1000) == pytest.approx(0.92)


def test_app_idle_stop_uses_heartbeat_when_present():
    running = True
    stale = {"last_activity": (NOW - dt.timedelta(minutes=45)).isoformat() + "Z"}
    fresh = {"last_activity": (NOW - dt.timedelta(minutes=5)).isoformat() + "Z"}
    assert guard.app_idle_stop(running, stale, NOW, 30, None)[0] is True
    assert guard.app_idle_stop(running, fresh, NOW, 30, None)[0] is False
    assert guard.app_idle_stop(False, stale, NOW, 30, None)[0] is False  # not running


def test_app_idle_stop_without_heartbeat_waits_two_hours():
    assert guard.app_idle_stop(True, None, NOW, 30, NOW - dt.timedelta(hours=1))[0] is False
    assert guard.app_idle_stop(True, None, NOW, 30, NOW - dt.timedelta(hours=3))[0] is True
    assert guard.app_idle_stop(True, None, NOW, 30, None)[0] is False  # unknown start: keep


def test_unreadable_heartbeat_is_treated_as_missing():
    assert guard.app_idle_stop(True, {"no": "timestamp"}, NOW, 30, NOW - dt.timedelta(hours=3))[0] is True


def test_warehouse_idle_rules():
    assert guard.warehouse_idle(True, 0, 0) == (True, guard.warehouse_idle(True, 0, 0)[1])
    assert guard.warehouse_idle(True, 2, 0)[0] is False
    assert guard.warehouse_idle(True, 0, 3)[0] is False
    assert guard.warehouse_idle(True, None, 0)[0] is False  # unknown activity -> keep
    assert guard.warehouse_idle(False, 0, 0)[0] is False


def test_expired_entries_and_optional_entries():
    st = _state(registry=[
        {"type": "vector_search_endpoint", "id": "v", "name": "old", "expires_at": "2026-12-09T00:00:00+00:00"},
        {"type": "vector_search_endpoint", "id": "w", "name": "later", "expires_at": "2026-12-12T00:00:00+00:00"},
        {"type": "serving_endpoint", "id": "o", "name": "opt", "optional": True},
    ])
    assert [e["id"] for e in guard.expired_entries(st, NOW)] == ["v"]
    assert [e["id"] for e in guard.optional_entries(st)] == ["o"]


# ---- plan_actions with probes (no API calls) -------------------------------------------------------
def _ctx(state, **kw):
    cfg = _cfg()
    return guard.GuardContext(
        w=NoCallsClient(), cfg=cfg, state=state, now=NOW, dry_run=True,
        heartbeat_reader=kw.pop("heartbeat_reader", lambda: None),
        warehouse_probe=kw.pop("warehouse_probe", lambda wid: (0, 0)),
        app_probe=kw.pop("app_probe", lambda name: (False, None)),
    )


def test_status_mode_never_plans_actions():
    ctx = _ctx(_state())
    assert guard.plan_actions(ctx, "status", 0.99) == []


def test_daily_below_90_plans_nothing():
    ctx = _ctx(_state())
    assert guard.plan_actions(ctx, "daily", 0.89) == []


def test_daily_safe_mode_pauses_stops_and_deletes_optional_only():
    ctx = _ctx(_state(), app_probe=lambda n: (True, None))
    names = [(a.name, a.target) for a in guard.plan_actions(ctx, "daily", 0.91)]
    assert ("pause_daily_schedule", "job 22") in names
    assert ("stop_app", "launchpad-ops") in names
    assert ("stop_warehouse", "sqlwh1") in names and ("stop_warehouse", "rtwh1") in names
    deletes = [a.target for a in guard.plan_actions(ctx, "daily", 0.91) if a.name == "delete_registry_entry"]
    assert deletes == ["serving_endpoint:ep1"]  # the Genie space is not optional and must survive


def test_evening_stops_idle_app_and_idle_warehouses_only():
    hb = {"last_activity": (NOW - dt.timedelta(hours=2)).isoformat() + "Z"}
    ctx = _ctx(_state(), heartbeat_reader=lambda: hb, app_probe=lambda n: (True, None),
               warehouse_probe=lambda wid: (0, 0) if wid == "sqlwh1" else (1, 0))
    acts = guard.plan_actions(ctx, "evening", 0.2)
    assert [(a.name, a.target) for a in acts] == [("stop_app", "launchpad-ops"), ("stop_warehouse", "sqlwh1")]


def test_evening_keeps_active_app_and_warehouses():
    hb = {"last_activity": (NOW - dt.timedelta(minutes=2)).isoformat() + "Z"}
    ctx = _ctx(_state(), heartbeat_reader=lambda: hb, app_probe=lambda n: (True, None),
               warehouse_probe=lambda wid: (3, 0))
    assert guard.plan_actions(ctx, "evening", 0.2) == []


def test_evening_enforces_time_box():
    st = _state(registry=[{"type": "vector_search_endpoint", "id": "v9", "name": "box",
                           "expires_at": "2026-12-09T00:00:00+00:00"}])
    ctx = _ctx(st, app_probe=lambda n: (False, None))
    acts = guard.plan_actions(ctx, "evening", 0.2)
    targets = [a.target for a in acts if a.name == "delete_registry_entry"]
    assert targets == ["vector_search_endpoint:v9"]


def test_dry_run_execute_makes_no_calls_and_reports_planned():
    st = _state()
    ctx = _ctx(st, app_probe=lambda n: (True, None))
    acts = guard.plan_actions(ctx, "daily", 0.95)
    guard.execute_actions(ctx, acts)  # any write would raise inside execute_actions and mark the action failed
    assert all(a.status in ("planned", "noop") for a in acts), [(a.name, a.status, a.detail) for a in acts]
    assert {a.name for a in acts} >= {"pause_daily_schedule", "stop_app"}


def test_run_guard_summary_and_events():
    ctx = _ctx(_state(), app_probe=lambda n: (False, None), warehouse_probe=lambda wid: (0, 0))
    res = guard.run_guard(ctx, "daily", spend_usd=600, projected_usd=950, budget_usd=1000)
    assert res["level"] == "safe_mode_90" and res["threshold_pct"] == 0.9
    assert res["dry_run"] is True and res["state_changed"] is False
    rows = guard.guard_events(res, NOW)
    assert rows[0]["action"] == "evaluate:daily:dry_run"
    assert len(rows) == 1 + len(res["actions"])


def test_shared_endpoint_usage_requires_demo_principal():
    st = _state()
    st["owner"] = "owner@example.com"
    st.setdefault("resources", {}).setdefault("app", {})["sp_client_id"] = "sp-123"
    sc = usage.scope_from_state(st)
    assert set(sc.principals) == {"sp-123", "owner@example.com"}
    rule = usage._shared_endpoint_rule(sc)
    assert "identity_metadata.run_as IN ('sp-123', 'owner@example.com')" in rule
    assert "endpoint_principal" in usage.attributed_by_sql(sc)
