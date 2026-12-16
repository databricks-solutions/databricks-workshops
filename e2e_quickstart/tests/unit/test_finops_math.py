"""FinOps: forecast math, plan scaling and writer SQL (pure, no workspace)."""

import datetime as dt

import pytest

from launchpad.finops import forecast, plan, writers

D = dt.date


def test_demo_day_counts_launch_day_as_one():
    assert forecast.demo_day(D(2026, 12, 1), D(2026, 12, 1)) == 1
    assert forecast.demo_day(D(2026, 12, 1), D(2026, 12, 10)) == 10
    assert forecast.demo_day(D(2026, 12, 10), D(2026, 12, 1)) == 1  # never below 1


def test_spend_to_date_respects_window_inclusive():
    daily = [(D(2026, 12, 1), 10.0), (D(2026, 12, 2), 5.0), (D(2026, 12, 3), 7.5), (D(2026, 12, 4), 100.0)]
    assert forecast.spend_to_date(daily) == pytest.approx(122.5)
    assert forecast.spend_to_date(daily, as_of=D(2026, 12, 3)) == pytest.approx(22.5)
    assert forecast.spend_to_date(daily, as_of=D(2026, 12, 3), start=D(2026, 12, 2)) == pytest.approx(12.5)


def test_trailing_burn_is_seven_calendar_days_including_as_of():
    # 7 days ending 12-10: 12-04..12-10 inclusive. Days outside the window must not count.
    daily = [(D(2026, 12, 3), 1000.0)] + [(D(2026, 12, 4) + dt.timedelta(days=i), 7.0) for i in range(7)]
    assert forecast.trailing_burn(daily, D(2026, 12, 10), 7) == pytest.approx(7.0)


def test_trailing_burn_zero_when_no_spend():
    assert forecast.trailing_burn([], D(2026, 12, 10)) == 0.0


def test_projection_adds_remaining_days_at_burn():
    # day 10 of 30: 20 days left at $5/day
    assert forecast.project_total(200.0, 5.0, 10, 30) == pytest.approx(300.0)
    # past the end of the demo: no extra days
    assert forecast.project_total(200.0, 5.0, 40, 30) == pytest.approx(200.0)


def test_runway_days_and_none_when_not_burning():
    assert forecast.runway_days(1000, 400, 20) == pytest.approx(30.0)
    assert forecast.runway_days(1000, 1200, 20) == 0.0  # over budget -> no runway
    assert forecast.runway_days(1000, 400, 0) is None


def test_summarize_headline_numbers():
    daily = [(D(2026, 12, 1) + dt.timedelta(days=i), 10.0) for i in range(10)]  # 10 days x $10
    s = forecast.summarize(daily, 1000.0, D(2026, 12, 1), D(2026, 12, 10))
    assert s["demo_day"] == 10
    assert s["spend_usd"] == pytest.approx(100.0)
    assert s["burn_7d_usd_per_day"] == pytest.approx(10.0)
    assert s["projected_usd"] == pytest.approx(100.0 + 10.0 * 20)  # 20 days remain
    assert s["spend_pct"] == pytest.approx(0.1)
    assert s["runway_days"] == pytest.approx(90.0)


def test_pct_rejects_non_positive_budget():
    with pytest.raises(ValueError):
        forecast.pct(10, 0)


# ---- plan -------------------------------------------------------------------------------------
def test_reference_plan_sums_to_budget():
    rows = plan.scaled_plan(1000)
    assert sum(r["planned_usd"] for r in rows) == pytest.approx(1000.0)
    assert {r["bucket"] for r in rows} == {b.key for b in plan.PLAN_BUCKETS}


def test_plan_scales_linearly_with_budget():
    rows = {r["bucket"]: r["planned_usd"] for r in plan.scaled_plan(2500)}
    assert sum(rows.values()) == pytest.approx(2500.0)
    assert rows["warehousing"] == pytest.approx(700.0)  # 280 at $1000 -> 700 at $2500


def test_daily_plan_shape():
    rows = plan.daily_plan(1000)
    total = {r["day_index"]: r["planned_cumulative_usd"] for r in rows if r["bucket"] == "TOTAL"}
    assert total[0] == 0.0
    assert total[30] == pytest.approx(1000.0)
    # monotonic non-decreasing burn-down line
    vals = [total[d] for d in range(31)]
    assert all(b >= a for a, b in zip(vals, vals[1:], strict=False))
    # launch lands on day 1; reserve is held until day 30
    launch = {r["day_index"]: r["planned_cumulative_usd"] for r in rows if r["bucket"] == "launch"}
    assert launch[0] == 0.0 and launch[1] == pytest.approx(35.0)
    reserve = {r["day_index"]: r["planned_cumulative_usd"] for r in rows if r["bucket"] == "reserve"}
    assert reserve[29] == 0.0 and reserve[30] == pytest.approx(140.0)


def test_unknown_module_counts_against_reserve():
    assert plan.bucket_for_module("warehousing") == "warehousing"
    assert plan.bucket_for_module("unattributed") == "reserve"
    assert plan.bucket_for_module(None) == "reserve"


# ---- writers ----------------------------------------------------------------------------------
def test_usage_refresh_replaces_last_35_days():
    sql = writers.usage_refresh_sql("c", "e2e_quickstart_s", "SELECT 1")
    assert "INSERT INTO `c`.`e2e_quickstart_s`.`fin_usage_daily` REPLACE WHERE" in sql
    assert "date_sub(current_date(), 35)" in sql


def test_plan_refresh_writes_31_days_for_every_bucket_plus_total():
    sql = writers.plan_refresh_sql("c", "e2e_quickstart_s", 1000)
    assert sql.count("\n(") == (len(plan.PLAN_BUCKETS) + 1) * 31
    assert "INSERT OVERWRITE `c`.`e2e_quickstart_s`.`fin_budget_plan`" in sql


def test_events_insert_escapes_quotes_and_casts_timestamp():
    import datetime as _dt

    rows = [{"event_ts": _dt.datetime(2026, 12, 10, 6, 0, 0), "level": "warn_50", "threshold_pct": 0.5,
             "spend_usd": 500.0, "projected_usd": 900.0, "action": "stop_app:done",
             "detail": "it's a test"}]
    sql = writers.events_insert_sql("c", "e2e_quickstart_s", rows)
    assert "CAST('2026-12-10 06:00:00' AS TIMESTAMP)" in sql
    assert "it\\'s a test" in sql
    assert writers.events_insert_sql("c", "e2e_quickstart_s", []) is None


def test_ddl_declares_contract_columns():
    stmts = " ".join(writers.ddl("c", "e2e_quickstart_s"))
    for col in ("usage_date DATE", "attributed_by STRING", "planned_cumulative_usd DOUBLE",
                "event_ts TIMESTAMP", "threshold_pct DOUBLE"):
        assert col in stmts
