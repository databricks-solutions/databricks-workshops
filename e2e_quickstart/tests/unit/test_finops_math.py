"""FinOps: forecast math and writer SQL (pure, no workspace)."""

import datetime as dt

import pytest

from launchpad.finops import forecast, writers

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


def test_trailing_daily_spend_is_seven_calendar_days_including_as_of():
    # 7 days ending 12-10: 12-04..12-10 inclusive. Days outside the window must not count.
    daily = [(D(2026, 12, 3), 1000.0)] + [(D(2026, 12, 4) + dt.timedelta(days=i), 7.0) for i in range(7)]
    assert forecast.trailing_daily_spend(daily, D(2026, 12, 10), 7) == pytest.approx(7.0)


def test_trailing_daily_spend_zero_when_no_spend():
    assert forecast.trailing_daily_spend([], D(2026, 12, 10)) == 0.0


def test_projection_adds_remaining_days_at_daily_spend():
    # day 10 of 30: 20 days left at $5/day
    assert forecast.project_total(200.0, 5.0, 10, 30) == pytest.approx(300.0)
    # past the end of the demo: no extra days
    assert forecast.project_total(200.0, 5.0, 40, 30) == pytest.approx(200.0)


def test_runway_days_and_none_when_nothing_is_spent():
    assert forecast.runway_days(1000, 400, 20) == pytest.approx(30.0)
    assert forecast.runway_days(1000, 1200, 20) == 0.0  # over the limit -> no runway
    assert forecast.runway_days(1000, 400, 0) is None


def test_summarize_headline_numbers():
    daily = [(D(2026, 12, 1) + dt.timedelta(days=i), 10.0) for i in range(10)]  # 10 days x $10
    s = forecast.summarize(daily, 1000.0, D(2026, 12, 1), D(2026, 12, 10))
    assert s["demo_day"] == 10
    assert s["spend_usd"] == pytest.approx(100.0)
    assert s["daily_spend_7d_usd"] == pytest.approx(10.0)
    assert s["projected_usd"] == pytest.approx(100.0 + 10.0 * 20)  # 20 days remain
    assert s["spend_pct"] == pytest.approx(0.1)
    assert s["runway_days"] == pytest.approx(90.0)


def test_pct_rejects_non_positive_budget():
    with pytest.raises(ValueError):
        forecast.pct(10, 0)


# ---- writers ----------------------------------------------------------------------------------
def test_usage_refresh_replaces_last_35_days():
    sql = writers.usage_refresh_sql("c", "e2e_quickstart_s", "SELECT 1")
    assert "INSERT INTO `c`.`e2e_quickstart_s`.`fin_usage_daily` REPLACE WHERE" in sql
    assert "date_sub(current_date(), 35)" in sql


def test_spend_limit_refresh_overwrites_exactly_one_row():
    sql = writers.spend_limit_refresh_sql("c", "e2e_quickstart_s", 2500)
    assert sql == ("INSERT OVERWRITE `c`.`e2e_quickstart_s`.`fin_spend_limit` (budget_usd, demo_days, updated_at)\n"
                   "VALUES (2500.0, 30, current_timestamp())")
    assert writers.LIMIT_TABLE == "fin_spend_limit"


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
    for col in ("usage_date DATE", "attributed_by STRING", "budget_usd DOUBLE", "demo_days INT",
                "updated_at TIMESTAMP", "event_ts TIMESTAMP", "threshold_pct DOUBLE"):
        assert col in stmts
    assert "fin_spend_limit" in stmts and "fin_budget_plan" not in stmts
