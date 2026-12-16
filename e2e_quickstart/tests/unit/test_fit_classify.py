"""Warehouse Fit: classification decision rule, fit score, verdicts, percentiles, cost math."""

import pytest

from launchpad.fit import classify as C
from launchpad.fit import cost, stats


def test_percentile_linear_interpolation():
    assert stats.p50([1, 2, 3, 4]) == 2.5
    assert stats.percentile([10], 90) == 10
    assert stats.percentile([], 50) is None
    assert stats.p90(list(range(1, 11))) == pytest.approx(9.1)
    assert stats.p50([None, 5, 7]) == 6  # None ignored


def test_rt_recommended_when_clearly_faster():
    c = C.classify([100, 110, 120, 130, 140], [20, 22, 25, 26, 28])
    assert c.recommendation == C.RT_WINS
    assert c.speedup_p50 == pytest.approx(120 / 25)


def test_serverless_recommended_when_rt_errors_or_guardrail():
    c = C.classify([100, 110], [], rt_errors=2, rt_guardrail=True, rt_error_detail="QUERY_RESOURCE_LIMIT_EXCEEDED")
    assert c.recommendation == C.SQL_WINS and "QUERY_RESOURCE_LIMIT_EXCEEDED" in c.reason
    c2 = C.classify([100], [10], rt_errors=1, rt_guardrail=False, rt_error_detail="UNSUPPORTED_FEATURE")
    assert c2.recommendation == C.SQL_WINS  # any RT error blocks RT recommendation


def test_serverless_recommended_when_rt_p50_not_faster():
    assert C.classify([100, 100, 100], [115, 115, 115]).recommendation == C.SQL_WINS  # >= 1.1x
    assert C.classify([100, 100, 100], [110, 110, 110]).recommendation == C.SQL_WINS  # exactly 1.1x


def test_either_between_thresholds():
    assert C.classify([100, 100, 100], [80, 80, 80]).recommendation == C.EITHER  # 0.8x: not <= 0.67


def test_rt_requires_p90_not_worse():
    sql = [100] * 9 + [1000]  # p90 ~ 820
    rt = [20] * 9 + [5000]  # p50 20 (faster) but p90 ~ 4100 > 820
    assert C.classify(sql, rt).recommendation == C.EITHER


def test_inconclusive_without_timings():
    assert C.classify([], [10]).recommendation == C.INCONCLUSIVE
    assert C.classify([10], []).recommendation == C.INCONCLUSIVE
    assert C.classify([10, 11], [5, 5], sql_errors=1).recommendation == C.INCONCLUSIVE


def test_fit_score_bands_and_bounds():
    high = C.fit_score(p50_ms=5000, executions=5000, days=14, distinct_users=10, read_bytes_p50=10e6,
                       all_tables_managed=True)
    low = C.fit_score(p50_ms=60000, executions=3, days=14, distinct_users=1, read_bytes_p50=20e9,
                      all_tables_managed=False)
    assert high == 40 + 25 + 10 + 15 + 10
    assert low == 0 + 2 + 0 + 0 + 0
    assert 0 <= high <= 100


def test_history_verdict_already_optimized_when_no_candidate():
    v = C.history_verdict([{"label": "h_1", "recommendation": C.SQL_WINS, "executions": 10, "spend_usd": 1.0}],
                          total_executions=10, lookback_days=14)
    assert v.headline == C.OPTIMIZED


def test_history_verdict_lists_candidates_with_share_and_spend_not_savings():
    v = C.history_verdict([
        {"label": "h_a", "recommendation": C.RT_WINS, "executions": 300, "spend_usd": 12.5, "shape": "selective_lookup",
         "reason": "fast"},
        {"label": "h_b", "recommendation": C.EITHER, "executions": 100, "spend_usd": 3.0},
        {"label": "h_c", "recommendation": C.RT_WINS, "executions": 100, "spend_usd": 2.5},
    ], total_executions=1000, lookback_days=14)
    assert "2 workload" in v.headline
    assert [c["label"] for c in v.candidates] == ["h_a", "h_c"]
    assert v.candidates[0]["share_pct"] == 30.0
    assert "NOT projected savings" in v.summary and "$15.00" in v.summary


def test_history_verdict_inconclusive_when_nothing_replayed():
    v = C.history_verdict([], total_executions=5, lookback_days=14)
    assert v.headline.startswith("Inconclusive")


def test_synthetic_verdict_counts():
    rows = [{"archetype": "a", "recommendation": C.RT_WINS}, {"archetype": "b", "recommendation": C.SQL_WINS},
            {"archetype": "c", "recommendation": C.RT_WINS}]
    v = C.synthetic_verdict(rows)
    assert v.headline == "Lakehouse//RT fits 2 of 3 synthetic archetypes"
    assert "RT faster: a, c" in v.summary


# ---- cost ---------------------------------------------------------------------------------------------------
def test_effective_dbu_rates_with_rt_intro_discount():
    assert cost.effective_dbu_per_hour("sql", "Small") == 12
    assert cost.effective_dbu_per_hour("rt", "Small") == pytest.approx(8.4)
    assert cost.effective_dbu_per_hour("rt", "Small", rt_intro_discount=False) == 12
    assert cost.effective_dbu_per_hour("sql", "x-large") == 80
    with pytest.raises(ValueError):
        cost.nominal_dbu_per_hour("Gigantic")


def test_cost_usd_math():
    assert cost.cost_usd(12, 3600) == pytest.approx(12 * 0.70)
    assert cost.cost_usd(8.4, 1800) == pytest.approx(8.4 * 0.5 * 0.70)
    assert cost.cost_usd(12, -5) == 0.0


def test_uptime_ledger_tracks_intervals_and_spend():
    led = cost.UptimeLedger(rates={"sql": 12, "rt": 8.4})
    led.up("sql", 0)
    led.up("rt", 0)
    led.down("rt", 1800)
    assert led.seconds("rt", 1800) == 1800
    assert led.seconds("sql", 3600) == 3600  # still running
    assert led.spent_usd(3600) == pytest.approx(12 * 0.7 + 8.4 * 0.5 * 0.7)


def test_pattern_estimate_is_upper_bound_for_both_engines():
    est = cost.estimate_pattern_usd(2.0, 6, {"sql": 12, "rt": 8.4})
    assert est > 0
    assert est == pytest.approx((12 + 8.4) / 3600 * ((2 + 1) * 6 * 2) * 0.70)


def test_both_engines_failing_is_inconclusive_not_serverless_recommended():
    c = C.classify([], [], rt_errors=2, rt_guardrail=False, rt_error_detail="TABLE_OR_VIEW_NOT_FOUND")
    assert c.recommendation == C.INCONCLUSIVE


def test_history_verdict_carries_spend_basis():
    v = C.history_verdict([{"label": "h", "recommendation": C.RT_WINS, "executions": 5, "spend_usd": 2.0}],
                          total_executions=5, lookback_days=14, spend_basis="allocated by X")
    assert "(allocated by X)" in v.summary
