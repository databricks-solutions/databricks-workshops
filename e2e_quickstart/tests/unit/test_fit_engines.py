"""Warehouse Fit: error mapping, FitParams parsing, synthetic suite shape."""

import pytest

from launchpad.fit import engines as E
from launchpad.fit import synthetic as S
from launchpad.fit.runner import FitParams


@pytest.mark.parametrize("code, msg, status, kind", [
    ("QUERY_RESOURCE_LIMIT_EXCEEDED", "too big", "FAILED", "guardrail"),
    ("QUERY_EXECUTION_TIMEOUT_EXCEEDED", "", "FAILED", "guardrail"),
    ("UNSUPPORTED_FEATURE", "Regex unsupported", "FAILED", "unsupported"),
    (None, "SQLSTATE: 0A000 something", "FAILED", "unsupported"),
    ("TABLE_OR_VIEW_NOT_FOUND", "no table", "FAILED", "access"),
    ("PERMISSION_DENIED", "denied", "FAILED", "access"),
    (None, "[SQLSTATE 42501] Permission denied", "FAILED", "access"),
    (None, "syntax error", "FAILED", "error"),
    ("BAD_REQUEST", "[TABLE_OR_VIEW_NOT_FOUND] The table or view `x` cannot be found", "FAILED", "access"),
    ("BAD_REQUEST", "[UNSUPPORTED_FEATURE] Function `event_log` is not supported", "FAILED", "unsupported"),
    ("BAD_REQUEST", "[QUERY_RESOURCE_LIMIT_EXCEEDED] too much shuffle", "FAILED", "guardrail"),
    (None, None, "SUCCEEDED", "ok"),
    (None, None, "TIMEOUT", "timeout"),
])
def test_error_mapping(code, msg, status, kind):
    assert E.classify_error(code, msg, status) == kind


def test_fit_params_parsing_and_validation():
    p = FitParams.from_widgets({"mode": "BOTH", "quick": "true", "lookback_days": "14", "max_patterns": "10",
                                "source_warehouse_ids": "a, b,,", "replay": "false", "max_replay_usd": "3"})
    assert p.mode == "both" and p.quick is True and p.replay is False
    assert p.source_warehouse_ids == ["a", "b"]
    assert p.reps == 3 and p.conc_seconds <= 15
    q = FitParams.from_widgets({})
    assert q.mode == "synthetic" and q.reps == 7 and q.replay is True
    with pytest.raises(ValueError):
        FitParams.from_widgets({"mode": "nope"})
    with pytest.raises(ValueError):
        FitParams.from_widgets({"lookback_days": "400"})


def test_suite_has_at_least_twelve_archetypes_covering_every_category():
    suite = S.build_suite("`c`.`s`")
    assert len(suite) >= 12
    cats = {a.category for a in suite}
    assert cats == {"point_lookup", "selective_filter", "dashboard_tile", "metric_view", "medium_join",
                    "large_scan", "heavy_shuffle", "heavy_window"}
    names = [a.name for a in suite]
    assert len(names) == len(set(names))


def test_archetype_sql_uses_prefix_and_keys():
    suite = {a.name: a for a in S.build_suite("`c`.`s`")}
    sql = suite["point_customer_360"].build("`c`.`s`", {"customer_id": "C0000042"})
    assert "`c`.`s`.gold_customer_360" in sql and "'C0000042'" in sql
    assert "MEASURE(Revenue)" in suite["metric_view_revenue_by_region"].build("`c`.`s`", {})


def test_draw_keys_uses_only_needed_samples():
    import random

    samples = {"customer_id": ["a", "b"], "order_id": ["o1"]}
    keys = S.draw_keys(samples, random.Random(0), ("customer_id",))
    assert set(keys) == {"customer_id"} and keys["customer_id"] in ("a", "b")
