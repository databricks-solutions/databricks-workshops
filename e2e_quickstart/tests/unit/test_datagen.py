"""Unit tests for the synthetic data generator's pure-Python helpers (no Spark)."""

import datetime as dt

import pytest

from launchpad.datagen import core, text, vocab

D = dt.date(2026, 12, 9)


def test_unit_is_deterministic_and_in_range():
    a = core.unit("orders", "2026-12-09", 1)
    b = core.unit("orders", "2026-12-09", 1)
    assert a == b
    assert 0.0 <= a < 1.0
    assert core.unit("orders", "2026-12-09", 2) != a


def test_day_multiplier_deterministic_and_plausible():
    assert core.day_multiplier(D) == core.day_multiplier(D)
    vals = [core.day_multiplier(D + dt.timedelta(days=k)) for k in range(0, 60)]
    mean = sum(vals) / len(vals)
    assert 0.8 < mean < 1.3
    # Saturdays are busier than Mondays (weekday factor dominates the noise)
    sat = dt.date(2026, 12, 12)
    mon = dt.date(2026, 12, 14)
    assert sat.weekday() == 5 and mon.weekday() == 0
    assert core.day_multiplier(sat) > core.day_multiplier(mon)


def test_customers_total_grows_monotonically():
    totals = [core.customers_total(core.EPOCH + dt.timedelta(days=k), 1.0) for k in range(0, 800, 40)]
    assert totals == sorted(totals)
    assert core.customers_total(core.EPOCH, 1.0) == core.CUSTOMER_BASE
    assert core.customers_total(core.EPOCH + dt.timedelta(days=5000), 1.0) == core.CUSTOMER_BASE + core.CUSTOMER_GROWTH


def test_scale_scales_volumes():
    assert core.orders_on(D, 0.5) < core.orders_on(D, 1.0) < core.orders_on(D, 2.0)
    assert core.sessions_on(D, 0.5) < core.sessions_on(D, 1.0)
    assert core.customers_total(D, 2.0) == 2 * core.customers_total(D, 1.0) or abs(
        core.customers_total(D, 2.0) - 2 * core.customers_total(D, 1.0)) <= 1


def test_day_offset_is_cumulative_and_unique():
    d1 = D
    d2 = D + dt.timedelta(days=1)
    off1 = core.day_offset("orders", d1, 1.0)
    off2 = core.day_offset("orders", d2, 1.0)
    assert off2 - off1 == core.orders_on(d1, 1.0)
    assert core.day_offset("orders", core.EPOCH, 1.0) == 0


def test_emit_days_history_and_increment():
    run = dt.date(2026, 12, 10)
    hist = core.emit_days("history", run, 3)
    assert hist == [dt.date(2026, 12, 7), dt.date(2026, 12, 8), dt.date(2026, 12, 9)]
    assert core.emit_days("increment", run, 90) == [run]
    with pytest.raises(ValueError):
        core.emit_days("bogus", run, 3)


def test_days_to_entity_skip_respects_force():
    days = [dt.date(2026, 12, 1), dt.date(2026, 12, 2)]
    existing = {"2026-12-01"}
    assert core.days_to_entity_skip(existing, days, force=False) == [dt.date(2026, 12, 2)]
    assert core.days_to_entity_skip(existing, days, force=True) == days


def test_first_day_customers_start_from_zero_only_on_first_history_day():
    first = dt.date(2026, 12, 1)
    lo, hi, prev = core.cust_range_for_day(first, 1.0, first)
    assert lo == 0 and hi == core.customers_total(first, 1.0)
    d2 = first + dt.timedelta(days=1)
    lo2, hi2, prev2 = core.cust_range_for_day(d2, 1.0, first)
    assert lo2 == prev2 == core.customers_total(first, 1.0)
    assert hi2 >= lo2


def test_parse_run_date():
    assert core.parse_run_date("2026-12-09") == dt.date(2026, 12, 9)
    assert core.parse_run_date("", today=dt.date(2026, 1, 2)) == dt.date(2026, 1, 2)


def test_scenarios_validated_and_increment_only():
    assert core.check_scenario("increment", "revenue_dip") == "revenue_dip"
    assert core.check_scenario("increment", "") == "normal"
    with pytest.raises(ValueError):
        core.check_scenario("increment", "unknown")
    with pytest.raises(ValueError):
        core.check_scenario("history", "dq_spike")


def test_store_rows_cover_60_physical_and_online():
    rows = core.store_rows()
    ids = [r["store_id"] for r in rows]
    assert len(rows) == core.PHYSICAL_STORES + 1
    assert ids[0] == "S001" and ids[-1] == "S000"
    assert len(set(ids)) == len(ids)
    assert {r["store_type"] for r in rows} == {"flagship", "standard", "outlet", "online"}


def test_vocab_weights_are_consistent():
    total = sum(v[0] for v in vocab.CATEGORIES.values())
    assert abs(total - 1.0) < 1e-9
    for name, pairs in [("segments", vocab.SEGMENTS), ("loyalty", vocab.LOYALTY_TIERS),
                        ("payment", vocab.PAYMENT_METHODS), ("devices", vocab.DEVICES),
                        ("referrers", vocab.REFERRERS), ("ticket_categories", vocab.TICKET_CATEGORIES),
                        ("ticket_priorities", vocab.TICKET_PRIORITIES), ("ticket_channels", vocab.TICKET_CHANNELS)]:
        assert abs(sum(w for _, w in pairs) - 1.0) < 1e-9, name


def test_weighted_choice_picks_values_from_pairs():
    pairs = [("a", 0.5), ("b", 0.5)]
    assert core.weighted_choice(0.0, pairs) == "a"
    assert core.weighted_choice(0.99, pairs) == "b"


def test_ticket_bank_has_every_kind_and_key_with_full_size():
    bank = text.bank_dict()
    for kind in ("open", "close", "issue", "issue2", "ask", "subject"):
        assert kind in bank
    for cat in text.CATEGORIES:
        for kind in ("issue", "issue2", "ask", "subject"):
            assert len(bank[kind][cat]) == text.BANK_SIZE
            assert all(isinstance(t, str) and t for t in bank[kind][cat])
    for sent in text.SENTIMENTS:
        for kind in ("open", "close"):
            assert len(bank[kind][sent]) == text.BANK_SIZE


def test_ticket_bank_placeholders_are_known():
    allowed = {"{product}", "{order}", "{first}"}
    import re
    for r in text.bank_rows():
        for ph in re.findall(r"\{[a-z_]+\}", r["txt"]):
            assert ph in allowed, (ph, r)


def test_render_ticket_fills_placeholders_and_has_2_to_5_sentences():
    idx = {"open": 1, "issue": 2, "issue2": 3, "ask": 4, "close": 5, "subject": 6}
    subject, body = text.render_ticket("shipping", "negative", idx, "Trail Runner", "O0000000001", "Olivia",
                                       include_issue2=True, include_close=True)
    assert "{" not in body and "{" not in subject
    assert "O0000000001" in body or "Trail Runner" in body
    sentences = [s for s in body.replace("? ", "?|").replace(". ", ".|").replace("! ", "!|").split("|") if s.strip()]
    assert 3 <= len(sentences) <= 5
    _, minimal = text.render_ticket("sizing", "neutral", idx, "Trail Runner", "O1", "Olivia",
                                    include_issue2=False, include_close=False)
    assert len(minimal) < len(body)


def test_render_ticket_is_deterministic():
    idx = {"open": 0, "issue": 0, "issue2": 0, "ask": 0, "close": 0, "subject": 0}
    a = text.render_ticket("billing", "positive", idx, "P", "O", "F", True, False)
    b = text.render_ticket("billing", "positive", idx, "P", "O", "F", True, False)
    assert a == b


@pytest.mark.parametrize("cat", text.CATEGORIES)
def test_every_category_has_distinct_issue_sentences(cat):
    issues = text.bank_dict()["issue"][cat]
    assert len(set(issues)) >= 6


def test_scenario_run_date_moves_to_next_day_without_data():
    today = dt.date(2026, 12, 10)
    filled = {today, today + dt.timedelta(days=1)}
    has = lambda d: d in filled  # noqa: E731
    # data-changing scenario on a day that already has data -> first empty day after it
    assert core.scenario_run_date("increment", "revenue_dip", today, False, has) == today + dt.timedelta(days=2)
    # empty day -> unchanged
    assert core.scenario_run_date("increment", "dq_spike", today + dt.timedelta(days=5), False, has) == today + dt.timedelta(days=5)
    # normal / outage / force / history never shift
    for mode, scen, force in (("increment", "normal", False), ("increment", "outage", False),
                              ("increment", "revenue_dip", True), ("history", "normal", False)):
        assert core.scenario_run_date(mode, scen, today, force, has) == today
    # bounded look-ahead
    assert core.scenario_run_date("increment", "sentiment_spike", today, False, lambda d: True, max_shift=3) == today + dt.timedelta(days=3)


def test_placed_days_clamped_to_history_start():
    sg = core
    first = dt.date(2026, 9, 11)
    hist = [first + dt.timedelta(days=k) for k in range(90)]
    # history: no orders placed before the first history day (no partial days before the window)
    assert min(sg.placed_days(hist, min_placed=first)) == first
    assert max(sg.placed_days(hist, min_placed=first)) == hist[-1]
    # unclamped keeps the lifecycle look-back
    assert min(sg.placed_days(hist)) == first - dt.timedelta(days=core.LIFECYCLE_WINDOW_DAYS)
    # increment: orders placed in the previous LIFECYCLE_WINDOW_DAYS still get their later events
    day = dt.date(2026, 12, 10)
    inc = sg.placed_days([day], min_placed=None)
    assert inc[0] == day - dt.timedelta(days=core.LIFECYCLE_WINDOW_DAYS) and inc[-1] == day
    assert len(inc) == core.LIFECYCLE_WINDOW_DAYS + 1


def test_return_rates_by_category_average_to_overall_rate():
    w = {k: v[0] for k, v in vocab.CATEGORIES.items()}
    assert set(vocab.RETURN_RATE_BY_CATEGORY) == set(w)
    avg = sum(w[k] * r for k, r in vocab.RETURN_RATE_BY_CATEGORY.items()) / sum(w.values())
    assert 0.042 <= avg <= 0.050
    assert max(vocab.RETURN_RATE_BY_CATEGORY.values()) >= 3 * min(vocab.RETURN_RATE_BY_CATEGORY.values())
