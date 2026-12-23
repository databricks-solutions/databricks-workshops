"""Spend to date, daily spend, projection and runway. Pure functions (no I/O) so they are unit-testable.

Inputs are daily USD totals as (date, usd) pairs. Billing lags a few hours, so `as_of` is normally "today" and the
most recent day is partial; the 7-day daily spend therefore uses full calendar days ending yesterday when asked.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

DEMO_DAYS = 30


def _as_date(value) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value)[:10])


def demo_day(start, as_of) -> int:
    """1-based demo day: launch day (start) is day 1. Never below 1."""
    return max(1, (_as_date(as_of) - _as_date(start)).days + 1)


def spend_to_date(daily: Iterable[tuple], as_of=None, start=None) -> float:
    """Sum of USD in [start, as_of] (both inclusive when given)."""
    lo = _as_date(start) if start is not None else None
    hi = _as_date(as_of) if as_of is not None else None
    total = 0.0
    for d, usd in daily:
        day = _as_date(d)
        if lo is not None and day < lo:
            continue
        if hi is not None and day > hi:
            continue
        total += float(usd or 0.0)
    return round(total, 6)


def trailing_daily_spend(daily: Iterable[tuple], as_of, days: int = 7) -> float:
    """Average USD/day over the `days` calendar days ending on `as_of` (inclusive)."""
    if days <= 0:
        raise ValueError("days must be positive")
    hi = _as_date(as_of)
    lo = hi - dt.timedelta(days=days - 1)
    return round(spend_to_date(daily, as_of=hi, start=lo) / days, 6)


def project_total(spend: float, daily_spend: float, day: int, demo_days: int = DEMO_DAYS) -> float:
    """Spend projected to the end of the demo at the current daily spend."""
    remaining_days = max(0, int(demo_days) - int(day))
    return round(float(spend) + float(daily_spend) * remaining_days, 6)


def runway_days(budget_usd: float, spend: float, daily_spend: float) -> float | None:
    """Days of spend limit left at the current daily spend; None when nothing is being spent."""
    if daily_spend <= 0:
        return None
    remaining = float(budget_usd) - float(spend)
    return round(max(0.0, remaining / daily_spend), 2)


def pct(value: float, budget_usd: float) -> float:
    if not budget_usd or budget_usd <= 0:
        raise ValueError("budget_usd must be positive")
    return round(float(value) / float(budget_usd), 6)


def summarize(daily: list[tuple], budget_usd: float, start, as_of, demo_days: int = DEMO_DAYS) -> dict:
    """All headline numbers for the dashboard / guard in one place."""
    day = demo_day(start, as_of)
    spent = spend_to_date(daily, as_of=as_of, start=start)
    daily_spend = trailing_daily_spend(daily, as_of, 7)
    projected = project_total(spent, daily_spend, day, demo_days)
    return {
        "as_of": _as_date(as_of).isoformat(),
        "start": _as_date(start).isoformat(),
        "demo_day": day,
        "demo_days": demo_days,
        "budget_usd": float(budget_usd),
        "spend_usd": spent,
        "remaining_usd": round(float(budget_usd) - spent, 6),
        "daily_spend_7d_usd": daily_spend,
        "projected_usd": projected,
        "spend_pct": pct(spent, budget_usd),
        "projected_pct": pct(projected, budget_usd),
        "runway_days": runway_days(budget_usd, spent, daily_spend),
    }
