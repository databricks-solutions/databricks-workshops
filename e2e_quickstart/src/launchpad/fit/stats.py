"""Small, dependency-free statistics helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default). q in [0, 100]."""
    xs = sorted(float(v) for v in values if v is not None and not math.isnan(float(v)))
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (q / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def p50(values: Iterable[float]) -> float | None:
    return percentile(values, 50)


def p90(values: Iterable[float]) -> float | None:
    return percentile(values, 90)


def p95(values: Iterable[float]) -> float | None:
    return percentile(values, 95)


def p99(values: Iterable[float]) -> float | None:
    return percentile(values, 99)


def fmt_ms(v: float | None) -> str:
    if v is None:
        return "–"
    if v >= 1000:
        return f"{v / 1000:.2f} s"
    return f"{v:.0f} ms"


def ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b in (None, 0):
        return None
    return a / b
