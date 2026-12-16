"""Classification, fit score, and overall verdict. Pure functions over timing samples."""

from __future__ import annotations

from dataclasses import dataclass, field

from .stats import p50, p90

RT_WINS = "RT recommended"
SQL_WINS = "Serverless SQL recommended"
EITHER = "Either"
NOT_REPLAYED = "Not replayed"
NOT_ELIGIBLE = "Not eligible for RT"
INCONCLUSIVE = "Inconclusive"
NOT_DATA = "Not a data workload"

RT_MAX_P50_RATIO = 0.67  # RT p50 must be at most 2/3 of SQL p50
SQL_MIN_P50_RATIO = 1.10  # RT p50 at or above 1.1x SQL p50 favours Serverless SQL


@dataclass
class Classification:
    recommendation: str
    reason: str
    sql_p50_ms: float | None = None
    rt_p50_ms: float | None = None
    sql_p90_ms: float | None = None
    rt_p90_ms: float | None = None
    speedup_p50: float | None = None
    extra: dict = field(default_factory=dict)


def classify(
    sql_ms: list[float],
    rt_ms: list[float],
    *,
    rt_errors: int = 0,
    rt_guardrail: bool = False,
    rt_error_detail: str | None = None,
    sql_errors: int = 0,
) -> Classification:
    """Apply the Warehouse Fit decision rule to one query or one pattern.

    RT recommended:      RT p50 <= 0.67 x SQL p50 AND RT p90 <= SQL p90 AND no RT errors.
    Serverless recommended: RT errors / guardrail hit, OR RT p50 >= 1.1 x SQL p50.
    Either:              everything else with timings on both engines.
    """
    s50, s90 = p50(sql_ms), p90(sql_ms)
    r50, r90 = p50(rt_ms), p90(rt_ms)
    base = dict(sql_p50_ms=s50, rt_p50_ms=r50, sql_p90_ms=s90, rt_p90_ms=r90,
                speedup_p50=(s50 / r50) if (s50 and r50) else None)
    if rt_errors or rt_guardrail:
        what = rt_error_detail or ("guardrail" if rt_guardrail else "error")
        if not sql_ms:
            return Classification(INCONCLUSIVE, f"Lakehouse//RT failed ({what}) and Serverless SQL did not complete "
                                  "the statement", **base)
        return Classification(SQL_WINS, f"Lakehouse//RT failed ({what}); Serverless SQL runs it", **base)
    if s50 is None or r50 is None:
        return Classification(INCONCLUSIVE, "not enough successful timings on both engines", **base)
    if sql_errors:
        return Classification(INCONCLUSIVE, "Serverless SQL errored on some runs", **base)
    if r50 >= SQL_MIN_P50_RATIO * s50 * (1 - 1e-9):  # tolerance for float boundary (1.1 * 100 > 110)
        return Classification(
            SQL_WINS, f"RT p50 {r50:.0f} ms is not faster than Serverless SQL p50 {s50:.0f} ms", **base
        )
    if r50 <= RT_MAX_P50_RATIO * s50 and (r90 is not None and s90 is not None and r90 <= s90):
        return Classification(
            RT_WINS,
            f"RT p50 {r50:.0f} ms vs {s50:.0f} ms ({s50 / r50:.1f}x) and p90 no worse",
            **base,
        )
    return Classification(
        EITHER, f"RT p50 {r50:.0f} ms vs {s50:.0f} ms; not enough gap to prefer one", **base
    )


# ---- Layer C: fit score -----------------------------------------------------------------------------------
def fit_score(
    *,
    p50_ms: float | None,
    executions: int,
    days: float,
    distinct_users: int,
    read_bytes_p50: float | None,
    all_tables_managed: bool | None,
) -> int:
    """0-100 score for 'is moving this worth it'. Eligibility is separate (Layer A)."""
    score = 0
    if p50_ms is not None:
        s = p50_ms / 1000.0
        if 3 <= s < 12:
            score += 40  # sweet spot from field guidance
        elif 1 <= s < 3:
            score += 25
        elif 12 <= s < 30:
            score += 15
        elif s < 1:
            score += 20
    per_day = executions / max(days, 1e-9)
    if per_day >= 100:
        score += 25
    elif per_day >= 20:
        score += 15
    elif per_day >= 5:
        score += 8
    else:
        score += 2
    if distinct_users >= 3:
        score += 10
    if read_bytes_p50 is not None:
        if read_bytes_p50 < 100e6:
            score += 15
        elif read_bytes_p50 < 1e9:
            score += 8
    if all_tables_managed is True:
        score += 10
    elif all_tables_managed is None:
        score += 4
    return min(100, score)


# ---- Verdict -----------------------------------------------------------------------------------------------
@dataclass
class Verdict:
    headline: str
    summary: str
    candidates: list = field(default_factory=list)  # dicts: label, share, spend_usd, recommendation


OPTIMIZED = "Your warehouse selection is already optimized"


def history_verdict(patterns: list[dict], total_executions: int, lookback_days: float,
                    spend_basis: str = "") -> Verdict:
    """patterns: dicts with keys label, recommendation, executions, spend_usd (list price, allocated), reason."""
    replayed = [p for p in patterns if p.get("recommendation") in (RT_WINS, SQL_WINS, EITHER)]
    candidates = [p for p in patterns if p.get("recommendation") == RT_WINS]
    if not replayed:
        return Verdict(
            "Inconclusive: nothing could be replayed on both engines",
            f"{total_executions} SELECTs analysed over {lookback_days:g} days, but no eligible pattern ran on both "
            "warehouses. Re-run with replay enabled or widen the lookback.",
        )
    if not candidates:
        return Verdict(
            OPTIMIZED,
            f"Of the {len(replayed)} replayed workload patterns, none ran at least 1.5x faster on Lakehouse//RT "
            "without a regression on p90. Keep your current warehouse choice.",
        )
    rows = []
    for c in sorted(candidates, key=lambda x: -x.get("executions", 0)):
        share = (c.get("executions", 0) / total_executions * 100) if total_executions else 0.0
        rows.append({
            "label": c["label"], "shape": c.get("shape"), "share_pct": round(share, 1),
            "spend_usd": c.get("spend_usd"), "recommendation": c["recommendation"],
            "reason": c.get("reason", ""),
        })
    total_spend = sum((r["spend_usd"] or 0) for r in rows)
    return Verdict(
        f"{len(candidates)} workload pattern(s) fit Lakehouse//RT",
        f"{len(candidates)} of {len(replayed)} replayed patterns are faster on Lakehouse//RT. They account for "
        f"{sum(r['share_pct'] for r in rows):.1f}% of captured SELECT volume and about ${total_spend:,.2f} of "
        f"current list-price SQL warehouse spend{(' (' + spend_basis + ')') if spend_basis else ''}. This is "
        "current spend that could move, NOT projected savings: savings depend on how much smaller or fewer "
        "warehouses you then need.",
        rows,
    )


def synthetic_verdict(archetypes: list[dict]) -> Verdict:
    rt = [a for a in archetypes if a["recommendation"] == RT_WINS]
    sql = [a for a in archetypes if a["recommendation"] == SQL_WINS]
    either = [a for a in archetypes if a["recommendation"] == EITHER]
    head = f"Lakehouse//RT fits {len(rt)} of {len(archetypes)} synthetic archetypes"
    summary = (
        "RT faster: " + (", ".join(a["archetype"] for a in rt) or "none") + ". "
        "Serverless SQL required or faster: " + (", ".join(a["archetype"] for a in sql) or "none") + ". "
        "Either: " + (", ".join(a["archetype"] for a in either) or "none") + "."
    )
    return Verdict(head, summary, [dict(a) for a in rt])
