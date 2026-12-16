"""The budget plan from DEMO.md §5 as data.

Each bucket is a share of `budget_usd` (the $1,000 reference plan scales linearly) and maps to the modules whose
attributed spend counts against it. `daily_plan()` gives the burn-down line: one-time launch spend lands on day 1,
the reserve is held back until day 30, every other bucket is linear over the demo.
"""

from __future__ import annotations

from dataclasses import dataclass

REFERENCE_BUDGET_USD = 1000.0
DEMO_DAYS = 30


@dataclass(frozen=True)
class Bucket:
    key: str
    label: str
    plan_usd: float  # at the $1,000 reference budget
    modules: tuple[str, ...]
    shape: str  # "launch" (day 1), "linear" (days 1..30), "reserve" (day 30)


PLAN_BUCKETS: tuple[Bucket, ...] = (
    Bucket("launch", "Launch (one-time)", 35, ("foundation", "ingest"), "launch"),
    # The launch's pipeline run (incl. the one-time AI Functions backfill, ≈ $28) is pipeline usage, so it counts here:
    # this bucket starts ahead of its line on day 1 (docs/BUDGET.md).
    Bucket("heartbeat", "Platform heartbeat (daily job, pipeline, guard)", 60,
           ("jobs", "pipeline", "finops", "fit"), "linear"),
    Bucket("warehousing", "Warehousing: SQL / BI / Genie time", 280, ("warehousing",), "linear"),
    Bucket("realtime", "Lakehouse//RT", 110, ("realtime",), "linear"),
    Bucket("lakebase", "Lakebase", 40, ("lakebase",), "linear"),
    Bucket("apps", "Apps", 75, ("app",), "linear"),
    Bucket("ai", "AI (AI Functions, FMAPI, Genie, Genie Code)", 160, ("ai", "genie"), "linear"),
    Bucket("double_clicks", "Double-clicks (time-boxed)", 100, ("optional",), "linear"),
    Bucket("reserve", "Reserve", 140, (), "reserve"),
)

_REFERENCE_TOTAL = sum(b.plan_usd for b in PLAN_BUCKETS)
assert abs(_REFERENCE_TOTAL - REFERENCE_BUDGET_USD) < 1e-9, _REFERENCE_TOTAL

# modules not listed above (e.g. 'unattributed') count against the reserve.
_MODULE_TO_BUCKET = {m: b.key for b in PLAN_BUCKETS for m in b.modules}


def bucket_for_module(module: str | None) -> str:
    return _MODULE_TO_BUCKET.get((module or "").lower(), "reserve")


def scaled_plan(budget_usd: float) -> list[dict]:
    """Bucket rows with planned USD scaled to `budget_usd`."""
    factor = float(budget_usd) / REFERENCE_BUDGET_USD
    return [
        {
            "bucket": b.key,
            "label": b.label,
            "modules": ",".join(b.modules),
            "shape": b.shape,
            "planned_usd": round(b.plan_usd * factor, 6),
            "plan_pct": round(b.plan_usd / REFERENCE_BUDGET_USD, 6),
        }
        for b in PLAN_BUCKETS
    ]


def bucket_cumulative(bucket: Bucket, day: int, budget_usd: float, demo_days: int = DEMO_DAYS) -> float:
    """Planned cumulative USD for one bucket at the end of demo day `day` (0 = before launch)."""
    total = bucket.plan_usd * float(budget_usd) / REFERENCE_BUDGET_USD
    d = max(0, int(day))
    if bucket.shape == "launch":
        return total if d >= 1 else 0.0
    if bucket.shape == "reserve":
        return total if d >= demo_days else 0.0
    return total * min(d, demo_days) / demo_days


def daily_plan(budget_usd: float, demo_days: int = DEMO_DAYS) -> list[dict]:
    """Rows (bucket, day_index, planned_cumulative_usd) for day 0..demo_days, plus a TOTAL bucket per day."""
    rows: list[dict] = []
    for day in range(0, demo_days + 1):
        total = 0.0
        for b in PLAN_BUCKETS:
            cum = bucket_cumulative(b, day, budget_usd, demo_days)
            total += cum
            rows.append({"bucket": b.key, "day_index": day, "planned_cumulative_usd": round(cum, 6)})
        rows.append({"bucket": "TOTAL", "day_index": day, "planned_cumulative_usd": round(total, 6)})
    return rows
