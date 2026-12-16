"""Pure-Python planning helpers for the synthetic generator (no Spark; Python 3.10 compatible).

Everything here is a deterministic function of (SEED, date, scale), so re-running history or an increment for
the same day reproduces identical rows. Spark code (spark_gen.py) uses the same constants and offsets.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math

from . import vocab

SEED = 20260401
EPOCH = dt.date(2025, 1, 1)

CUSTOMER_BASE = 70_000          # customers that exist at EPOCH (x scale)
CUSTOMER_GROWTH = 30_000        # extra customers signing up over GROWTH_DAYS (x scale)
GROWTH_DAYS = 730
ORDERS_PER_DAY = 13_000         # x scale x day_multiplier
SESSIONS_PER_DAY = 70_000       # clickstream sessions (~200K events/day at scale 1)
TICKETS_PER_DAY = 330
PRODUCTS = 2_500                # not scaled
PHYSICAL_STORES = 60            # not scaled
LIFECYCLE_WINDOW_DAYS = 15      # an order placed on day e can produce transitions up to e+15
TICKET_ORDER_WINDOW_DAYS = 20   # tickets reference orders placed in the previous 20 days
LATE_EVENTS_PER_RUN = 60        # increment: late-arriving clickstream sessions for run_date-1

# Increment-only scenarios (mission M7 alert demos). They change only the run_date slice and never the global
# id offsets, so every other day stays identical across scenarios.
SCENARIOS = ("normal", "revenue_dip", "dq_spike", "sentiment_spike", "outage")
REVENUE_DIP_KEEP = 0.45         # share of run_date orders/sessions kept
DQ_ORDER_RATE = 0.08            # share of run_date orders that get bad data
DQ_EMAIL_RATE = 0.05            # invalid-email rate for customers emitted on run_date (normal: 0.3%)
DEFAULT_EMAIL_RATE = 0.003
SENTIMENT_SPIKE_MULT = 3        # total ticket volume multiplier on run_date
SPIKE_ID_BASE = 900_000_000     # extra scenario tickets get their own id range


def unit(*parts) -> float:
    """Deterministic float in [0, 1) from arbitrary parts (sha256)."""
    raw = "|".join(str(p) for p in (SEED,) + tuple(parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / 2.0 ** 64


def day_multiplier(d: dt.date) -> float:
    """Weekday x seasonal x holiday x small noise. Mean close to 1.0."""
    weekday = {0: 0.90, 1: 0.95, 2: 1.00, 3: 1.00, 4: 1.10, 5: 1.30, 6: 1.20}[d.weekday()]
    doy = d.timetuple().tm_yday
    season = 1.0 + 0.15 * math.sin(2.0 * math.pi * (doy - 80) / 365.0)
    holiday = 1.4 if ((d.month == 11 and d.day >= 20) or (d.month == 12 and d.day <= 24)) else 1.0
    noise = 1.0 + 0.06 * (2.0 * unit("day-noise", d.isoformat()) - 1.0)
    return weekday * season * holiday * noise


def customers_total(d: dt.date, scale: float) -> int:
    """Number of customers that exist at the end of day d (ids 1..total)."""
    days = min(GROWTH_DAYS, max(0, (d - EPOCH).days))
    return int(round(scale * (CUSTOMER_BASE + CUSTOMER_GROWTH * days / GROWTH_DAYS)))


def customer_base(scale: float) -> int:
    return int(round(scale * CUSTOMER_BASE))


def orders_on(d: dt.date, scale: float) -> int:
    return max(1, int(round(ORDERS_PER_DAY * scale * day_multiplier(d))))


def sessions_on(d: dt.date, scale: float) -> int:
    return max(1, int(round(SESSIONS_PER_DAY * scale * day_multiplier(d))))


def tickets_on(d: dt.date, scale: float) -> int:
    return max(1, int(round(TICKETS_PER_DAY * scale * (0.6 + 0.4 * day_multiplier(d)))))


_COUNTS = {"orders": orders_on, "sessions": sessions_on, "tickets": tickets_on}


def day_offset(kind: str, d: dt.date, scale: float) -> int:
    """Number of records of `kind` generated on days before d (since EPOCH). Gives globally unique id ranges."""
    fn = _COUNTS[kind]
    total = 0
    cur = EPOCH
    while cur < d:
        total += fn(cur, scale)
        cur += dt.timedelta(days=1)
    return total


def emit_days(mode: str, run_date: dt.date, history_days: int) -> list[dt.date]:
    """Days a run writes. history: [run_date - history_days, run_date - 1]; increment: [run_date]."""
    if mode == "increment":
        return [run_date]
    if mode == "history":
        return [run_date - dt.timedelta(days=k) for k in range(history_days, 0, -1)]
    raise ValueError(f"mode must be 'history' or 'increment', got {mode!r}")


def placed_days(emit_days: list[dt.date], min_placed: dt.date | None = None) -> list[dt.date]:
    """Days whose orders can have a lifecycle event (placed/shipped/delivered/returned) on one of `emit_days`:
    up to LIFECYCLE_WINDOW_DAYS before the first emitted day. `min_placed` (history mode: the first history day)
    drops orders placed before the data starts — otherwise their late events would create partial days before the
    window (a ramp at the left edge of every trend chart)."""
    lo, hi = min(emit_days), max(emit_days)
    days = [lo - dt.timedelta(days=LIFECYCLE_WINDOW_DAYS - k)
            for k in range(0, (hi - lo).days + LIFECYCLE_WINDOW_DAYS + 1)]
    return [d for d in days if min_placed is None or d >= min_placed]


def first_history_day(run_date: dt.date, history_days: int) -> dt.date:
    return run_date - dt.timedelta(days=history_days)


def check_scenario(mode: str, scenario: str) -> str:
    scenario = (scenario or "normal").strip().lower()
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    if scenario != "normal" and mode != "increment":
        raise ValueError("scenarios apply to mode=increment only")
    return scenario


SCENARIO_MAX_SHIFT_DAYS = 7


def scenario_run_date(mode: str, scenario: str, run_date: dt.date, force: bool, has_data, max_shift: int = SCENARIO_MAX_SHIFT_DAYS) -> dt.date:
    """Day a scenario is written to. Missions run a scenario after the scheduled run already wrote today's data;
    rewriting that day would not show (the pipeline's CDC keeps the rows already ingested), so a data-changing
    scenario moves to the next day without data (at most ``max_shift`` days ahead). ``has_data(day) -> bool``."""
    if mode != "increment" or scenario in ("normal", "outage") or force:
        return run_date
    probe = run_date
    while has_data(probe) and (probe - run_date).days < max_shift:
        probe = probe + dt.timedelta(days=1)
    return probe


def parse_run_date(value: str | None, today: dt.date | None = None) -> dt.date:
    if not value or not str(value).strip():
        return today or dt.datetime.now(dt.timezone.utc).date()
    return dt.date.fromisoformat(str(value).strip()[:10])


def days_to_entity_skip(existing: set[str], days: list[dt.date], force: bool) -> list[dt.date]:
    """Filter days that already have a _SUCCESS marker (idempotency) unless force is set."""
    if force:
        return list(days)
    return [d for d in days if d.isoformat() not in existing]


def cust_range_for_day(d: dt.date, scale: float, first_day: dt.date) -> tuple[int, int, int]:
    """(lo, hi, prev_total): signup ids are lo+1..hi. On the first emitted day all pre-history customers are
    emitted as UPSERTs, so lo=0 there."""
    hi = customers_total(d, scale)
    prev = customers_total(d - dt.timedelta(days=1), scale)
    lo = 0 if d == first_day else prev
    return lo, hi, prev


def weighted_choice(u: float, pairs: list[tuple[str, float]]) -> str:
    """Pick a value from [(value, weight)] given u in [0,1)."""
    total = sum(w for _, w in pairs)
    acc = 0.0
    for value, weight in pairs:
        acc += weight / total
        if u < acc:
            return value
    return pairs[-1][0]


# ---- product & store catalog (python mirror used for tests and the store snapshot) ----------
def store_rows() -> list[dict]:
    """60 physical stores (S001..S060) across the 30 cities, plus S000 = online."""
    rows = []
    for i in range(1, PHYSICAL_STORES + 1):
        city, state, region, lat, lon, _zip = vocab.CITIES[(i - 1) % len(vocab.CITIES)]
        if i <= 4:
            stype = "flagship"
        elif i in vocab.OUTLET_INDEXES:
            stype = "outlet"
        else:
            stype = "standard"
        rows.append({
            "store_id": f"S{i:03d}",
            "store_name": f"Lakeshore {city} {stype.title()}",
            "store_type": stype,
            "city": city,
            "state": state,
            "region": region,
            "latitude": lat,
            "longitude": lon,
            "open_date": f"{2014 + (i % 9)}-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}",
        })
    rows.append({
        "store_id": "S000", "store_name": "Lakeshore Online", "store_type": "online", "city": "Online",
        "state": "NA", "region": "Online", "latitude": None, "longitude": None, "open_date": "2014-01-01",
    })
    return rows
