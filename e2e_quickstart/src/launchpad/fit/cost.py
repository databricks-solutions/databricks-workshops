"""Cost math for Warehouse Fit. Estimates, never savings.

Lakehouse//RT is priced per DBU exactly like Databricks SQL for the same size and runtime. The only difference that
matters for cost is how many DBUs an hour of a given size emits. During the Beta intro discount (until 2027-01-31)
RT emits 30% fewer DBUs, so a Small RT warehouse is 12 * 0.7 = 8.4 DBU/h. The 30% was observed in a test workspace's
billing data (Dec 2026); yours may differ.
"""

from __future__ import annotations

from dataclasses import dataclass

# Nominal DBU/h per serverless SQL size (matches the DBSQL size table).
NOMINAL_DBU_PER_HOUR = {
    "2X-SMALL": 4,
    "X-SMALL": 6,
    "SMALL": 12,
    "MEDIUM": 24,
    "LARGE": 40,
    "X-LARGE": 80,
    "2X-LARGE": 144,
    "3X-LARGE": 224,
    "4X-LARGE": 320,
}
RT_INTRO_DISCOUNT = 0.30  # fraction of DBUs not emitted during the intro period
RT_INTRO_ENDS = "2027-01-31"
LIST_PRICE_USD_PER_DBU = 0.70  # Serverless SQL and Lakehouse//RT list price measured in a test workspace (AWS us-east-1, Dec 2026); yours may differ
ENGINE_SQL = "sql"
ENGINE_RT = "rt"


def _size_key(size: str | None) -> str:
    return (size or "SMALL").upper().replace("_", "-").replace(" ", "-")


def nominal_dbu_per_hour(size: str | None) -> float:
    key = _size_key(size)
    if key not in NOMINAL_DBU_PER_HOUR:
        raise ValueError(f"unknown warehouse size {size!r}")
    return float(NOMINAL_DBU_PER_HOUR[key])


def effective_dbu_per_hour(engine: str, size: str | None = "Small", *, rt_intro_discount: bool = True) -> float:
    base = nominal_dbu_per_hour(size)
    if engine == ENGINE_RT and rt_intro_discount:
        return base * (1 - RT_INTRO_DISCOUNT)
    return base


def cost_usd(dbu_per_hour: float, seconds: float, price: float = LIST_PRICE_USD_PER_DBU) -> float:
    return max(0.0, seconds) / 3600.0 * dbu_per_hour * price


@dataclass
class UptimeLedger:
    """Tracks how long each warehouse was billable. Used for the run cost and for the replay budget guard."""

    rates: dict  # engine -> effective DBU/h
    price: float = LIST_PRICE_USD_PER_DBU
    _since: dict | None = None
    _seconds: dict | None = None

    def __post_init__(self) -> None:
        self._since = {}
        self._seconds = {k: 0.0 for k in self.rates}

    def up(self, engine: str, now: float) -> None:
        self._since.setdefault(engine, now)

    def down(self, engine: str, now: float) -> None:
        since = self._since.pop(engine, None)
        if since is not None:
            self._seconds[engine] += max(0.0, now - since)

    def seconds(self, engine: str, now: float) -> float:
        extra = (now - self._since[engine]) if engine in self._since else 0.0
        return self._seconds.get(engine, 0.0) + extra

    def spent_usd(self, now: float) -> float:
        return sum(cost_usd(self.rates[e], self.seconds(e, now), self.price) for e in self.rates)


def estimate_pattern_usd(
    avg_seconds_per_call: float, calls_per_engine: int, rates: dict, *, per_call_overhead_s: float = 1.0,
    price: float = LIST_PRICE_USD_PER_DBU,
) -> float:
    """Upper-bound estimate for replaying one pattern on both engines (both warehouses billed for the whole time)."""
    seconds = (avg_seconds_per_call + per_call_overhead_s) * calls_per_engine * len(rates)
    return sum(rates.values()) / 3600.0 * seconds * price


def list_price_spend_usd(dbu: float, price: float = LIST_PRICE_USD_PER_DBU) -> float:
    return dbu * price
