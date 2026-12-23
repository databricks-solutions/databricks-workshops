"""Store traffic (steady pace only): a steady trickle of orders into Lakebase during store hours.

Steady pace keeps the platform running like production between your sessions. It is set with the Quickstart pace
setting (state["pace"]; START_HERE or the pace CLI). With steady pace the app stays on and takes about ORDERS_PER_HOUR
orders an hour between the pace's start and end hour, in its time zone. The hourly pulse job exports them to Delta,
runs the pipeline and checks the live-orders alert. Orders go through the same `orders.place` path as the Live orders
page.

Traffic is not user activity: it never calls activity.touch(), so the heartbeat still shows when a person last used
the app. With lean pace (the default) this thread checks the pace every minute.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import random
import threading
import time
from typing import Any

from . import orders, race
from . import state as state_mod
from .config import settings

log = logging.getLogger("launchpad.traffic")

ORDERS_PER_HOUR = 30
CHECK_S = 60
PACE_TTL_S = 300
DEFAULTS = {"mode": "lean", "timezone": "UTC", "start_hour": 8, "end_hour": 18}

status: dict[str, Any] = {"mode": "lean", "open": False, "placed": 0, "failed": 0, "last_order_at": None,
                          "last_error": None}
_pace_cache: tuple[float, dict] | None = None
_started = False
_start_lock = threading.Lock()


def pace(force: bool = False) -> dict:
    """The pace record from the state file (cached 5 minutes), with defaults."""
    global _pace_cache
    now = time.time()
    if _pace_cache and not force and now - _pace_cache[0] < PACE_TTL_S:
        return _pace_cache[1]
    rec = dict(DEFAULTS)
    try:
        rec.update({k: v for k, v in (state_mod.load().get("pace") or {}).items() if v not in (None, "")})
    except Exception:
        pass
    _pace_cache = (now, rec)
    return rec


def is_steady() -> bool:
    return pace().get("mode") == "steady"


def store_open(rec: dict, now: dt.datetime | None = None) -> bool:
    from zoneinfo import ZoneInfo

    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        local = now.astimezone(ZoneInfo(str(rec.get("timezone") or "UTC")))
    except Exception:
        local = now.astimezone(dt.timezone.utc)
    return int(rec.get("start_hour", 8)) <= local.hour <= int(rec.get("end_hour", 18))


def orders_this_minute(rate_per_hour: int = ORDERS_PER_HOUR, rng: random.Random | None = None) -> int:
    """A Poisson-ish count for one minute: mostly 0 or 1, occasionally 2."""
    rng = rng or random
    lam = rate_per_hour / 60.0
    n, p = 0, rng.random()
    # inverse-transform sampling, capped at 3
    cdf = term = math.exp(-lam)
    while p > cdf and n < 3:
        n += 1
        term *= lam / n
        cdf += term
    return n


def _place_one() -> None:
    cat = orders.catalog()
    products = [p for p in cat.get("products", []) if p.get("product_id")][:120]
    stores = [st for st in cat.get("stores", []) if st.get("store_id")]
    if not products or not stores:
        raise orders.OrderError("no products/stores available yet")
    prod, store = random.choice(products), random.choice(stores)
    orders.place(random.choice(race.sample_ids(20)), prod["product_id"], store["store_id"],
                 random.choice((1, 1, 1, 2, 3)))


def _loop() -> None:
    last_logged_error = 0.0
    while True:
        time.sleep(CHECK_S)
        try:
            rec = pace()
            status["mode"] = rec.get("mode")
            status["open"] = rec.get("mode") == "steady" and store_open(rec)
            if not status["open"]:
                continue
            for _ in range(orders_this_minute()):
                try:
                    _place_one()
                    status["placed"] += 1
                    status["last_order_at"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
                except Exception as exc:
                    status["failed"] += 1
                    status["last_error"] = str(exc)[:200]
                    if time.time() - last_logged_error > 600:  # at most one log line per 10 minutes
                        log.warning("store traffic: order failed: %s", str(exc)[:200])
                        last_logged_error = time.time()
        except Exception as exc:  # never die
            log.warning("store traffic loop error: %s", exc)


def start() -> None:
    global _started
    s = settings()
    if s.mock:
        return
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_loop, name="store-traffic", daemon=True).start()
    log.info("store traffic armed (runs only with steady pace, in store hours)")


def summary() -> dict:
    return {**status, "orders_per_hour": ORDERS_PER_HOUR, "pace": {k: pace().get(k) for k in DEFAULTS}}
