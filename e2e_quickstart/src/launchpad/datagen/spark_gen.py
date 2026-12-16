"""Spark implementation of the synthetic Lakeshore Outfitters generator (requires a Spark session).

All randomness is `xxhash64(SEED, parts...)` mapped to [0, 1), so output is a pure function of (seed, date, scale).
Plain-Python planning (volumes, offsets, emit days) lives in `core.py`; ticket text bank in `text.py`.
Files are written as JSON Lines / CSV into `<landing>/<entity>/<YYYY-MM-DD>/part-*` with a `_SUCCESS` marker.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import uuid

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from . import core, text, vocab

_ENTITY_FORMAT = {
    "customers": "json", "orders": "json", "clickstream": "json", "tickets": "json",
    "products": "csv", "stores": "csv",
}


# ----------------------------------------------------------------------------------------------
# hashing helpers
# ----------------------------------------------------------------------------------------------
def _c(x) -> Column:
    return x if isinstance(x, Column) else F.lit(x)


def h(*cols) -> Column:
    return F.xxhash64(F.lit(core.SEED), *[_c(c) for c in cols])


def u(*cols) -> Column:
    """Uniform in [0, 1) with 1e-6 resolution."""
    return F.pmod(h(*cols), F.lit(1000000)).cast("double") / F.lit(1000000.0)


def pick(uc: Column, values: list) -> Column:
    arr = F.array(*[F.lit(v) for v in values])
    return F.element_at(arr, (F.floor(uc * len(values)) + 1).cast("int"))


def weighted(uc: Column, pairs: list[tuple]) -> Column:
    total = float(sum(w for _, w in pairs))
    acc = 0.0
    expr = None
    for value, weight in pairs:
        acc += weight / total
        expr = F.when(uc < acc, F.lit(value)) if expr is None else expr.when(uc < acc, F.lit(value))
    return expr.otherwise(F.lit(pairs[-1][0]))


def by_key(key: Column, mapping: dict[str, Column], default: Column | None = None) -> Column:
    expr = None
    for k, v in mapping.items():
        expr = F.when(key == F.lit(k), v) if expr is None else expr.when(key == F.lit(k), v)
    return expr.otherwise(default if default is not None else F.lit(None))


def iso(col: Column) -> Column:
    return F.date_format(col, "yyyy-MM-dd'T'HH:mm:ss'Z'")


def ts_plus(day: Column, seconds: Column) -> Column:
    """Timestamp = midnight UTC of `day` + seconds (session time zone must be UTC)."""
    return F.timestamp_seconds(F.unix_timestamp(day).cast("long") + seconds.cast("long"))


def _seed_conf(spark: SparkSession) -> None:
    spark.conf.set("spark.sql.session.timeZone", "UTC")


# ----------------------------------------------------------------------------------------------
# products & stores (catalog)
# ----------------------------------------------------------------------------------------------
def category_expr(pn: Column) -> Column:
    """Category of product number `pn` (long) — the same expression products_df uses."""
    return weighted(u(pn, "cat"), [(k, v[0]) for k, v in vocab.CATEGORIES.items()])


def product_attrs(pn: Column) -> dict[str, Column]:
    cat = category_expr(pn)
    sub = by_key(cat, {k: pick(u(pn, "sub"), v[3]) for k, v in vocab.CATEGORIES.items()})
    price = by_key(cat, {k: F.round(F.lit(v[1]) + F.lit(v[2] - v[1]) * u(pn, "price"), 2)
                         for k, v in vocab.CATEGORIES.items()})
    brand = pick(u(pn, "brand"), vocab.BRANDS)
    name = F.concat(brand, F.lit(" "), pick(u(pn, "adj"), vocab.ADJECTIVES), F.lit(" "), sub)
    cols = {
        "product_id": F.format_string("P%05d", pn),
        "sku": F.concat(F.lit("LS-"), F.upper(F.substring(cat, 1, 3)), F.lit("-"), F.format_string("%05d", pn)),
        "product_name": name,
        "category": cat,
        "subcategory": sub,
        "brand": brand,
        "unit_price": price,
        "unit_cost": F.round(price * (F.lit(0.38) + F.lit(0.2) * u(pn, "cost")), 2),
        "is_active": u(pn, "active") > F.lit(0.02),
    }
    return {k: v.alias(k) for k, v in cols.items()}


def products_df(spark: SparkSession, day: dt.date) -> DataFrame:
    pn = F.col("pn")
    base = spark.range(1, core.PRODUCTS + 1).select(F.col("id").cast("long").alias("pn"))
    a = product_attrs(pn)
    return base.select(
        a["product_id"], a["sku"], a["product_name"], a["category"], a["subcategory"], a["brand"],
        a["unit_price"], a["unit_cost"],
        F.date_add(F.lit(dt.date(2019, 1, 1)), F.pmod(h(pn, "launch"), F.lit(2400)).cast("int")).alias("launch_date"),
        a["is_active"],
        iso(ts_plus(F.lit(day), F.lit(36000))).alias("updated_at"),
        F.lit(day).alias("day"),
    )


def product_price_updates(spark: SparkSession, run_date: dt.date, n: int = 6) -> DataFrame:
    k = F.col("id").cast("long")
    pn = (F.pmod(h(k, "pupd", run_date.isoformat()), F.lit(core.PRODUCTS)) + 1).cast("long")
    base = spark.range(n).select(pn.alias("pn"))
    a = product_attrs(F.col("pn"))
    factor = F.lit(0.9) + F.lit(0.2) * u(F.col("pn"), "pfac", run_date.isoformat())
    return base.select(
        a["product_id"], a["sku"], a["product_name"], a["category"], a["subcategory"], a["brand"],
        F.round(a["unit_price"] * factor, 2).alias("unit_price"), a["unit_cost"],
        F.date_add(F.lit(dt.date(2019, 1, 1)), F.pmod(h(F.col("pn"), "launch"), F.lit(2400)).cast("int")).alias("launch_date"),
        a["is_active"],
        iso(ts_plus(F.lit(run_date), F.lit(43200))).alias("updated_at"),
        F.lit(run_date).alias("day"),
    )


def stores_df(spark: SparkSession, day: dt.date) -> DataFrame:
    rows = []
    for r in core.store_rows():
        rows.append({**r, "updated_at": f"{day.isoformat()}T00:00:00Z", "day": day})
    schema = ("store_id string, store_name string, store_type string, city string, state string, region string, "
              "latitude double, longitude double, open_date string, updated_at string, day date")
    return spark.createDataFrame(rows, schema)


# ----------------------------------------------------------------------------------------------
# customers (SCD1 CDC stream: signups + ~1%/day updates + rare deletes)
# ----------------------------------------------------------------------------------------------
def customers_df(spark: SparkSession, rows: list[tuple], scale: float) -> DataFrame:
    """rows: (emit_day, lo, hi, prev_total, n_upd, ver, bad_email_rate). Signups are ids lo+1..hi; updates pick
    ids <= prev_total."""
    p = spark.createDataFrame(rows, "emit_day date, lo long, hi long, prev_total long, n_upd long, ver int, "
                                    "bad_rate double")
    signups = (
        p.where(F.col("hi") > F.col("lo"))
        .select("emit_day", "bad_rate", F.lit(0).alias("version"),
                F.explode(F.sequence(F.col("lo") + 1, F.col("hi"))).alias("idx"))
    )
    upd = (
        p.where(F.col("n_upd") > 0)
        .select("emit_day", "bad_rate", "prev_total", "ver",
                F.explode(F.sequence(F.lit(0), F.col("n_upd") - 1)).alias("j"))
        .select("emit_day", "bad_rate",
                (F.lit(1) + F.pmod(h(F.col("emit_day"), F.col("j"), "upd"), F.col("prev_total"))).alias("idx"),
                F.col("ver").alias("version"))
    )
    ev = signups.unionByName(upd)
    idx = F.col("idx")
    ver = F.col("version")
    first = pick(u(idx, "fn"), vocab.FIRST_NAMES)
    last = pick(u(idx, "ln"), vocab.LAST_NAMES)
    city_i = (F.floor(u(idx, "city") * len(vocab.CITIES)) + 1).cast("int")
    city_names = [c[0] for c in vocab.CITIES]
    city = F.element_at(F.array(*[F.lit(x) for x in city_names]), city_i)
    state = F.element_at(F.array(*[F.lit(c[1]) for c in vocab.CITIES]), city_i)
    region = F.element_at(F.array(*[F.lit(c[2]) for c in vocab.CITIES]), city_i)
    zip_prefix = F.element_at(F.array(*[F.lit(c[5]) for c in vocab.CITIES]), city_i)
    domain = pick(u(idx, "dom"), vocab.EMAIL_DOMAINS)
    local = F.concat(F.lower(first), F.lit("."), F.lower(last), idx.cast("string"))
    bad_email = u(idx, "ebad") < F.col("bad_rate")
    email = F.when(bad_email, F.concat(local, F.lit("-"), domain)).otherwise(F.concat(local, F.lit("@"), domain))
    phone = F.concat(
        F.lit("("), F.format_string("%03d", F.lit(200) + F.pmod(h(idx, "area", ver), F.lit(700))),
        F.lit(") "), F.format_string("%03d", F.pmod(h(idx, "ex", ver), F.lit(900)) + 100),
        F.lit("-"), F.format_string("%04d", F.pmod(h(idx, "num", ver), F.lit(10000))),
    )
    street = F.concat(
        F.format_string("%d", F.lit(100) + F.pmod(h(idx, "st#", ver), F.lit(9800))), F.lit(" "),
        pick(u(idx, "stn"), vocab.STREET_NAMES), F.lit(" "), pick(u(idx, "stt"), vocab.STREET_TYPES),
    )
    postal = F.concat(zip_prefix, F.format_string("%02d", F.pmod(h(idx, "zip"), F.lit(100))))
    scale_lit = F.lit(float(scale))
    base_s = F.lit(core.customer_base(scale))
    signup_day = F.when(
        idx <= base_s, F.lit(core.EPOCH),
    ).otherwise(
        F.date_add(F.lit(core.EPOCH),
                   F.ceil((idx - base_s).cast("double") * F.lit(float(core.GROWTH_DAYS))
                          / (F.lit(float(core.CUSTOMER_GROWTH)) * scale_lit)).cast("int")),
    )
    signup_ts = ts_plus(signup_day, F.lit(36000) + F.pmod(h(idx, "sut"), F.lit(40000)))
    upd_sec = F.lit(21600) + F.floor(u(idx, "uts", ver) * F.lit(64800.0))
    updated_at = ts_plus(F.col("emit_day"), upd_sec)
    op = F.when((ver > 0) & (u(idx, "del", ver) < F.lit(0.01)), F.lit("DELETE")).otherwise(F.lit("UPSERT"))
    return ev.select(
        F.format_string("C%07d", idx).alias("customer_id"),
        first.alias("first_name"), last.alias("last_name"),
        email.alias("email"), phone.alias("phone"), street.alias("street"),
        city.alias("city"), state.alias("state"), postal.alias("postal_code"), region.alias("region"),
        weighted(u(idx, "seg"), vocab.SEGMENTS).alias("segment"),
        weighted(u(idx, "loy", ver), vocab.LOYALTY_TIERS).alias("loyalty_tier"),
        iso(signup_ts).alias("signup_ts"),
        (u(idx, "mkt", ver) < F.lit(0.4)).alias("marketing_opt_in"),
        iso(updated_at).alias("updated_at"),
        op.alias("op"),
        F.col("emit_day").alias("day"),
    )


# ----------------------------------------------------------------------------------------------
# orders (CDC re-emits: placed -> shipped -> delivered [-> returned] or cancelled)
# ----------------------------------------------------------------------------------------------
def _order_seq_expr(seq: Column, cust_total: Column) -> dict[str, Column]:
    channel = (F.when(u(seq, "chan") < F.lit(0.45), F.lit("web"))
               .when(u(seq, "chan") < F.lit(0.80), F.lit("app"))
               .otherwise(F.lit("store")))
    store_idx = (F.floor(F.lit(60.0) * F.pow(u(seq, "store"), 1.5)) + 1).cast("int")
    store = F.when(channel == "store", F.format_string("S%03d", store_idx)).otherwise(F.lit("S000"))
    cust_idx = (F.floor(cust_total.cast("double") * F.pow(u(seq, "cust"), 3)) + 1).cast("long")
    customer = F.when(u(seq, "cnull") < F.lit(0.002), F.lit(None).cast("string")).otherwise(
        F.format_string("C%07d", cust_idx))
    return {"channel": channel, "store_id": store, "customer_id": customer, "cust_idx": cust_idx}


def order_channel(seq: Column) -> Column:
    return _order_seq_expr(seq, F.lit(1))["channel"]


def order_customer(seq: Column, cust_total: Column) -> Column:
    return _order_seq_expr(seq, cust_total)["customer_id"]


def _lines_expr(seq: Column) -> Column:
    uu = u(seq, "nlines")
    return (F.when(uu < F.lit(0.35), F.lit(1)).when(uu < F.lit(0.65), F.lit(2))
            .when(uu < F.lit(0.85), F.lit(3)).when(uu < F.lit(0.95), F.lit(4)).otherwise(F.lit(5)))


def _product_num(seq: Column, j) -> Column:
    return (F.floor(F.lit(float(core.PRODUCTS)) * F.pow(u(seq, j, "prod"), 2)) + 1).cast("long")


def order_param_rows(scale: float, days: list[dt.date]) -> list[tuple]:
    return [(d, core.orders_on(d, scale), core.day_offset("orders", d, scale), core.customers_total(d, scale))
            for d in days]


def orders_df(spark: SparkSession, emit_days: list[dt.date], scale: float, scenario: str = "normal",
              scenario_day: dt.date | None = None, min_placed: dt.date | None = None) -> DataFrame:
    lo, hi = min(emit_days), max(emit_days)
    placed = core.placed_days(emit_days, min_placed)
    p = spark.createDataFrame(order_param_rows(scale, placed), "placed_day date, n long, off long, cust_total long")
    o = (p.select("placed_day", "off", "cust_total",
                  F.explode(F.sequence(F.lit(0), F.col("n") - 1)).alias("i"))
         .select("placed_day", "cust_total", (F.col("off") + F.col("i") + 1).alias("seq")))

    seq = F.col("seq")
    ct = F.col("cust_total")
    placed_day = F.col("placed_day")
    tod = (F.lit(21600) + F.floor(u(seq, "tod") * F.lit(61200.0))).cast("long")
    order_ts = ts_plus(placed_day, tod)
    oc = _order_seq_expr(seq, ct)
    nl = _lines_expr(seq)
    ship_lag = F.when(u(seq, "sl") < F.lit(0.6), F.lit(1)).when(u(seq, "sl") < F.lit(0.95), F.lit(2)).otherwise(F.lit(3))
    deliv_lag = (F.lit(2) + F.floor(u(seq, "dl") * F.lit(3.0))).cast("int")
    cancel = u(seq, "cn") < F.lit(0.02)
    first_cat = category_expr(_product_num(seq, F.lit(1)))   # line 1's product (F.lit(1): same int type as line_no)
    return_p = by_key(first_cat, {k: F.lit(r) for k, r in vocab.RETURN_RATE_BY_CATEGORY.items()}, F.lit(0.046))
    returned = (~cancel) & (u(seq, "rt") < return_p)
    ret_lag = (F.lit(5) + F.floor(u(seq, "rl") * F.lit(10.0))).cast("int")

    def ev(status, ev_day, cond=None):
        s = F.struct(F.lit(status).alias("status"), ev_day.alias("ev_day"),
                     ts_plus(ev_day, tod + F.lit(10800)).alias("upd_ts"))
        return F.when(cond, s) if cond is not None else s

    d_ship = F.date_add(placed_day, ship_lag)
    d_deliv = F.date_add(placed_day, ship_lag + deliv_lag)
    d_ret = F.date_add(placed_day, ship_lag + deliv_lag + ret_lag)
    events = F.array_compact(F.array(
        ev("placed", placed_day),
        ev("cancelled", placed_day, cancel),
        ev("shipped", d_ship, ~cancel),
        ev("delivered", d_deliv, ~cancel),
        ev("returned", d_ret, returned),
    ))
    # increment scenario "dq_spike": bad data on ~8% of the run_date orders (half null customer, half qty 0)
    dq_hit = (placed_day == F.lit(scenario_day)) & (u(seq, "dq") < F.lit(core.DQ_ORDER_RATE)) \
        if scenario == "dq_spike" else F.lit(False)
    dq_qty0 = dq_hit & (u(seq, "dq2") >= F.lit(0.5))
    dq_null_cust = dq_hit & (u(seq, "dq2") < F.lit(0.5))
    items = F.transform(
        F.sequence(F.lit(1), nl),
        lambda j: F.struct(
            j.cast("int").alias("line_no"),
            F.format_string("P%05d", _product_num(seq, j)).alias("product_id"),
            F.when(dq_qty0 & (j == F.lit(1)), F.lit(0))
            .when(u(seq, j, "qty") < F.lit(0.002), F.lit(0))
            .when(u(seq, j, "qty") < F.lit(0.8), F.lit(1))
            .when(u(seq, j, "qty") < F.lit(0.95), F.lit(2))
            .otherwise(F.lit(3)).alias("quantity"),
            F.round(product_attrs(_product_num(seq, j))["unit_price"], 2).alias("unit_price"),
            F.when(u(seq, j, "disc") < F.lit(0.7), F.lit(0.0))
            .when(u(seq, j, "disc") < F.lit(0.85), F.lit(0.1))
            .when(u(seq, j, "disc") < F.lit(0.95), F.lit(0.2))
            .otherwise(F.lit(0.3)).alias("discount_pct"),
        ),
    )
    payment = weighted(u(seq, "pay"), vocab.PAYMENT_METHODS)
    shipping = F.when(u(seq, "ship") < F.lit(0.4), F.lit(0.0)).otherwise(F.round(F.lit(4.95) + F.lit(3.0) * u(seq, "shipamt"), 2))
    discount = F.when(u(seq, "disc_o") < F.lit(0.25), F.round(u(seq, "disc_amt") * F.lit(12.0), 2)).otherwise(F.lit(0.0))

    if scenario == "revenue_dip":
        # keep ~45% of the run_date placed orders -> daily net revenue drops
        o = o.where(~((F.col("placed_day") == F.lit(scenario_day)) & (u(F.col("seq"), "scn") >= F.lit(core.REVENUE_DIP_KEEP))))
    base = o.select(
        F.format_string("O%010d", seq).alias("order_id"),
        F.when(dq_null_cust, F.lit(None).cast("string")).otherwise(oc["customer_id"]).alias("customer_id"),
        oc["store_id"].alias("store_id"),
        oc["channel"].alias("channel"),
        iso(order_ts).alias("order_ts"),
        payment.alias("payment_method"),
        F.lit("USD").alias("currency"),
        shipping.alias("shipping_amount"),
        discount.alias("discount_amount"),
        items.alias("items"),
        F.explode(events).alias("ev"),
    )
    return (base.where((F.col("ev.ev_day") >= F.lit(lo)) & (F.col("ev.ev_day") <= F.lit(hi)))
            .select(
                "order_id", "customer_id", "store_id", "channel", "order_ts",
                F.col("ev.status").alias("status"), "payment_method", "currency",
                "shipping_amount", "discount_amount", "items",
                iso(F.col("ev.upd_ts")).alias("updated_at"),
                F.col("ev.ev_day").alias("day"),
            ))


# ----------------------------------------------------------------------------------------------
# clickstream (sessions -> events; purchases reference real web/app orders of the same day)
# ----------------------------------------------------------------------------------------------
def clickstream_param_rows(scale: float, emit_days: list[dt.date], run_date: dt.date | None,
                           late: bool) -> list[tuple]:
    rows = []
    for d in emit_days:
        rows.append((d, d, core.sessions_on(d, scale), core.day_offset("sessions", d, scale),
                     core.day_offset("orders", d, scale), core.orders_on(d, scale), core.customers_total(d, scale)))
    if late and run_date is not None:
        ev = run_date - dt.timedelta(days=1)
        off = core.day_offset("sessions", run_date + dt.timedelta(days=1), scale) + 10_000_000
        rows.append((run_date, ev, core.LATE_EVENTS_PER_RUN, off,
                     core.day_offset("orders", ev, scale), core.orders_on(ev, scale), core.customers_total(ev, scale)))
    return rows


def clickstream_df(spark: SparkSession, scale: float, emit_days: list[dt.date], run_date: dt.date | None = None,
                   late: bool = False, scenario: str = "normal") -> DataFrame:
    schema = ("emit_day date, ev_day date, n long, off long, ord_off long, ord_n long, cust_total long")
    p = spark.createDataFrame(clickstream_param_rows(scale, emit_days, run_date, late), schema)
    s = (p.select("emit_day", "ev_day", "ord_off", "ord_n", "cust_total",
                  F.explode(F.sequence(F.lit(0), F.col("n") - 1)).alias("i"),
                  F.col("off").alias("off0"))
         .select("emit_day", "ev_day", "ord_off", "ord_n", "cust_total", (F.col("off0") + F.col("i")).alias("sess")))
    if scenario == "revenue_dip" and run_date is not None:
        s = s.where(~((F.col("ev_day") == F.lit(run_date)) & (u(F.col("sess"), "scn") >= F.lit(core.REVENUE_DIP_KEEP))))
    sess = F.col("sess")
    ev_day = F.col("ev_day")
    ct = F.col("cust_total")
    sess_sec = (F.lit(21600) + F.floor(u(sess, "t") * F.lit(64800.0))).cast("long")
    su = u(sess, "stage")
    stage = (F.when(su < F.lit(0.03), F.lit(4)).when(su < F.lit(0.04), F.lit(3))
             .when(su < F.lit(0.08), F.lit(2)).when(su < F.lit(0.45), F.lit(1)).otherwise(F.lit(0)))

    # purchase sessions pick one of the day's web/app orders (first of 3 candidates on a web/app channel)
    def cand(k):
        return (F.col("ord_off") + F.lit(1) + F.floor(u(sess, "oc", k) * F.col("ord_n").cast("double")).cast("long"))
    c0, c1, c2 = cand(0), cand(1), cand(2)
    ch0, ch1 = order_channel(c0), order_channel(c1)
    sel_seq = F.when(ch0 != F.lit("store"), c0).when(ch1 != F.lit("store"), c1).otherwise(c2)
    sel_ch = order_channel(sel_seq)
    sel_oid = F.format_string("O%010d", sel_seq)
    signed = u(sess, "signed") < F.lit(0.55)
    signed_cust = F.format_string("C%07d", (F.floor(ct.cast("double") * F.pow(u(sess, "cidx"), 3)) + 1).cast("long"))
    customer = (F.when(stage == 4, order_customer(sel_seq, ct))
                .when(signed, signed_cust).otherwise(F.lit(None).cast("string")))
    channel = F.when(stage == 4, F.when(sel_ch == "app", F.lit("app")).otherwise(F.lit("web"))).otherwise(
        weighted(u(sess, "chan"), [("web", 0.55), ("app", 0.45)]))
    device = weighted(u(sess, "dev"), vocab.DEVICES)
    referrer = weighted(u(sess, "ref"), vocab.REFERRERS)
    nview = F.when(stage == 0, F.lit(0)).otherwise((F.lit(1) + F.floor(u(sess, "nv") * F.lit(3.0))).cast("int"))
    has_search = (u(sess, "srch") < F.lit(0.25)) & (stage <= 1)
    empty = F.array().cast("array<string>")
    arr = F.concat(
        F.array(F.lit("page_view")),
        F.when(has_search, F.array(F.lit("search"))).otherwise(empty),
        F.array_repeat(F.lit("product_view"), nview),
        F.when(stage >= 2, F.array(F.lit("add_to_cart"))).otherwise(empty),
        F.when(stage >= 3, F.array(F.lit("checkout_start"))).otherwise(empty),
        F.when(stage == 4, F.array(F.lit("purchase"))).otherwise(empty),
    )
    exploded = s.select(
        "emit_day", "ev_day", "sess", sess_sec.alias("sess_sec"), customer.alias("customer_id"),
        channel.alias("channel"), device.alias("device"), referrer.alias("referrer"),
        F.when(stage == 4, sel_oid).otherwise(F.lit(None).cast("string")).alias("sel_oid"),
        F.posexplode(arr).alias("pos", "event_type"),
    )
    pos = F.col("pos")
    pid = F.format_string("P%05d", (F.floor(F.lit(float(core.PRODUCTS)) * F.pow(u(F.col("sess"), pos, "pv"), 2)) + 1).cast("long"))
    ev = exploded.select(
        F.concat(F.lit("E"), F.date_format("ev_day", "yyyyMMdd"), F.lit("-"), F.format_string("%d", F.col("sess")),
                 F.lit("-"), F.format_string("%02d", pos)).alias("event_id"),
        F.concat(F.lit("S"), F.date_format("ev_day", "yyyyMMdd"), F.lit("-"), F.format_string("%d", F.col("sess"))).alias("session_id"),
        F.col("customer_id"),
        iso(ts_plus(F.col("ev_day"), F.col("sess_sec") + pos * F.lit(20))).alias("event_ts"),
        F.col("event_type"),
        F.when(F.col("event_type") == "page_view",
               pick(u(F.col("sess"), pos, "pg"), ["/home", "/shop/new-arrivals", "/shop/camping", "/shop/apparel", "/sale"]))
        .when(F.col("event_type") == "search", F.lit("/search"))
        .when(F.col("event_type") == "product_view", F.concat(F.lit("/product/"), pid))
        .when(F.col("event_type") == "add_to_cart", F.lit("/cart"))
        .when(F.col("event_type") == "checkout_start", F.lit("/checkout"))
        .otherwise(F.lit("/order-confirmation")).alias("page"),
        F.when(F.col("event_type").isin("product_view", "add_to_cart"), pid).otherwise(F.lit(None).cast("string")).alias("product_id"),
        F.when(F.col("event_type") == "search", pick(u(F.col("sess"), pos, "st"), vocab.SEARCH_TERMS))
        .otherwise(F.lit(None).cast("string")).alias("search_term"),
        F.col("device"),
        F.col("channel"),
        F.col("referrer"),
        F.when(F.col("event_type") == "purchase", F.col("sel_oid")).otherwise(F.lit(None).cast("string")).alias("order_id"),
        F.col("emit_day").alias("day"),
    )
    return ev


# ----------------------------------------------------------------------------------------------
# tickets (template text; references a real order from the previous 20 days)
# ----------------------------------------------------------------------------------------------
def ticket_window_rows(scale: float, emit_days: list[dt.date]) -> list[tuple]:
    rows = []
    for d in emit_days:
        for k in range(core.TICKET_ORDER_WINDOW_DAYS):
            placed = d - dt.timedelta(days=k)
            rows.append((d, k, core.orders_on(placed, scale), core.day_offset("orders", placed, scale),
                         core.customers_total(placed, scale)))
    return rows


def _bank_pick(key: Column, kind: str, bank: dict, idx: Column) -> Column:
    arrays = {k: F.array(*[F.lit(t) for t in texts]) for k, texts in bank[kind].items()}
    expr = None
    for k, arr in arrays.items():
        val = F.element_at(arr, idx + 1)
        expr = F.when(key == F.lit(k), val) if expr is None else expr.when(key == F.lit(k), val)
    return expr.otherwise(F.lit(None).cast("string"))


def tickets_df(spark: SparkSession, scale: float, emit_days: list[dt.date], spike_day: dt.date | None = None) -> DataFrame:
    """spike_day (increment scenario sentiment_spike): adds 3x the day's tickets, ~70% negative and mostly shipping.
    Spike tickets use their own id range so every other ticket id is unchanged."""
    schema = "emit_day date, k int, n long, off long, cust_total long"
    win = spark.createDataFrame(ticket_window_rows(scale, emit_days), schema)
    base_rows = []
    for d in emit_days:
        base_rows.append((d, core.tickets_on(d, scale), core.day_offset("tickets", d, scale), False))
    if spike_day is not None:
        extra = (core.SENTIMENT_SPIKE_MULT - 1) * core.tickets_on(spike_day, scale)
        spike_off = core.SPIKE_ID_BASE + (spike_day - core.EPOCH).days * 1_000_000
        base_rows.append((spike_day, extra, spike_off, True))
    t0 = spark.createDataFrame(base_rows, "emit_day date, n long, off long, spike boolean")
    t = (t0.select("emit_day", "off", "spike", F.explode(F.sequence(F.lit(0), F.col("n") - 1)).alias("i"))
         .select("emit_day", "spike", (F.col("off") + F.col("i") + 1).alias("tid")))
    tid = F.col("tid")
    kidx = (F.floor(u(tid, "pd") * F.lit(float(core.TICKET_ORDER_WINDOW_DAYS))).cast("int"))
    t = t.withColumn("k", kidx)
    t = t.join(F.broadcast(win), on=["emit_day", "k"], how="left")
    has_order = u(tid, "hasord") < F.lit(0.65)
    seq = F.col("off") + F.lit(1) + F.floor(u(tid, "oseq") * F.col("n").cast("double")).cast("long")
    oc = _order_seq_expr(seq, F.col("cust_total"))
    fallback_idx = (F.floor(F.col("cust_total").cast("double") * F.pow(u(tid, "fbc"), 3)) + 1).cast("long")
    cust_idx = F.coalesce(oc["cust_idx"], fallback_idx)
    customer_id = F.format_string("C%07d", cust_idx)
    use_order = has_order & oc["customer_id"].isNotNull()
    order_id = F.when(use_order, F.format_string("O%010d", seq)).otherwise(F.lit(None).cast("string"))
    product_num = _product_num(seq, F.lit(1))
    product_name = product_attrs(product_num)["product_name"]
    first_name = pick(u(cust_idx, "fn"), vocab.FIRST_NAMES)

    spike = F.col("spike")
    label_cat = F.when(spike & (u(tid, "spk_cat") < F.lit(0.85)), F.lit("shipping")).otherwise(
        weighted(u(tid, "lcat"), vocab.TICKET_CATEGORIES))
    neg_cats = ["shipping", "returns", "product_quality", "billing"]
    sentiment = (F.when(spike, weighted(u(tid, "spk_sent"), [("negative", 0.7), ("neutral", 0.2), ("positive", 0.1)]))
                 .when(label_cat.isin(*neg_cats), weighted(u(tid, "lsent_n"), [("negative", 0.6), ("neutral", 0.25), ("positive", 0.15)]))
                 .when(label_cat == "sizing", weighted(u(tid, "lsent_s"), [("negative", 0.4), ("neutral", 0.35), ("positive", 0.25)]))
                 .otherwise(weighted(u(tid, "lsent_o"), [("negative", 0.3), ("neutral", 0.5), ("positive", 0.2)])))
    text_cat = F.when(u(tid, "mismatch") < F.lit(0.06), pick(u(tid, "mm2"), [c[0] for c in vocab.TICKET_CATEGORIES])).otherwise(label_cat)

    bank = text.bank_dict()
    idx = {k: F.pmod(h(tid, k), F.lit(text.BANK_SIZE)).cast("int") for k in
           ("open", "issue", "issue2", "ask", "close", "subject")}
    pn_s = F.coalesce(product_name, F.lit("your item"))
    order_s = F.coalesce(order_id, F.lit("your recent order"))

    def fill(c: Column) -> Column:
        c = F.regexp_replace(c, F.lit(r"\{product\}"), pn_s)
        c = F.regexp_replace(c, F.lit(r"\{order\}"), order_s)
        return F.regexp_replace(c, F.lit(r"\{first\}"), first_name)

    open_t = _bank_pick(sentiment, "open", bank, idx["open"])
    issue_t = _bank_pick(text_cat, "issue", bank, idx["issue"])
    issue2_t = _bank_pick(text_cat, "issue2", bank, idx["issue2"])
    ask_t = _bank_pick(text_cat, "ask", bank, idx["ask"])
    close_t = _bank_pick(sentiment, "close", bank, idx["close"])
    subj_t = _bank_pick(text_cat, "subject", bank, idx["subject"])
    include_issue2 = u(tid, "i2") < F.lit(0.5)
    include_close = u(tid, "cl") < F.lit(0.5)
    body = F.concat_ws(
        " ",
        open_t,
        fill(issue_t),
        F.when(include_issue2, fill(issue2_t)).otherwise(F.lit(None).cast("string")),
        fill(ask_t),
        F.when(include_close, close_t).otherwise(F.lit(None).cast("string")),
    )
    return t.select(
        F.format_string("T%08d", tid).alias("ticket_id"),
        customer_id.alias("customer_id"),
        order_id.alias("order_id"),
        iso(ts_plus(F.col("emit_day"), F.lit(28800) + F.floor(u(tid, "tts") * F.lit(50400.0)).cast("long"))).alias("created_ts"),
        weighted(u(tid, "chan"), vocab.TICKET_CHANNELS).alias("channel"),
        weighted(u(tid, "prio"), vocab.TICKET_PRIORITIES).alias("priority"),
        fill(subj_t).alias("subject"),
        body.alias("body"),
        label_cat.alias("label_category"),
        sentiment.alias("label_sentiment"),
        F.col("emit_day").alias("day"),
    )


# ----------------------------------------------------------------------------------------------
# writing: one Spark job per entity, then move each day's part files into <landing>/<entity>/<day>/
# ----------------------------------------------------------------------------------------------
def write_days(spark: SparkSession, df: DataFrame, entity: str, landing: str, days: list[dt.date],
               force: bool = False) -> dict:
    """Write `df` (with a `day` column) so each day lands in <landing>/<entity>/<YYYY-MM-DD>/ with a _SUCCESS marker."""
    fmt = _ENTITY_FORMAT[entity]
    stage = f"{landing}/_stage/{entity}_{uuid.uuid4().hex[:8]}"
    writer = df.repartition(max(1, len(days)), "day").write.mode("overwrite").partitionBy("day")
    if fmt == "csv":
        writer = writer.option("header", "true")
    getattr(writer, fmt)(stage)
    written = {}
    for d in days:
        src = f"{stage}/day={d.isoformat()}"
        dst = f"{landing}/{entity}/{d.isoformat()}"
        os.makedirs(dst, exist_ok=True)
        if force:
            for f in os.listdir(dst):
                os.remove(os.path.join(dst, f))
        n = 0
        if os.path.isdir(src):
            for f in sorted(os.listdir(src)):
                if f.startswith("part-"):
                    os.replace(os.path.join(src, f), os.path.join(dst, f))
                    n += 1
        with open(os.path.join(dst, "_SUCCESS"), "w") as fh:
            fh.write("")
        written[d.isoformat()] = n
    shutil.rmtree(stage, ignore_errors=True)
    return written


def existing_days(landing: str, entity: str, days: list[dt.date]) -> set[str]:
    out = set()
    for d in days:
        if os.path.exists(f"{landing}/{entity}/{d.isoformat()}/_SUCCESS"):
            out.add(d.isoformat())
    return out
