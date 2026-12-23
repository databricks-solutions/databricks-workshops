# Databricks notebook source
# Integration check for the orders generator's history window (run as a one-off serverless notebook task):
#   history mode must not emit orders placed before the first history day, and every in-window order must be
#   byte-identical with and without the clamp.
import sys

files_root = dbutils.widgets.get("files_root")
sys.path.insert(0, f"{files_root}/src")

import datetime as dt

from pyspark.sql import functions as F

from launchpad.datagen import core
from launchpad.datagen import spark_gen as sg

run_date = dt.date(2026, 1, 10)  # arbitrary fixed date for a reproducible window test
history_days = 30
scale = 0.02
days = core.emit_days("history", run_date, history_days)
first = core.first_history_day(run_date, history_days)

clamped = sg.orders_df(spark, days, scale, min_placed=first)
legacy = sg.orders_df(spark, days, scale)
placed = F.to_date(F.col("order_ts"))

pre = clamped.where(placed < F.lit(first)).count()
legacy_pre = legacy.where(placed < F.lit(first)).count()
in_clamped = clamped.where(placed >= F.lit(first))
in_legacy = legacy.where(placed >= F.lit(first))
diff = in_clamped.exceptAll(in_legacy).count() + in_legacy.exceptAll(in_clamped).count()
total = in_clamped.count()
print(f"first={first} pre-window rows: clamped={pre} legacy={legacy_pre}; in-window rows={total}; differences={diff}")
assert pre == 0, "clamped history still emits orders placed before the first history day"
assert legacy_pre > 0, "test is not exercising the look-back (expected pre-window rows without the clamp)"
assert diff == 0 and total > 0, "in-window orders changed"
print(f"window OK pre={pre} legacy_pre={legacy_pre} in_window={total}")

# COMMAND ----------
# Category-dependent returns: the category the generator derives for line 1 must be the product's real category,
# and line-level return rates must now differ by category (sizing-heavy categories higher).
from launchpad.datagen import vocab

products = sg.products_df(spark, first).select("product_id", "category")
rdays = core.emit_days("history", run_date, 60)    # larger sample than the window check
o = sg.orders_df(spark, rdays, 0.06, min_placed=rdays[0]).withColumn("placed", F.to_date(F.col("order_ts")))
cutoff = rdays[-1] - dt.timedelta(days=25)          # orders whose return window is fully inside the emitted days
per_order = (o.where(F.col("placed") <= F.lit(cutoff))
             .groupBy("order_id").agg(F.max(F.col("status") == "returned").alias("returned"),
                                       F.first("items").alias("items")))
lines = per_order.select("order_id", "returned", F.explode("items").alias("it")).select(
    "order_id", "returned", F.col("it.line_no").alias("line_no"), F.col("it.product_id").alias("product_id"))
by_cat = (lines.join(products, "product_id").groupBy("category")
          .agg(F.avg(F.col("returned").cast("double")).alias("line_return_rate"), F.count("*").alias("lines"))
          .orderBy(F.desc("line_return_rate")).collect())
for r in by_cat:
    print(f"{r.category:14} {r.line_return_rate:6.2%} ({r.lines} lines)")
first_lines = lines.where("line_no = 1").join(products, "product_id")
rates = {r.category: r.line_return_rate for r in by_cat}
assert rates["Footwear"] > rates["Accessories"] * 1.5, rates
# order-level (first-line category) rates should track the configured probabilities
fl = {r.category: r.rate for r in first_lines.groupBy("category").agg(F.avg(F.col("returned").cast("double")).alias("rate")).collect()}
for cat, p in vocab.RETURN_RATE_BY_CATEGORY.items():
    print(f"  first-line {cat:14} observed {fl.get(cat, 0):6.2%} configured {p:6.2%}")
    assert abs(fl.get(cat, 0) - p) < 0.6 * p + 0.01, (cat, fl.get(cat), p)
dbutils.notebook.exit(f"OK pre={pre} legacy_pre={legacy_pre} in_window={total} footwear={rates['Footwear']:.3f} accessories={rates['Accessories']:.3f}")
