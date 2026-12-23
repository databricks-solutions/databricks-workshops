"""Spark side of BYOD: write your mapped data into the landing volume in the exact contract format, so the
unchanged Quickstart pipeline ingests it. Import only where a SparkSession exists (notebooks/jobs)."""

from __future__ import annotations

import datetime as dt

from ..config import LaunchpadConfig
from .contract import ENTITIES, FACT_ENTITIES
from .mapping import mapped_entities, render_select

HISTORY_DIR = "byod-history"
CSV_ENTITIES = ("products", "stores")


def _exists(dbutils, path: str) -> bool:
    try:
        dbutils.fs.ls(path)
        return True
    except Exception:
        return False


def orders_with_items_sql(mapping: dict, extra_where: str | None = None) -> str:
    """Orders with their lines nested as `items` (contract §6.1)."""
    o = render_select("orders", mapping, extra_where=extra_where)
    i = render_select("order_items", mapping, window=False)
    return f"""
SELECT o.*, coalesce(i.items, array()) AS items
FROM ({o}) o
LEFT JOIN (
  SELECT order_id,
         transform(array_sort(collect_list(named_struct('line_no', line_no, 'product_id', product_id,
                   'quantity', quantity, 'unit_price', unit_price, 'discount_pct', discount_pct))),
                   x -> x) AS items
  FROM ({i}) GROUP BY order_id
) i ON o.order_id = i.order_id"""


def _entity_sql(entity: str, mapping: dict, extra_where: str | None = None) -> str:
    if entity == "orders":
        return orders_with_items_sql(mapping, extra_where)
    return render_select(entity, mapping, extra_where=extra_where)


def _sample_per_day(df, time_col: str, cap: int):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy(F.to_date(time_col)).orderBy(F.rand(7))
    return df.withColumn("_rn", F.row_number().over(w)).where(F.col("_rn") <= cap).drop("_rn")


def _write(df, entity: str, path: str) -> int:
    from pyspark.sql import functions as F

    n = df.count()
    for c, t in df.dtypes:  # timestamps as ISO-8601 UTC strings, like the synthetic generator
        if t == "timestamp":
            df = df.withColumn(c, F.date_format(F.col(c), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
    out = df.coalesce(max(1, min(16, n // 500_000 + 1)))
    if entity in CSV_ENTITIES:
        out.write.mode("overwrite").option("header", True).csv(path)
    else:
        out.write.mode("overwrite").option("ignoreNullFields", "false").json(path)  # keep all-null columns
    return n


def export(spark, dbutils, cfg: LaunchpadConfig, mapping: dict, mode: str = "history",
           run_date: dt.date | None = None) -> dict:
    """mode=history: full window into landing/<entity>/byod-history/. mode=increment: rows whose time column (or
    updated_at) falls on `run_date` into landing/<entity>/<run_date>/. Returns rows written per entity."""
    written: dict[str, int] = {}
    cap = int(mapping.get("max_rows_per_day", 250000))
    landing_entities = ["customers", "products", "stores", "orders", "clickstream", "tickets"]
    present = set(mapped_entities(mapping))
    for entity in landing_entities:
        if entity not in present and not (entity == "orders" and "orders" in present):
            continue
        ent = ENTITIES[entity]
        if mode == "history":
            target = f"{cfg.landing_path}/{entity}/{HISTORY_DIR}"
            if _exists(dbutils, f"{target}/_SUCCESS"):
                written[entity] = -1  # already exported
                continue
            df = spark.sql(_entity_sql(entity, mapping))
        else:
            run_date = run_date or dt.date.today()
            target = f"{cfg.landing_path}/{entity}/{run_date.isoformat()}"
            if _exists(dbutils, f"{target}/_SUCCESS"):
                written[entity] = -1
                continue
            time_col = ent.time_column or "updated_at"
            if entity in CSV_ENTITIES:
                continue  # dimensions: re-export only in history mode (or re-run activate)
            spec_cols = mapping["entities"][entity].get("columns") or {}
            t_expr = spec_cols.get(time_col) or spec_cols.get("updated_at")
            if not t_expr:
                continue
            df = spark.sql(_entity_sql(entity, mapping,
                                       extra_where=f"to_date(({t_expr})) = DATE'{run_date.isoformat()}'"))
        if ent.time_column and entity in FACT_ENTITIES:
            df = _sample_per_day(df, ent.time_column, cap)
        written[entity] = _write(df, entity, target)
    return written


def archive_synthetic_landing(dbutils, cfg: LaunchpadConfig, stamp: str) -> list[str]:
    """Move existing synthetic landing folders aside so the pipeline only sees your data after a full refresh."""
    moved = []
    for entity in ("customers", "products", "stores", "orders", "clickstream", "tickets"):
        src = f"{cfg.landing_path}/{entity}"
        if _exists(dbutils, src):
            dst = f"{cfg.landing_path}/_archive/{stamp}/{entity}"
            dbutils.fs.mv(src, dst, recurse=True)
            moved.append(dst)
        # Keep an (empty) folder per entity so Auto Loader streams for unmapped optional entities still start.
        dbutils.fs.mkdirs(src)
    return moved
