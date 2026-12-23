"""BYOD mapping file: parse, sanity-check and render per-entity SELECT statements.

Mapping format (YAML or JSON), stored at /Volumes/<c>/<s>/state/byod_mapping.yml:

    version: 1
    window_days: 90            # export only the most recent N days of facts
    max_rows_per_day: 250000   # safety cap per fact entity per day (sampled above this)
    entities:
      customers:
        source: my_catalog.crm.customers     # table or view you can SELECT
        filter: "is_test = false"            # optional SQL predicate
        columns:                             # contract column -> SQL expression over the source
          customer_id: "CAST(cust_id AS STRING)"
          email: email_address
      ...

Unmapped optional columns get the contract default. Expressions are plain SQL; they run read-only as you.
"""

from __future__ import annotations

import json
import re

from .contract import ENTITIES, FACT_ENTITIES, Entity

_IDENT_PART = r"(?:`[^`]+`|[A-Za-z_][A-Za-z0-9_\-]*)"
_TABLE_RE = re.compile(rf"^{_IDENT_PART}\.{_IDENT_PART}\.{_IDENT_PART}$")
_FORBIDDEN = re.compile(r";|--|/\*|\b(insert|update|delete|merge|drop|alter|create|grant|revoke|truncate|copy|"
                        r"optimize|vacuum|refresh|call|execute)\b", re.I)


class MappingError(ValueError):
    pass


def loads(text: str) -> dict:
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    try:
        import yaml  # PyYAML is usually preinstalled on Databricks runtimes
    except ImportError as exc:  # pragma: no cover
        raise MappingError("PyYAML is not installed; provide the mapping as JSON") from exc
    return yaml.safe_load(text) or {}


def check_structure(mapping: dict) -> list[str]:
    """Static problems with the mapping (empty list = OK)."""
    problems: list[str] = []
    if not isinstance(mapping, dict) or not isinstance(mapping.get("entities"), dict):
        return ["mapping must have an `entities:` section"]
    ents = mapping["entities"]
    for name in ents:
        if name not in ENTITIES:
            problems.append(f"unknown entity `{name}` (expected one of {sorted(ENTITIES)})")
    for name, ent in ENTITIES.items():
        spec = ents.get(name)
        if spec is None:
            if ent.required:
                problems.append(f"required entity `{name}` is not mapped")
            continue
        src = str(spec.get("source", "")).strip()
        if not _TABLE_RE.match(src):
            problems.append(f"{name}.source must be a 3-part table name catalog.schema.table (got {src!r})")
        cols = spec.get("columns") or {}
        if not isinstance(cols, dict):
            problems.append(f"{name}.columns must be a mapping of contract column -> SQL expression")
            continue
        for c in cols:
            if c not in ent.column_names:
                problems.append(f"{name}.columns.{c} is not a contract column ({', '.join(ent.column_names)})")
        for c in ent.columns:
            if c.required and not str(cols.get(c.name, "")).strip():
                problems.append(f"{name}.columns.{c.name} is required")
        for expr in [*(str(v) for v in cols.values()), str(spec.get("filter") or "")]:
            if _FORBIDDEN.search(expr):
                problems.append(f"{name}: expression {expr[:60]!r} contains a forbidden token (; -- /* or DDL/DML)")
    for k in ("window_days", "max_rows_per_day"):
        if k in mapping and (not isinstance(mapping[k], int) or mapping[k] <= 0):
            problems.append(f"{k} must be a positive integer")
    return problems


def mapped_entities(mapping: dict) -> list[str]:
    return [n for n in ENTITIES if n in (mapping.get("entities") or {})]


def column_expr(ent: Entity, spec: dict, col: str) -> str:
    expr = str((spec.get("columns") or {}).get(col, "")).strip()
    return expr if expr else ent.column(col).default


def render_select(entity: str, mapping: dict, *, cast: bool = True, window: bool = True,
                  extra_where: str | None = None) -> str:
    """SELECT producing the contract columns for one entity."""
    ent = ENTITIES[entity]
    spec = mapping["entities"][entity]
    exprs = []
    for c in ent.columns:
        e = column_expr(ent, spec, c.name)
        exprs.append(f"  CAST(({e}) AS {c.type}) AS `{c.name}`" if cast else f"  ({e}) AS `{c.name}`")
    where = []
    if spec.get("filter"):
        where.append(f"({spec['filter']})")
    if window and entity in FACT_ENTITIES and ent.time_column and mapping.get("window_days"):
        t = column_expr(ent, spec, ent.time_column)
        where.append(f"CAST(({t}) AS TIMESTAMP) >= current_timestamp() - INTERVAL {int(mapping['window_days'])} DAYS")
    if extra_where:
        where.append(f"({extra_where})")
    sql = "SELECT\n" + ",\n".join(exprs) + f"\nFROM {spec['source']}"
    if where:
        sql += "\nWHERE " + "\n  AND ".join(where)
    return sql


TEMPLATE = """# Quickstart BYOD mapping — map YOUR tables onto the Quickstart data contract (docs/BYOD.md).
# Values are SQL expressions over each source table. Unmapped optional columns use contract defaults.
version: 1
window_days: 90
max_rows_per_day: 250000
entities:
  customers:
    source: <catalog>.<schema>.<customers_table>
    columns:
      customer_id: CAST(<id_column> AS STRING)
      first_name: <first_name_column>
      last_name: <last_name_column>
      email: <email_column>
      city: <city_column>
      state: <state_column>
      signup_ts: <created_timestamp_column>
      updated_at: <updated_timestamp_column>
  products:
    source: <catalog>.<schema>.<products_table>
    columns:
      product_id: CAST(<id_column> AS STRING)
      product_name: <name_column>
      category: <category_column>
      unit_price: <price_column>
  orders:
    source: <catalog>.<schema>.<orders_table>
    columns:
      order_id: CAST(<id_column> AS STRING)
      customer_id: CAST(<customer_id_column> AS STRING)
      order_ts: <order_timestamp_column>
      status: lower(<status_column>)
  order_items:
    source: <catalog>.<schema>.<order_lines_table>
    columns:
      order_id: CAST(<order_id_column> AS STRING)
      line_no: <line_number_column>
      product_id: CAST(<product_id_column> AS STRING)
      quantity: <quantity_column>
      unit_price: <unit_price_column>
"""
