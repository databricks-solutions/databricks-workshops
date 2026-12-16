import pytest

from launchpad.byod import mapping as bm
from launchpad.byod.contract import ENTITIES
from launchpad.byod.validate import validate

GOOD = {
    "version": 1, "window_days": 90,
    "entities": {
        "customers": {"source": "acme.crm.customers", "columns": {"customer_id": "CAST(id AS STRING)", "email": "email"}},
        "products": {"source": "acme.erp.items", "columns": {"product_id": "sku_id", "product_name": "title", "unit_price": "price"}},
        "orders": {"source": "acme.sales.orders", "filter": "test = false",
                   "columns": {"order_id": "id", "customer_id": "cust", "order_ts": "created", "status": "lower(st)"}},
        "order_items": {"source": "acme.sales.lines",
                        "columns": {"order_id": "oid", "line_no": "n", "product_id": "pid", "quantity": "q", "unit_price": "p"}},
    },
}


def test_structure_ok():
    assert bm.check_structure(GOOD) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda m: m["entities"].pop("orders"), "required entity `orders`"),
    (lambda m: m["entities"]["orders"]["columns"].pop("order_ts"), "orders.columns.order_ts is required"),
    (lambda m: m["entities"]["customers"].update(source="crm.customers"), "3-part table name"),
    (lambda m: m["entities"]["customers"]["columns"].update(nope="x"), "not a contract column"),
    (lambda m: m["entities"]["orders"].update(filter="1=1; DROP TABLE x"), "forbidden token"),
    (lambda m: m["entities"]["orders"]["columns"].update(status="x -- comment"), "forbidden token"),
    (lambda m: m.update(window_days=0), "window_days"),
])
def test_structure_problems(mutate, needle):
    import copy
    m = copy.deepcopy(GOOD)
    mutate(m)
    assert any(needle in p for p in bm.check_structure(m)), bm.check_structure(m)


def test_render_select_defaults_casts_and_window():
    sql = bm.render_select("orders", GOOD)
    assert "CAST((id) AS STRING) AS `order_id`" in sql
    assert "CAST(('web') AS STRING) AS `channel`" in sql  # default for unmapped column
    assert "FROM acme.sales.orders" in sql and "(test = false)" in sql
    assert "INTERVAL 90 DAYS" in sql
    raw = bm.render_select("orders", GOOD, cast=False, window=False)
    assert "CAST" not in raw.split("FROM")[0] and "INTERVAL" not in raw


def test_every_contract_entity_renders():
    for name in GOOD["entities"]:
        sql = bm.render_select(name, GOOD)
        for col in ENTITIES[name].column_names:
            assert f"AS `{col}`" in sql


def test_template_is_parseable_and_flags_placeholders():
    m = bm.loads(bm.TEMPLATE)
    problems = bm.check_structure(m)
    assert any("3-part table name" in p for p in problems)  # placeholders aren't real tables


class FakeExec:
    """Answers the validator's queries with canned results keyed on SQL fragments."""

    def __init__(self, fail_on=None, dup=0, match=1.0, bad_cast=0, bad_status=0):
        self.fail_on, self.dup, self.match, self.bad_cast, self.bad_status = fail_on, dup, match, bad_cast, bad_status
        self.sql = []

    def __call__(self, sql):
        self.sql.append(sql)
        assert sql.lstrip().upper().startswith("SELECT"), sql  # read-only
        if self.fail_on and self.fail_on in sql and "LIMIT 0" in sql:
            raise RuntimeError("[TABLE_OR_VIEW_NOT_FOUND] boom")
        if "LIMIT 0" in sql:
            return []
        if "dup_keys" in sql:
            return [{"n": 1000, "null_keys": 0, "dup_keys": self.dup}]
        if "try_cast" in sql:
            return [{"order_id": 0, "status": self.bad_cast}]
        if "NOT IN" in sql:
            return [{"bad": self.bad_status, "sample": ["COMPLETE"] if self.bad_status else []}]
        if "max_per_day" in sql:
            return [{"lo": "2026-09-01", "hi": "2026-12-01", "days": 90, "max_per_day": 500}]
        if "match_rate" in sql:
            return [{"match_rate": self.match}]
        return []


def test_validate_happy_path():
    r = validate(GOOD, FakeExec())
    assert r.ok, r.to_markdown()
    assert r.counts["FAIL"] == 0
    assert any(c.check == "PII" for c in r.checks)


def test_validate_compile_failure_is_fail():
    r = validate(GOOD, FakeExec(fail_on="acme.sales.lines"))
    assert not r.ok
    assert any(c.entity == "order_items" and c.check == "compiles" and c.status == "FAIL" for c in r.checks)


def test_validate_duplicates_and_bad_refs():
    r = validate(GOOD, FakeExec(dup=200, match=0.2))
    assert not r.ok
    assert any(c.check == "keys unique" and c.status == "FAIL" for c in r.checks)
    assert any("→" in c.check and c.status == "FAIL" for c in r.checks)


def test_validate_domain_values_warn():
    r = validate(GOOD, FakeExec(bad_status=12))
    assert r.ok
    assert any(c.check == "values of status" and c.status == "WARN" for c in r.checks)


def test_validate_structure_short_circuits_without_queries():
    ex = FakeExec()
    r = validate({"entities": {}}, ex)
    assert not r.ok and ex.sql == []


def test_dimensions_are_not_windowed_but_facts_are():
    cust = bm.render_select("customers", GOOD)
    orders = bm.render_select("orders", GOOD)
    assert "INTERVAL" not in cust          # customers that haven't changed recently must still be exported
    assert "INTERVAL 90 DAYS" in orders


def test_validator_skips_time_window_for_dimensions():
    r = validate(GOOD, FakeExec())
    windows = {c.entity for c in r.checks if c.check == "time window"}
    assert "customers" not in windows and "orders" in windows


def test_bronze_schemas_match_the_byod_contract():
    """The pipeline's explicit Auto Loader schemas must list exactly the contract columns, in contract order."""
    import re
    from pathlib import Path

    from launchpad.byod.contract import ENTITIES

    sql = (Path(__file__).resolve().parents[2] / "src/pipeline/bronze.sql").read_text()
    for ent in ("customers", "products", "stores", "orders", "clickstream", "tickets"):
        m = re.search(r"/" + ent + r"/'.*?schema => '([^']*)'", sql, re.S)
        assert m, ent
        cols = [c.strip().split()[0] for c in re.split(r",\s*(?![^<]*>)", m.group(1))]
        expected = ENTITIES[ent].column_names if ent != "orders" else [
            c for c in ENTITIES["orders"].column_names if c != "updated_at"] + ["items", "updated_at"]
        assert cols == expected, (ent, cols, expected)
