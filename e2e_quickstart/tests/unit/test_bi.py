"""Static checks for the business serving layer: executive dashboard, business alerts, Genie Agent definition."""

import json
import re
from pathlib import Path

import yaml

from launchpad import genie

ROOT = Path(__file__).resolve().parents[2]
DASH = ROOT / "src" / "dashboards" / "executive.lvdash.json"
BI_YML = ROOT / "resources" / "bi.yml"
GENIE = ROOT / "src" / "genie" / "lakeshore_analyst.json"

# CONTRACTS 6.2 tables that the BI layer may read (plus the metric view created by the launch job).
CONTRACT_TABLES = {
    "bronze_customers", "bronze_products", "bronze_stores", "bronze_orders", "bronze_clickstream", "bronze_tickets",
    "bronze_app_events", "lb_app_orders",
    "silver_customers", "silver_products", "silver_stores", "silver_orders", "silver_order_items",
    "silver_clickstream", "silver_tickets", "silver_app_orders",
    "gold_sales_lines", "gold_daily_sales", "gold_customer_360", "gold_product_performance", "gold_funnel_daily",
    "gold_ticket_insights", "gold_store_daily", "mv_lakeshore_sales",
}

KEYWORDS = {"select", "where", "group", "order", "by", "limit", "on", "as", "and", "or", "lateral", "view", "stack",
            "union", "all", "with", "case", "when", "then", "else", "end", "in", "is", "not", "null", "between",
            "interval", "cross", "join", "left", "inner", "from", "having", "desc", "asc", "distinct", "values"}


def _dash():
    return json.loads(DASH.read_text())


def _sql(ds) -> str:
    return "".join(ds["queryLines"])


def _ds_by_name(d):
    return {ds["name"]: ds for ds in d["datasets"]}


def _widgets(d):
    for page in d["pages"]:
        for item in page["layout"]:
            yield page, item


def _strip_strings(sql: str) -> str:
    return re.sub(r"'[^']*'", "''", sql)


def test_dashboard_parses_and_has_pages():
    d = _dash()
    assert d["datasets"], "no datasets"
    names = [p["displayName"] for p in d["pages"]]
    assert names[0] == "Overview"
    assert "Filters" in names
    assert all(p["pageType"] in ("PAGE_TYPE_CANVAS", "PAGE_TYPE_GLOBAL_FILTERS") for p in d["pages"])


def test_dataset_names_unique_and_nonempty():
    d = _dash()
    names = [ds["name"] for ds in d["datasets"]]
    assert len(names) == len(set(names))
    for ds in d["datasets"]:
        sql = _sql(ds).strip()
        assert sql.upper().startswith(("SELECT", "WITH")), ds["name"]
        assert sql.count(";") == 0, f"{ds['name']} must be exactly one statement"


def test_dataset_queries_use_only_unqualified_contract_tables():
    d = _dash()
    for ds in d["datasets"]:
        sql = _strip_strings(_sql(ds))
        # no catalog/schema qualification: names must resolve through dataset_catalog / dataset_schema
        assert not re.search(r"\b[a-z_]+\.[a-z_]+\.[a-z_]+", sql), f"{ds['name']} is qualified"
        ctes = set(re.findall(r"(?:with|,)\s*([a-z_][a-z0-9_]*)\s+as\s*\(", sql, re.I))
        refs = set(re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", sql, re.I))
        for r in refs:
            assert r.lower() in CONTRACT_TABLES or r.lower() in ctes, f"{ds['name']} references {r}"


def test_widget_names_are_valid_and_unique():
    d = _dash()
    seen = set()
    for _, item in _widgets(d):
        w = item["widget"]
        assert re.fullmatch(r"[A-Za-z0-9_-]+", w["name"]), w["name"]
        assert w["name"] not in seen, w["name"]
        seen.add(w["name"])


def test_widget_fields_exist_in_dataset_query():
    """Every encoding fieldName must be a query field name, every query field must use a column the dataset selects."""
    d = _dash()
    ds_map = _ds_by_name(d)
    for page, item in _widgets(d):
        w = item["widget"]
        if "spec" not in w:  # text widgets
            continue
        spec = w["spec"]
        queries = w.get("queries", [])
        assert queries, f"{w['name']} has no query"
        for q in queries:
            ds_name = q["query"]["datasetName"]
            assert ds_name in ds_map, f"{w['name']} -> unknown dataset {ds_name}"
            sql = _sql(ds_map[ds_name])
            field_names = {f["name"] for f in q["query"]["fields"]}
            for f in q["query"]["fields"]:
                for col in re.findall(r"`([^`]+)`", f["expression"]):
                    if col == "*":
                        continue
                    assert re.search(rf"\b{re.escape(col)}\b", sql), f"{w['name']}: column {col} not in {ds_name}"
            encs = spec.get("encodings", {})
            refs = []
            for key, enc in encs.items():
                if isinstance(enc, dict) and "fieldName" in enc:
                    refs.append(enc["fieldName"])
                if isinstance(enc, dict) and "fields" in enc:
                    refs += [x["fieldName"] for x in enc["fields"]]
                if isinstance(enc, dict) and "coordinates" in enc:
                    refs.append(enc["coordinates"]["fieldName"])
                if isinstance(enc, list):
                    refs += [x["fieldName"] for x in enc]
            if spec["widgetType"].startswith("filter-"):
                continue
            for ref in refs:
                assert ref in field_names, f"{w['name']}: encoding field {ref} not in query fields {field_names}"


def test_widget_versions_match_skill_rules():
    d = _dash()
    for _, item in _widgets(d):
        w = item["widget"]
        if "spec" not in w:
            continue
        t, v = w["spec"]["widgetType"], w["spec"]["version"]
        if t in ("counter", "table") or t.startswith("filter-"):
            assert v == 2, (w["name"], t, v)
        elif t in ("bar", "line"):
            assert v == 3, (w["name"], t, v)


def test_layout_rows_fit_grid_without_overlap():
    d = _dash()
    for page in d["pages"]:
        cells = set()
        for item in page["layout"]:
            p = item["position"]
            assert 0 <= p["x"] and p["x"] + p["width"] <= 6, (page["displayName"], item["widget"]["name"])
            assert p["width"] >= 1 and p["height"] >= 1
            for dx in range(p["width"]):
                for dy in range(p["height"]):
                    cell = (p["x"] + dx, p["y"] + dy)
                    assert cell not in cells, f"overlap in {page['displayName']} at {cell}"
                    cells.add(cell)


def test_bi_yml_resources_have_required_fields():
    y = yaml.safe_load(BI_YML.read_text())
    res = y["resources"]
    dash = res["dashboards"]["executive_dashboard"]
    assert dash["display_name"] == "Launchpad · Executive Overview"  # presets add "[e2e_quickstart] "
    assert dash["file_path"] == "../src/dashboards/executive.lvdash.json"
    assert dash["warehouse_id"] == "${resources.sql_warehouses.sql.id}"
    assert dash["parent_path"] == "/Workspace/Users/${workspace.current_user.userName}/e2e_quickstart"
    assert dash["embed_credentials"] is True
    assert dash["dataset_catalog"] == "${var.catalog}"
    assert dash["dataset_schema"] == "${resources.schemas.launchpad.name}"
    assert (ROOT / "src" / "dashboards" / "executive.lvdash.json").exists()

    alerts = res["alerts"]
    assert set(alerts) == {"revenue_drop", "sentiment_spike", "data_quality"}
    for key, a in alerts.items():
        assert a["display_name"].startswith("Launchpad · ") and "${var.instance}" not in a["display_name"], key
        assert a["warehouse_id"] == "${resources.sql_warehouses.sql.id}"
        # references the dashboard's folder so the bundle creates alerts after the folder exists
        assert a["parent_path"] == "${resources.dashboards.executive_dashboard.parent_path}"
        assert a["custom_summary"] and a["custom_description"], key
        assert a["query_text"].strip().upper().startswith("WITH") or "SELECT" in a["query_text"].upper(), key
        ev = a["evaluation"]
        assert ev["source"]["name"] in a["query_text"], key
        assert ev["comparison_operator"] in {"LESS_THAN", "GREATER_THAN"}, key
        assert ev["threshold"]["value"]["double_value"] > 0, key
        assert ev["notification"]["subscriptions"][0]["user_email"] == "${var.notification_email}", key
        assert a["schedule"]["pause_status"] == "PAUSED", key
        assert a["schedule"]["timezone_id"] == "${var.timezone}", key


def test_bi_alert_queries_use_bundle_variables_not_hardcoded_names():
    y = yaml.safe_load(BI_YML.read_text())
    for key, a in y["resources"]["alerts"].items():
        q = a["query_text"]
        assert not re.search(r"\b\w+_catalog\.", q) and "lpdev" not in q, key  # no hard-coded catalog
        for table in re.findall(r"\$\{var\.catalog\}\.\$\{var\.schema\}\.([a-z_]+)", q):
            assert table in CONTRACT_TABLES, (key, table)


def test_genie_definition_builds_with_unique_ids():
    definition = json.loads(GENIE.read_text())
    space = genie.build_serialized_space(definition, catalog="c", schema="s")
    assert space["version"] == 2
    ids = []
    for sq in space.get("config", {}).get("sample_questions", []):
        ids.append(sq["id"])
    ins = space.get("instructions", {})
    for ti in ins.get("text_instructions", []):
        ids.append(ti["id"])
    for ex in ins.get("example_question_sqls", []):
        ids.append(ex["id"])
    for bm in space.get("benchmarks", {}).get("questions", []):
        ids.append(bm["id"])
    assert len(ids) == len(set(ids)), "duplicate ids in serialized space"
    assert len(space["instructions"]["example_question_sqls"]) >= 8
    assert len(space["benchmarks"]["questions"]) >= 8
    assert len(space["config"]["sample_questions"]) == 6
    # placeholders resolved
    assert "{catalog}" not in json.dumps(space) and "{schema}" not in json.dumps(space)


def test_genie_tables_are_contract_tables():
    definition = json.loads(GENIE.read_text())
    for t in definition["tables"]:
        name = t["identifier"].split(".")[-1]
        assert name in CONTRACT_TABLES, name
        assert t.get("description"), name
