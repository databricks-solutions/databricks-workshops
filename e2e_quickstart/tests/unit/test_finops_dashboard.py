"""FinOps dashboard file: structure, no hard-coded catalog/schema, widget <-> dataset field contract."""

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DASH = ROOT / "src" / "dashboards" / "finops.lvdash.json"


@pytest.fixture(scope="module")
def dash():
    return json.loads(DASH.read_text())


def _sql(ds):
    return "".join(ds["queryLines"])


def test_one_statement_per_dataset(dash):
    for ds in dash["datasets"]:
        sql = _sql(ds).strip()
        assert sql and ";" not in sql, ds["name"]


def test_no_hard_coded_catalog_or_schema(dash):
    text = DASH.read_text()
    assert not re.search(r"\b\w+_catalog\.", text)  # no hard-coded catalog
    # every fin_* reference is unqualified so dataset_catalog / dataset_schema apply
    for ds in dash["datasets"]:
        for table in re.findall(r"\bFROM\s+(\S+)|JOIN\s+(\S+)", _sql(ds), flags=re.I):
            name = next(t for t in table if t)
            if name.startswith("fin_"):
                assert "." not in name, (ds["name"], name)


def test_widgets_reference_known_datasets_and_matching_fields(dash):
    datasets = {d["name"] for d in dash["datasets"]}
    names = set()
    for page in dash["pages"]:
        for item in page["layout"]:
            widget = item["widget"]
            assert widget["name"] not in names, widget["name"]
            names.add(widget["name"])
            if "queries" not in widget:
                continue  # text boxes
            q = widget["queries"][0]["query"]
            assert q["datasetName"] in datasets, (widget["name"], q["datasetName"])
            fields = {f["name"] for f in q["fields"]}
            enc = widget["spec"]["encodings"]
            for key, val in enc.items():
                if isinstance(val, dict) and "fieldName" in val:
                    assert val["fieldName"] in fields, (widget["name"], key, val["fieldName"])
                for sub in (val.get("fields", []) if isinstance(val, dict) else []):
                    assert sub["fieldName"] in fields, (widget["name"], key, sub["fieldName"])
                if key == "columns":
                    for col in val:
                        assert col["fieldName"] in fields, (widget["name"], col["fieldName"])


def test_layout_fits_six_column_grid(dash):
    for page in dash["pages"]:
        for item in page["layout"]:
            p = item["position"]
            assert 0 <= p["x"] <= 5 and p["x"] + p["width"] <= 6, item["widget"]["name"]
            assert p["width"] >= 1 and p["height"] >= 1


def test_expected_pages_and_datasets(dash):
    assert [p["displayName"] for p in dash["pages"]] == ["Quickstart spend", "Platform usage"]
    names = {d["name"] for d in dash["datasets"]}
    for required in ("kpi", "by_module", "guard_events", "platform_kpi", "warehouse_uptime"):
        assert required in names
    assert "burn_down" not in names  # the spend-limit contract: no plan curve on this dashboard
    kpi = next(d for d in dash["datasets"] if d["name"] == "kpi")
    assert "FROM fin_spend_limit" in _sql(kpi)
