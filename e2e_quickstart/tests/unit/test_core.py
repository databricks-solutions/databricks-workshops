import json
from pathlib import Path

import pytest

from launchpad import genie, naming
from launchpad import state as st
from launchpad.config import JOB_PARAMETERS, LaunchpadConfig

REPO = Path(__file__).resolve().parents[2]


def test_config_defaults_and_paths():
    c = LaunchpadConfig(catalog="main")
    assert c.schema == "e2e_quickstart_launchpad" and c.demo_id == "e2e_quickstart"
    assert c.table("gold_daily_sales") == "`main`.`e2e_quickstart_launchpad`.`gold_daily_sales`"
    assert c.landing_path == "/Volumes/main/e2e_quickstart_launchpad/landing"
    assert c.state_dir == "/Volumes/main/e2e_quickstart_launchpad/state"
    assert c.lakebase_endpoint_name == "projects/e2e-quickstart-db/branches/production/endpoints/primary"
    assert c.lakebase_database == "databricks_postgres"
    assert c.tags("app") == {"launchpad": "e2e_quickstart", "launchpad_module": "app"}


def test_config_from_params_types_and_extra():
    c = LaunchpadConfig.from_params({"catalog": " cat ", "budget_usd": "750", "history_days": "30", "scale": "0.5",
                                     "sql_warehouse_id": "", "mode": "history"})
    assert c.catalog == "cat" and c.budget_usd == 750.0 and c.history_days == 30 and c.scale == 0.5
    assert c.sql_warehouse_id is None
    assert c.extra == {"mode": "history"}


@pytest.mark.parametrize("bad", [{"catalog": ""}, {"catalog": "a;drop"}, {"catalog": "c", "data_mode": "real"},
                                 {"catalog": "c", "schema": "x y"}])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        LaunchpadConfig(**bad)


def test_config_tags_rejects_unknown_module():
    with pytest.raises(ValueError):
        LaunchpadConfig(catalog="c").tags("nope")


def test_from_widgets_creates_missing_widgets():
    class FakeWidgets:
        def __init__(self):
            self.vals = {"catalog": "main", "budget_usd": "1000"}

        def get(self, name):
            if name not in self.vals:
                raise KeyError(name)
            return self.vals[name]

        def text(self, name, default):
            self.vals[name] = default

    class FakeDbutils:
        widgets = FakeWidgets()

    c = LaunchpadConfig.from_widgets(FakeDbutils(), defaults={"schema": "lp_test"})
    assert c.catalog == "main" and c.schema == "lp_test"
    assert set(JOB_PARAMETERS) <= set(FakeDbutils.widgets.vals)


def test_from_env():
    c = LaunchpadConfig.from_env({"LP_CATALOG": "c", "LP_SCHEMA": "s", "LP_RT_WAREHOUSE_ID": "rt1",
                                  "DATABRICKS_APP_NAME": "launchpad-ops"})
    assert (c.catalog, c.schema, c.rt_warehouse_id, c.app_name) == ("c", "s", "rt1", "launchpad-ops")


def test_state_registry_is_idempotent():
    s = st.empty_state("c", "s")
    st.add_registry_entry(s, "genie_space", "123", "x")
    st.add_registry_entry(s, "genie_space", "123", "y")
    assert len(s["registry"]) == 1 and s["registry"][0]["name"] == "y"
    assert st.remove_registry_entry(s, "genie_space", "123") and s["registry"] == []


def test_state_setting_change_keeps_first_before():
    s = st.empty_state("c", "s")
    st.record_setting_change(s, "embed_domains", ["a"], ["a", "b"])
    st.record_setting_change(s, "embed_domains", ["a", "b"], ["a", "b", "c"])
    (c,) = s["settings_changes"]
    assert c["before"] == ["a"] and c["after"] == ["a", "b", "c"]


def test_state_mission_status_validated():
    s = st.empty_state("c", "s")
    st.set_mission(s, "M0", "done", "ok")
    assert s["missions"]["M0"]["status"] == "done"
    with pytest.raises(ValueError):
        st.set_mission(s, "M1", "great")


def test_state_merge_defaults_fills_missing_keys():
    data = {"version": 1, "resources": {"jobs": {"daily": 1}}}
    merged = st._merge_defaults(data, st.empty_state("c", "s"))
    assert merged["resources"]["jobs"] == {"daily": 1}
    assert merged["registry"] == [] and "app" in merged["resources"]


def test_naming_helpers():
    assert naming.is_launchpad_name("launchpad-02-daily")
    assert naming.is_launchpad_name("Quickstart · Revenue drop")
    assert naming.is_launchpad_name("[e2e_quickstart] Quickstart Serverless SQL")
    assert naming.is_launchpad_name("quickstart lakehouse rt") and naming.is_launchpad_name("Quickstart Ops Console")
    assert not naming.is_launchpad_name("my-launchpad-copy")
    assert not naming.is_launchpad_name(None)
    assert naming.alert_name("Spend 80%") == "[e2e_quickstart] Quickstart · Spend 80%"
    # bundle presets put "[e2e_quickstart] " in front of every bundle resource name
    assert naming.is_launchpad_name("[e2e_quickstart] launchpad-02-daily")
    assert naming.is_launchpad_name("e2e-quickstart-ops") and naming.is_launchpad_name("e2e_quickstart_launchpad")
    assert not naming.is_launchpad_name("[some_other_workshop] launchpad-02-daily")
    assert naming.strip_workshop_prefix("[e2e_quickstart] launchpad-02-daily") == "launchpad-02-daily"
    assert naming.strip_workshop_prefix("Quickstart · Revenue drop") == "Quickstart · Revenue drop"
    assert naming.JOB_DAILY == "[e2e_quickstart] launchpad-02-daily"


def test_genie_definition_builds_valid_space():
    definition = json.loads((REPO / "src/genie/lakeshore_analyst.json").read_text())
    space = genie.build_serialized_space(definition, "cat", "sch")
    assert space["version"] == 2
    ids = [t["identifier"] for t in space["data_sources"]["tables"]]
    assert ids == sorted(ids) and all(i.startswith("cat.sch.") for i in ids)
    assert "{catalog}" not in json.dumps(space)
    # every id unique and 32 hex chars
    all_ids = []
    for key in ("sample_questions",):
        all_ids += [q["id"] for q in space["config"][key]]
    for key in ("text_instructions", "example_question_sqls"):
        all_ids += [x["id"] for x in space["instructions"][key]]
    assert len(all_ids) == len(set(all_ids)) and all(len(i) == 32 for i in all_ids)
    # text normalized to list of lines
    sql = space["instructions"]["example_question_sqls"][0]["sql"]
    assert isinstance(sql, list) and sql[0].endswith("\n")
    # deterministic
    assert genie.build_serialized_space(definition, "cat", "sch") == space


def test_genie_lists_sorted_by_id():
    definition = json.loads((REPO / "src/genie/lakeshore_analyst.json").read_text())
    space = genie.build_serialized_space(definition, "cat", "sch")
    ins = space["instructions"]
    for lst in (space["config"]["sample_questions"], ins["text_instructions"], ins["example_question_sqls"],
                space.get("benchmarks", {}).get("questions", [])):
        ids = [x["id"] for x in lst]
        assert ids == sorted(ids)
