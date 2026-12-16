"""State-file writers share one JSON file without compare-and-swap: update() must survive a concurrent writer and
apply_changes() must keep other writers' additions (seen as a real race: provision vs lakebase_setup, cost guard vs
lakebase_sync)."""

import copy

from launchpad import state


class Store:
    def __init__(self, data, clobber_once=None):
        self.data = copy.deepcopy(data)
        self.clobber_once = clobber_once   # simulates another writer saving a stale copy right after our save
        self.saves = 0

    def load(self, *a, **k):
        return copy.deepcopy(self.data)

    def save(self, w, c, s, st):
        self.saves += 1
        self.data = copy.deepcopy(st)
        if self.clobber_once:
            self.data = copy.deepcopy(self.clobber_once)
            self.clobber_once = None


def test_update_reapplies_after_a_concurrent_overwrite(monkeypatch):
    base = {"registry": [], "resources": {"a": 1}}
    stale_other = {"registry": [{"type": "synced_table", "id": "t1"}], "resources": {"a": 1}}  # their write, without ours
    store = Store(base, clobber_once=stale_other)
    monkeypatch.setattr(state, "load", store.load)
    monkeypatch.setattr(state, "save", store.save)
    state.update(None, "c", "s", lambda s: state.add_registry_entry(s, "lakebase_branch", "b1", "dev"), settle_s=0)
    ids = {(e["type"], e["id"]) for e in store.data["registry"]}
    assert ids == {("synced_table", "t1"), ("lakebase_branch", "b1")}   # both writers' changes survive
    assert store.saves == 2


def test_update_without_changes_does_not_write(monkeypatch):
    store = Store({"registry": []})
    monkeypatch.setattr(state, "load", store.load)
    monkeypatch.setattr(state, "save", store.save)
    state.update(None, "c", "s", lambda s: None, settle_s=0)
    assert store.saves == 0


def test_apply_changes_is_a_three_way_merge():
    original = {"registry": [{"type": "genie_space", "id": "g"}, {"type": "serving_endpoint", "id": "old"}],
                "resources": {"app": {"name": "x"}, "lakebase": {}}, "missions": {"M0": {"status": "pending"}}}
    mine = copy.deepcopy(original)                       # e.g. the cost guard / provision working copy
    mine["registry"] = [e for e in mine["registry"] if e["id"] != "old"]          # I deleted an expired endpoint
    mine["registry"].append({"type": "metric_view", "id": "mv"})                   # and registered something
    mine["resources"]["app"]["url"] = "https://app"
    fresh = copy.deepcopy(original)                      # meanwhile another writer:
    fresh["registry"].append({"type": "synced_table", "id": "t1"})
    fresh["resources"]["lakebase"] = {"project": "p"}
    fresh["missions"]["M0"] = {"status": "done"}
    state.apply_changes(fresh, original, mine)
    ids = {e["id"] for e in fresh["registry"]}
    assert ids == {"g", "mv", "t1"}                      # my add + my delete + their add
    assert fresh["resources"]["lakebase"] == {"project": "p"} and fresh["resources"]["app"]["url"] == "https://app"
    assert fresh["missions"]["M0"]["status"] == "done"   # untouched by me -> theirs kept
