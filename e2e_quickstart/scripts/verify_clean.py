"""Independent post-teardown check: is anything from a Quickstart deployment still there?

  uv run --no-sync python scripts/verify_clean.py -p <profile> --state-file /tmp/state.json [--git-folder <path>]

Uses the exact ids saved from the deployment's state file (not the teardown module's own discovery) plus
name/tag sweeps, so it's a second opinion on TEARDOWN. Exit code 1 if anything remains.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from launchpad import api, naming  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--profile", required=True)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--git-folder", help="your Git folder (must still exist)")
    a = ap.parse_args()
    w = api.client(a.profile)
    s = json.load(open(a.state_file))
    r = s["resources"]
    me = api.current_user(w)
    left: list[str] = []

    def gone(label: str, path: str) -> None:
        if api.get_or_none(w, path) is not None:
            left.append(label)

    gone(f"app {r['app']['name']}", f"/api/2.0/apps/{r['app']['name']}")
    for k, jid in (r.get("jobs") or {}).items():
        if api.get_or_none(w, "/api/2.2/jobs/get", {"job_id": jid}) is not None:
            left.append(f"job {k} {jid}")
    for pid in [r.get("pipeline_id"), *s.get("_sync_pipeline_ids", [])]:
        if pid:
            p = api.get_or_none(w, f"/api/2.0/pipelines/{pid}")
            if p and p.get("state") != "DELETED":
                left.append(f"pipeline {pid}")
    for wid in (r.get("sql_warehouse_id"), r.get("rt_warehouse_id")):
        wh = api.get_or_none(w, f"/api/2.0/sql/warehouses/{wid}") if wid else None
        if wh and wh.get("state") != "DELETED":
            left.append(f"warehouse {wid} ({wh.get('state')})")
    for k, did in (r.get("dashboards") or {}).items():
        d = api.get_or_none(w, f"/api/2.0/lakeview/dashboards/{did}")
        if d and d.get("lifecycle_state") != "TRASHED":
            left.append(f"dashboard {k}")
    if r.get("genie_space_id"):
        gone("genie space", f"/api/2.0/genie/spaces/{r['genie_space_id']}")
    # The Genie Agent is a bundle resource now: also sweep by its deployed title (an id missing from the state file,
    # e.g. a deploy whose launch never ran, would otherwise go unnoticed).
    spaces = (api.get_or_none(w, "/api/2.0/genie/spaces") or {}).get("spaces", [])
    left += [f"genie space {x.get('title')} {x.get('space_id')}" for x in spaces
             if x.get("title") == naming.GENIE_SPACE_TITLE and x.get("space_id") != r.get("genie_space_id")]
    alerts = (api.get_or_none(w, "/api/2.0/alerts", {"page_size": 200}) or {}).get("alerts", [])
    left += [f"alert {x['display_name']}" for x in alerts
             if naming.strip_workshop_prefix(x["display_name"]).startswith(f"{naming.DISPLAY_PREFIX} ·")
             and x.get("lifecycle_state") != "TRASHED"]
    proj = (r.get("lakebase") or {}).get("project")
    if proj:
        gone(f"lakebase project {proj}", f"/api/2.0/postgres/projects/{proj}")
    gone(f"schema {s['catalog']}.{s['schema']}", f"/api/2.1/unity-catalog/schemas/{s['catalog']}.{s['schema']}")
    from databricks.sdk.errors import NotFound

    probes = {  # SDK-native lookups (deliberately not teardown's code paths)
        "serving_endpoint": lambda k: w.serving_endpoints.get(k),
        "vector_search_endpoint": lambda k: w.vector_search_endpoints.get_endpoint(k),
        "vector_search_index": lambda k: w.vector_search_indexes.get_index(k),
        "share": lambda k: w.shares.get(k),
        "recipient": lambda k: w.recipients.get(k),
        "registered_model": lambda k: w.registered_models.get(k),
        "experiment": lambda k: w.experiments.get_experiment(k).experiment,
        "lakebase_branch": lambda k: w.postgres.get_branch(k),
    }
    for e in s.get("registry", []):
        if e["type"] == "synced_table":
            gone(f"synced table {e['id']}", f"/api/2.0/postgres/synced_tables/{e['id']}")
        elif e["type"] in probes:
            try:
                obj = probes[e["type"]](e["id"])
            except NotFound:
                continue
            except Exception as exc:  # the parent (schema/project) being gone can surface as other errors
                if "does not exist" in str(exc).lower() or "not found" in str(exc).lower():
                    continue
                left.append(f"{e['type']} {e['id']} (lookup error: {str(exc)[:120]})")
                continue
            if getattr(obj, "lifecycle_stage", None) == "deleted":
                continue
            left.append(f"{e['type']} {e['id']}")
    for folder in (f"/Users/{me}/{naming.UI_FOLDER}", f"/Users/{me}/.bundle/{naming.BUNDLE_NAME}"):
        if api.get_or_none(w, "/api/2.0/workspace/get-status", {"path": folder}) is not None:
            left.append(f"folder {folder}")
    skills = (api.get_or_none(w, "/api/2.0/workspace/list", {"path": f"/Users/{me}/.assistant/skills"}) or {})
    left += [f"skill {o['path']}" for o in skills.get("objects", []) or [] if o["path"].rsplit("/", 1)[-1].startswith("launchpad-")]
    for c in s.get("settings_changes", []):
        v = api.get_or_none(w, f"/api/2.1/settings/{c['setting']}") or {}
        eff = (v.get("effective_boolean_val") or {}).get("value")
        if eff is not None and eff != c["before"]:
            left.append(f"setting {c['setting']} is {eff}, expected restored to {c['before']}")
    if a.git_folder and api.get_or_none(w, "/api/2.0/workspace/get-status", {"path": a.git_folder}) is None:
        left.append(f"!! the Git folder {a.git_folder} was deleted (it must be kept)")

    if left:
        print("LEFTOVERS:\n  " + "\n  ".join(left))
        sys.exit(1)
    print("CLEAN: no Quickstart resources remain" + (f"; Git folder {a.git_folder} kept" if a.git_folder else ""))


if __name__ == "__main__":
    main()
