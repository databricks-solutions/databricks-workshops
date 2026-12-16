"""Genie space (Genie Agent) definition → serialized_space: the bundle resource, and create/update via the REST API.

Definitions live in `src/genie/*.json` with `{catalog}` / `{schema}` placeholders. Text fields may be given as a
string or list of strings; they are normalized to the list-of-lines format the API expects. IDs are generated
deterministically from content so re-provisioning produces stable output.

The Lakeshore Analyst is a bundle resource: `scripts/build_genie_resource.py` renders `resources/genie.yml` from
`src/genie/lakeshore_analyst.json` with `bundle_resource()`. `create_or_update_space` is kept for changes applied
through the API (mission P7, the `launchpad-genie-agent` skill).
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from . import api, naming


def _lines(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    text = str(value)
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]] if len(parts) > 1 else [text]


def _id(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def _fmt(obj: Any, params: dict) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in params.items():
            out = out.replace("{" + k + "}", str(v))
        return out
    if isinstance(obj, list):
        return [_fmt(x, params) for x in obj]
    if isinstance(obj, dict):
        return {k: _fmt(v, params) for k, v in obj.items()}
    return obj


def build_serialized_space(definition: dict, catalog: str, schema: str) -> dict:
    """Turn a Launchpad Genie definition into the API's serialized_space (version 2) dict."""
    d = _fmt(copy.deepcopy(definition), {"catalog": catalog, "schema": schema})
    tables = []
    for t in d.get("tables", []):
        entry = {"identifier": t["identifier"]}
        cols = []
        for c in t.get("columns", []):
            cc: dict[str, Any] = {"column_name": c["name"]}
            if c.get("description"):
                cc["description"] = _lines(c["description"])
            if c.get("synonyms"):
                cc["synonyms"] = list(c["synonyms"])
            cc["enable_format_assistance"] = bool(c.get("format_assistance", True))
            if c.get("entity_matching"):
                cc["enable_entity_matching"] = True
            cols.append(cc)
        if cols:
            entry["column_configs"] = sorted(cols, key=lambda x: x["column_name"])
        if t.get("description"):
            entry["description"] = _lines(t["description"])
        tables.append(entry)
    tables.sort(key=lambda x: x["identifier"])

    space: dict[str, Any] = {"version": 2, "data_sources": {"tables": tables}}
    if d.get("sample_questions"):
        space["config"] = {
            "sample_questions": [{"id": _id("sq", q), "question": _lines(q)} for q in d["sample_questions"]]
        }
    instructions: dict[str, Any] = {}
    if d.get("text_instructions"):
        text = d["text_instructions"]
        text = "\n".join(text) if isinstance(text, list) else text
        instructions["text_instructions"] = [{"id": _id("ti", text), "content": _lines(text)}]
    if d.get("example_sqls"):
        instructions["example_question_sqls"] = [
            {"id": _id("ex", e["question"]), "question": _lines(e["question"]), "sql": _lines(e["sql"])}
            for e in d["example_sqls"]
        ]
    if d.get("join_specs"):
        specs = []
        for j in d["join_specs"]:
            specs.append({
                "id": _id("js", j["left"], j["right"], j["sql"]),
                "left": {"identifier": j["left"], "alias": j["left"].split(".")[-1]},
                "right": {"identifier": j["right"], "alias": j["right"].split(".")[-1]},
                "sql": _lines(j["sql"]),
            })
        instructions["join_specs"] = specs
    snippets: dict[str, list] = {}
    for kind in ("filters", "expressions", "measures"):
        for s in d.get("sql_snippets", {}).get(kind, []):
            snippets.setdefault(kind, []).append({
                "id": _id(kind, s["display_name"]),
                "sql": _lines(s["sql"]),
                "display_name": s["display_name"],
                **({"instruction": _lines(s["instruction"])} if s.get("instruction") else {}),
                **({"synonyms": list(s["synonyms"])} if s.get("synonyms") else {}),
            })
    if snippets:
        instructions["sql_snippets"] = snippets
    if instructions:
        space["instructions"] = instructions
    _sort_by_id(space)
    if d.get("benchmarks"):
        space["benchmarks"] = {
            "questions": [
                {
                    "id": _id("bm", b["question"]),
                    "question": _lines(b["question"]),
                    "answer": [{"format": "SQL", "content": _lines(b["sql"])}],
                }
                for b in d["benchmarks"]
            ]
        }
    space.get("benchmarks", {}).get("questions", []).sort(key=lambda x: x["id"])
    return space


def _sort_by_id(space: dict) -> None:
    """The API rejects id-bearing lists that aren't sorted by id ("Invalid export proto: ... must be sorted")."""
    (space.get("config") or {}).get("sample_questions", []).sort(key=lambda x: x["id"])
    ins = space.get("instructions") or {}
    for key in ("text_instructions", "example_question_sqls", "join_specs", "sql_functions"):
        if key in ins:
            ins[key].sort(key=lambda x: x["id"])
    for items in (ins.get("sql_snippets") or {}).values():
        items.sort(key=lambda x: x["id"])


def table_identifiers(definition: dict, catalog: str, schema: str) -> list[str]:
    return [t["identifier"] for t in build_serialized_space(definition, catalog, schema)["data_sources"]["tables"]]


# Bundle references the resource uses: the schema and the Serverless SQL warehouse come from the bundle. The parent
# folder is the dashboards' folder, written out (the CLI prefixes /Workspace to a genie_spaces parent_path that
# doesn't start with it, so the alerts' `${resources.dashboards...parent_path}` trick doesn't work here); depending on
# the executive dashboard makes sure the folder exists first.
BUNDLE_CATALOG = "${var.catalog}"
BUNDLE_SCHEMA = "${resources.schemas.launchpad.name}"
BUNDLE_WAREHOUSE = "${resources.sql_warehouses.sql.id}"
BUNDLE_PARENT_PATH = "/Workspace/Users/${workspace.current_user.userName}/" + naming.UI_FOLDER
SETUP_RUN = "job_runs.setup_run"
FOLDER_DASHBOARD = "dashboards.executive_dashboard"


def bundle_resource(definition: dict) -> dict:
    """The `genie_spaces` bundle resource for a definition. Genie refuses tables that don't exist, so it waits for
    the deploy-time setup run (`job_runs.setup_run`), which builds them. Its title is the base title: presets.name_prefix
    adds the workshop prefix."""
    return {
        "title": naming.GENIE_SPACE_BASE_TITLE,
        "description": definition.get("description", ""),
        "warehouse_id": BUNDLE_WAREHOUSE,
        "parent_path": BUNDLE_PARENT_PATH,
        "lifecycle": {"depends_on": [{"resource": SETUP_RUN}, {"resource": FOLDER_DASHBOARD}]},
        "serialized_space": build_serialized_space(definition, BUNDLE_CATALOG, BUNDLE_SCHEMA),
    }


def find_space_by_title(w, title: str, parent_path: str | None = None) -> dict | None:
    """First Genie space with this title (and, when the API reports one, this parent folder)."""
    want = (parent_path or "").rstrip("/")
    want = want[len("/Workspace"):] if want.startswith("/Workspace/") else want
    token = None
    while True:
        resp = api.call(w, "GET", "/api/2.0/genie/spaces", query={"page_token": token} if token else None) or {}
        for s in resp.get("spaces", []) or []:
            if s.get("title") != title:
                continue
            have = (s.get("parent_path") or "").rstrip("/")
            have = have[len("/Workspace"):] if have.startswith("/Workspace/") else have
            if not want or not have or have == want:
                return s
        token = resp.get("next_page_token")
        if not token:
            return None


def create_or_update_space(w, *, definition: dict, catalog: str, schema: str, warehouse_id: str,
                           parent_path: str, title: str | None = None,
                           space_id: str | None = None) -> str:
    """Create the space, or update it in place if `space_id` (or a space with the same title) exists.
    Without `title`, an update keeps the space's current title and a create uses the default title."""
    serialized = json.dumps(build_serialized_space(definition, catalog, schema))
    description = definition.get("description", "")
    existing_id = space_id
    if not existing_id:
        found = find_space_by_title(w, title or naming.GENIE_SPACE_TITLE)
        existing_id = found.get("space_id") if found else None
    existing = api.get_or_none(w, f"/api/2.0/genie/spaces/{existing_id}") if existing_id else None
    body = {"title": title or (existing or {}).get("title") or naming.GENIE_SPACE_TITLE, "description": description,
            "warehouse_id": warehouse_id, "serialized_space": serialized}
    if existing:
        api.call(w, "PATCH", f"/api/2.0/genie/spaces/{existing_id}", body=body)
        return existing_id
    resp = api.call(w, "POST", "/api/2.0/genie/spaces", body={**body, "parent_path": parent_path})
    return resp["space_id"]
