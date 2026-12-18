"""Static consistency checks across docs, notebooks, skills and the library (no workspace needed)."""

import ast
import importlib
import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


NOTEBOOK_HEADER = "# Databricks notebook source\n"
ROOT_NOTEBOOKS = ["START_HERE.py", "TEARDOWN.py"]


def _cells(path: Path) -> list[tuple[str, str]]:
    """(kind, text) cells of a Databricks source-format notebook: "magic" (markdown, %pip, ...) or "code"."""
    text = path.read_text()
    assert text.startswith(NOTEBOOK_HEADER), f"{path.name} must start with {NOTEBOOK_HEADER!r}"
    cells = []
    for raw in text[len(NOTEBOOK_HEADER):].split("\n# COMMAND ----------\n"):
        lines = raw.strip("\n").split("\n")
        if all(line.startswith("# MAGIC") for line in lines):
            cells.append(("magic", "\n".join(line[len("# MAGIC "):] for line in lines)))
        else:
            cells.append(("code", "\n".join(lines)))
    return cells


def _notebook_code(path: Path) -> str:
    return "\n".join(text for kind, text in _cells(path) if kind == "code")


@pytest.mark.parametrize("name", ROOT_NOTEBOOKS)
def test_root_notebooks_are_source_format_and_valid_python(name):
    cells = _cells(REPO / name)
    assert cells[0][0] == "magic" and cells[0][1].startswith("%md"), "first cell is the notebook's introduction"
    assert any(kind == "magic" and text.startswith("%pip install") for kind, text in cells)
    for kind, text in cells:
        if kind == "code":
            ast.parse(text)  # every code cell compiles


def test_no_ipynb_notebooks():
    found = [p for p in REPO.rglob("*.ipynb") if not ({"node_modules", ".venv"} & set(p.parts))]
    assert not found, f"databricks-workshops allows only source-format notebooks: {found}"


def test_root_notebooks_match_their_generator():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_notebooks", REPO / "scripts" / "build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, cells in (("START_HERE.py", mod.START_HERE), ("TEARDOWN.py", mod.TEARDOWN)):
        assert (REPO / name).read_text() == mod.render(cells), f"{name} is stale: run scripts/build_notebooks.py"


def test_bundle_target_follows_the_workspace_host():
    from launchpad import deployer
    shipped = yaml.safe_load((REPO / "databricks.yml").read_text())["targets"]
    assert deployer.bundle_targets(str(REPO)) == shipped
    assert list(shipped) == ["dev"], "the public bundle ships only the default target (no workspace-specific hosts)"
    targets = {**shipped, "team": {"workspace": {"host": "https://team-workspace.cloud.databricks.com"},
                                   "variables": {"catalog": "team_catalog"}}}
    assert deployer.target_for_host(targets, "https://team-workspace.cloud.databricks.com/") == "team"
    assert deployer.target_for_host(targets, "https://adb-123.azuredatabricks.net") == "dev"
    assert deployer.target_for_host(targets, None) == "dev"
    assert deployer.target_variables(targets, "team") == {"catalog": "team_catalog"}
    assert deployer.target_variables(targets, "dev") == {}


def _calls(code: str):
    """module.attr references like preflight.run_preflight, teardown.format_table."""
    return set(re.findall(r"\b(preflight|verify|teardown|deployer|launcher|state|provision|skills|genie|chapters|context)\.([a-z_]+)\(", code))


@pytest.mark.parametrize("name", ROOT_NOTEBOOKS)
def test_root_notebooks_only_call_existing_functions(name):
    for mod, attr in _calls(_notebook_code(REPO / name)):
        m = importlib.import_module(f"launchpad.{mod}")
        assert hasattr(m, attr), f"{name} calls launchpad.{mod}.{attr} which doesn't exist"


def test_every_mission_has_a_checkpoint():
    from launchpad import verify

    missions = set(re.findall(r"\b(M\d{1,2})\b", (REPO / "docs/MISSIONS.md").read_text()))
    missing = sorted(m for m in missions if m != "M17" and m not in verify.REGISTRY)
    assert not missing, f"missions without checks: {missing}"


def test_skills_have_valid_frontmatter_and_unique_names():
    names = []
    for skill_md in sorted((REPO / ".agents/skills").glob("*/SKILL.md")):
        text = skill_md.read_text()
        assert text.startswith("---\n"), skill_md
        front = yaml.safe_load(text.split("---\n")[1])
        assert front["name"] == skill_md.parent.name, skill_md
        assert front["name"].startswith("launchpad-")
        assert 40 <= len(front["description"]) <= 1024, skill_md
        names.append(front["name"])
    assert len(names) == len(set(names)) and len(names) >= 10


def test_every_skill_loads_the_deployment_first():
    """Skills load from the Git folder before anything is deployed, so none has rendered placeholders: each starts
    with Step 0 (launchpad.context) and only reads keys the context provides."""
    from launchpad import context, skills

    files = sorted((REPO / ".agents/skills").glob("launchpad-*/SKILL.md"))
    assert files
    for f in files:
        text = f.read_text()
        assert "{{LP_" not in text, f"{f}: rendered placeholders are gone; use <catalog>, <schema>, ctx[...]"
        assert skills.STEP0_HEADING in text, f"{f}: missing {skills.STEP0_HEADING!r}"
        assert skills.STEP0_IMPORT in text, f"{f}: Step 0 must run {skills.STEP0_IMPORT!r}"
        body = text.split("---\n", 2)[2]
        first_h2 = next(line for line in body.splitlines() if line.startswith("## "))
        assert first_h2 == skills.STEP0_HEADING, f"{f}: Step 0 must be the first section"
        unknown = skills.ctx_keys_used(text) - set(context.KEYS)
        assert not unknown, f"{f}: ctx keys the context doesn't provide: {sorted(unknown)}"


def test_skill_render_fills_the_context_values():
    from launchpad import skills

    text = 'SELECT * FROM <catalog>.<schema>.t WHERE b > {ctx["budget_usd"]} -- ctx["pipeline_id"] stays'
    out = skills.render(text, {"catalog": "c", "schema": "s", "budget_usd": "1000"})
    assert out == 'SELECT * FROM c.s.t WHERE b > 1000 -- ctx["pipeline_id"] stays'


def test_prompts_reference_existing_skills():
    skills_present = {p.parent.name for p in (REPO / ".agents/skills").glob("*/SKILL.md")}
    for ref in re.findall(r"@(launchpad-[a-z-]+)", (REPO / "prompts/missions.md").read_text()):
        assert ref in skills_present, f"prompts/missions.md references missing skill {ref}"


def test_docs_reference_existing_mission_notebooks():
    present = {p.stem for p in (REPO / "missions").glob("*.py")}
    docs = [p for p in REPO.rglob("*.md") if "node_modules" not in p.parts and ".venv" not in p.parts]
    refs = {(d.relative_to(REPO), ref) for d in docs for ref in re.findall(r"\b(M\d{1,2}[a-z]_[a-z_]+)", d.read_text())}
    assert refs, "expected the docs to name the mission notebooks"
    missing = sorted(f"{d}: {ref}" for d, ref in refs if ref not in present)
    assert not missing, f"docs name mission notebooks that don't exist in missions/: {missing}"


def test_bundle_resource_keys_are_globally_unique():
    keys = {}
    for f in (REPO / "resources").glob("*.yml"):
        doc = yaml.safe_load(f.read_text()) or {}
        for rtype, items in (doc.get("resources") or {}).items():
            for key in items or {}:
                assert key not in keys, f"bundle key {key!r} defined in {keys.get(key)} and {f.name}"
                keys[key] = f.name


def test_job_notebook_paths_exist():
    for f in (REPO / "resources").glob("*.yml"):
        doc = yaml.safe_load(f.read_text()) or {}
        for job in ((doc.get("resources") or {}).get("jobs") or {}).values():
            for t in job.get("tasks", []):
                nb = (t.get("notebook_task") or {}).get("notebook_path")
                if nb and not nb.startswith("$"):
                    assert (f.parent / nb).resolve().exists(), f"{f.name}: {nb} not found"


def test_deploy_turns_remote_dashboard_edits_into_a_clear_error(monkeypatch):
    import pytest
    from launchpad import deployer

    out = ('Error: dashboard "executive_dashboard" has been modified remotely\n  at resources.dashboards.executive_dashboard\n'
           "To overwrite the remote changes with your local version, use --force.")
    calls = []

    def fake_run(exe, args, cwd, env, stream=True, timeout=3600):
        calls.append(args)
        if "--force" not in args:
            raise deployer.DeployError(f"`databricks bundle deploy` failed (exit 1):\n{out}")
        return ""

    monkeypatch.setattr(deployer, "ensure_cli", lambda *a, **k: "databricks")
    monkeypatch.setattr(deployer, "stage_repo", lambda src: src)
    monkeypatch.setattr(deployer, "auth_env", lambda w: {})
    monkeypatch.setattr(deployer, "run_cli", fake_run)
    monkeypatch.setattr(deployer, "summary", lambda *a, **k: {"resources": {}})
    with pytest.raises(deployer.DashboardEditsError) as exc:
        deployer.deploy(None, "/repo", {"catalog": "c"})
    assert exc.value.keys == ["executive_dashboard"] and "generate dashboard --resource executive_dashboard" in str(exc.value)
    # only an explicit choice to discard the edits adds --force
    assert deployer.deploy(None, "/repo", {"catalog": "c"}, force=True) == {"resources": {}}
    assert "--force" not in calls[0] and "--force" in calls[1]


def test_genie_example_sql_only_uses_tables_in_the_space():
    """Genie can only query the space's tables, so a trusted example over any other table is unusable (seen live:
    Genie fell back to an estimate). Benchmarks are ground truth and may use any table."""
    import json
    import re
    from pathlib import Path

    d = json.loads((Path(__file__).resolve().parents[2] / "src" / "genie" / "lakeshore_analyst.json").read_text())
    space = {t["identifier"].split(".")[-1] for t in d["tables"]}
    for e in d["example_sqls"]:
        used = set(re.findall(r"\{catalog\}\.\{schema\}\.(\w+)", e["sql"]))
        assert used <= space, (e["question"], used - space)
