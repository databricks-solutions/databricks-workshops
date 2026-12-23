"""The Genie Code prompt library (prompts/) and the skills it relies on: format, references and safety (no workspace)."""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
PROMPTS = REPO / "prompts"
EXPLORE = PROMPTS / "explore"
SKILLS = REPO / ".agents" / "skills"

AREAS = {
    "01_ingestion": "ING", "02_pipelines": "PIPE", "03_jobs": "JOBS", "04_sql_warehousing": "SQL",
    "05_lakehouse_rt": "RT", "06_dashboards": "DASH", "07_genie_agent": "GENIE", "08_alerts": "ALERT",
    "09_lakebase": "LB", "10_apps": "APP", "11_ai": "AI", "12_governance": "GOV", "13_finops": "FIN",
    "14_your_own_data": "BYOD",
}
LEVELS = {"Explore", "Build", "Stretch"}
FIELDS = ("Level", "Time", "Cost", "Skills", "Creates", "Undo")
# Skills added with the prompt library (the other launchpad-* skills are covered by test_repo_consistency).
LIBRARY_SKILLS = ("launchpad-ingestion", "launchpad-jobs", "launchpad-alerts", "launchpad-app", "launchpad-ai",
                  "launchpad-governance", "launchpad-sql", "launchpad-explore")
STEP0_HEADING = "## Step 0 · Load this deployment"
STEP0_IMPORT = "from launchpad import context; ctx = context.show()"
# The repo is public: no personal, internal or test-workspace identifiers in what customers read. Generic patterns
# only, so this list doesn't itself name anything: real email addresses, workspace hosts and 15-16 digit workspace ids,
# internal go/ links and tool names, and leftovers from earlier versions.
FORBIDDEN = [r"[A-Za-z0-9._%+-]+@(?!example\.com)[A-Za-z0-9-]+\.[A-Za-z.]{2,}", r"[a-z0-9-]+\.cloud\.databricks\.com",
             r"\b\d{15,16}\b", r"\bgo/[a-z]", r"fevm", r"Knowledge Assistant", r"\{\{LP_"]

# Test-run narration and dated provenance (customer-facing text), and spend pacing or always-on upsell wording.
NARRATION = [r"test workspace", r"measured (in|over|on)", r"\bnot yet run\b", r"\bvalidation:", r"validate_skills",
             r"\bpassed\b", r"\bDec 2026\b", r"not a target", r"runs by itself", r"\bburn\b", r"fin_budget_plan",
             r"typical curve", r"\bsteady\b.{0,40}\bkeep it running\b", r"\bsub-second\b", r"\bmilliseconds?\b"]

BLOCK = re.compile(r"^### (X-([A-Z]+)-(\d+)) · (.+?)\n(.*?)(?=^### |\Z)", re.M | re.S)


def _skills_present() -> set[str]:
    return {p.parent.name for p in SKILLS.glob("*/SKILL.md")}


def _prompts(path: Path) -> list[dict]:
    out = []
    for m in BLOCK.finditer(path.read_text()):
        body = m.group(5)
        fields = {k: (re.search(rf"^- \*\*{k}:\*\* (.+)$", body, re.M) or [None, None])[1] for k in FIELDS}
        fence = re.search(r"```text\n(.*?)```", body, re.S)
        out.append({"id": m.group(1), "code": m.group(2), "title": m.group(4), **fields,
                    "prompt": fence.group(1).strip() if fence else ""})
    return out


def _all_prompts() -> list[dict]:
    return [p for f in sorted(EXPLORE.glob("*.md")) for p in _prompts(f)]


def test_every_area_file_exists_and_nothing_else():
    assert sorted(p.stem for p in EXPLORE.glob("*.md")) == sorted(AREAS)


@pytest.mark.parametrize("area", sorted(AREAS))
def test_area_file_format(area):
    path = EXPLORE / f"{area}.md"
    prompts = _prompts(path)
    assert len(prompts) >= 5, f"{area}: at least 5 prompts"
    assert {p["Level"] for p in prompts} == LEVELS, f"{area}: needs Explore, Build and Stretch prompts"
    # every '### ' heading is a prompt in the parseable format
    headings = re.findall(r"^### .*$", path.read_text(), re.M)
    assert len(headings) == len(prompts), f"{area}: a '### ' heading doesn't match 'X-<AREA>-<n> · <title>'"
    present = _skills_present()
    for p in prompts:
        assert p["code"] == AREAS[area], f"{p['id']}: wrong area code for {area}"
        for k in FIELDS:
            assert p[k], f"{p['id']}: missing **{k}:**"
        assert p["Level"] in LEVELS, f"{p['id']}: level {p['Level']!r}"
        assert "$" in p["Cost"] and "estimate" in p["Cost"], f"{p['id']}: cost must be a $ estimate"
        skills = re.findall(r"`(launchpad-[a-z-]+)`", p["Skills"])
        assert skills, f"{p['id']}: no skills listed"
        for s in skills:
            assert s in present, f"{p['id']}: skill {s} doesn't exist"
        assert p["prompt"].startswith(f"@{skills[0]} "), f"{p['id']}: the prompt must start with @{skills[0]}"


def test_prompt_ids_are_unique_and_numbered():
    ids = [p["id"] for p in _all_prompts()]
    assert len(ids) == len(set(ids)), "duplicate prompt ids"
    for code in AREAS.values():
        nums = sorted(int(p["id"].rsplit("-", 1)[1]) for p in _all_prompts() if p["code"] == code)
        assert nums == list(range(1, len(nums) + 1)), f"X-{code}-n ids must run 1..n"


def test_every_skill_mentioned_in_prompts_exists():
    present = _skills_present()
    for f in sorted(PROMPTS.rglob("*.md")):
        for ref in re.findall(r"@(launchpad-[a-z0-9-]+)", f.read_text()):
            assert ref in present, f"{f.relative_to(REPO)} mentions missing skill @{ref}"


def test_readme_links_every_area_and_counts_match():
    readme = (PROMPTS / "README.md").read_text()
    prompts = _all_prompts()
    for area in AREAS:
        assert f"(explore/{area}.md)" in readme, f"prompts/README.md doesn't link explore/{area}.md"
        row = re.search(rf"^\| \d+ \| \[[^\]]+\]\(explore/{area}\.md\)[^|]*\| (\d+) \|", readme, re.M)
        assert row, f"index row for {area}"
        assert int(row.group(1)) == len(_prompts(EXPLORE / f"{area}.md")), f"index count for {area}"
    stated = re.search(r"(\d+) further-exploration prompts", readme)
    assert stated and int(stated.group(1)) == len(prompts)
    levels = {lv: sum(p["Level"] == lv for p in prompts) for lv in LEVELS}
    assert f"{levels['Explore']} Explore, {levels['Build']} Build, {levels['Stretch']} Stretch" in readme
    for link in ("start.md", "missions.md"):
        assert f"]({link})" in readme


@pytest.mark.parametrize("skill", LIBRARY_SKILLS)
def test_library_skills_load_the_deployment_first(skill):
    path = SKILLS / skill / "SKILL.md"
    text = path.read_text()
    front = yaml.safe_load(text.split("---\n")[1])
    assert front["name"] == skill
    assert 40 <= len(front["description"]) <= 1024
    assert STEP0_HEADING in text and STEP0_IMPORT in text
    assert "{{LP_" not in text
    assert len(text.splitlines()) <= 90, f"{skill}: keep skills short (≤ ~80 lines)"
    assert "Verify" in text, f"{skill}: needs a verify step"


def test_no_forbidden_identifiers():
    files = list(PROMPTS.rglob("*.md")) + [SKILLS / s / "SKILL.md" for s in LIBRARY_SKILLS]
    for f in files:
        text = f.read_text()
        for pat in FORBIDDEN:
            assert not re.search(pat, text, re.I), f"{f.relative_to(REPO)} contains {pat!r}"


def test_no_test_run_narration_or_phase_labels():
    # Customer-facing text names no test runs, dates or internal QA steps, and phase labels appear only in the README.
    files = list(PROMPTS.rglob("*.md")) + [SKILLS / s / "SKILL.md" for s in LIBRARY_SKILLS]
    for f in files:
        text = f.read_text()
        for pat in NARRATION:
            assert not re.search(pat, text, re.I), f"{f.relative_to(REPO)} contains {pat!r}"
        assert not re.search(r"\bLaunchpad\b", text), f"{f.relative_to(REPO)}: say 'Quickstart' in prose"
        assert not re.search(r"\((Beta|Public Preview|GA)\)", text), f"{f.relative_to(REPO)}: phase label outside README"
