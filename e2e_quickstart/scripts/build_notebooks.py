"""Generate START_HERE.py and TEARDOWN.py, the workshop's two root notebooks (committed).

Run: uv run --no-sync python scripts/build_notebooks.py

They are Databricks notebooks in source format ("# Databricks notebook source", cells separated by
"# COMMAND ----------", markdown and magics as "# MAGIC" lines), which databricks-workshops requires because .ipynb is
JSON and unreadable in reviews and diffs. Edit the cells here, then regenerate.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # the chapter cells come from launchpad.chapters (one source of truth)

HEADER = "# Databricks notebook source"
SEPARATOR = "\n\n# COMMAND ----------\n\n"

SETUP = '''import os, sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
REPO = os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb)
sys.path.insert(0, f"{REPO}/src")
from launchpad import api, deployer, launcher, log, naming, state
from launchpad.config import LaunchpadConfig
w = api.client()
me = api.current_user(w)
# The bundle target for this workspace: the one whose workspace.host matches, otherwise the default `dev`.
targets = deployer.bundle_targets(REPO)
TARGET = deployer.target_for_host(targets, w.config.host)
TARGET_VARIABLES = deployer.target_variables(targets, TARGET)
print(f"Repo: {REPO}\\nUser: {me}\\nWorkspace: {w.config.host}\\nBundle target: {TARGET}")'''

PIP = '%pip install -q "databricks-sdk==0.174.0" "psycopg[binary]>=3.2,<3.3" "pyyaml>=6,<7"'
RESTART = "dbutils.library.restartPython()"


def md(text: str) -> tuple[str, str]:
    return ("md", text)


def code(text: str) -> tuple[str, str]:
    return ("code", text)


def magic(text: str) -> tuple[str, str]:
    return ("magic", text)


def _magic_lines(lines: list[str]) -> str:
    return "\n".join(f"# MAGIC {line}".rstrip() for line in lines)


def render(cells: list[tuple[str, str]]) -> str:
    """Databricks source format: markdown and magic cells become `# MAGIC` lines, code cells stay as they are."""
    out = []
    for kind, text in cells:
        body = text.strip("\n")
        if kind == "md":
            out.append(_magic_lines(["%md", *body.split("\n")]))
        elif kind == "magic":
            out.append(_magic_lines(body.split("\n")))
        else:
            out.append(body)
    return HEADER + "\n" + SEPARATOR.join(out) + "\n"


def _chapter_md(n: int) -> str:
    from launchpad import chapters
    return chapters.intro_markdown(n)


def _chapter_code(n: int) -> str:
    from launchpad import chapters
    ch = chapters.get(n)
    progress = f', on_update=_progress("Chapter {n} · {ch.title}")' if ch.tasks else ""
    return (f"ch = chapters.run(w, {n}, rerun=RERUN{progress})\n"
            "displayHTML(chapters.summary_html(ch))")


START_HERE = [
    md("""
# 🚀 Databricks End-to-End Quickstart — START HERE

**A 30-day guided tour of the Databricks Data Intelligence Platform**, built on a fictional omni-channel
retailer, *Lakeshore Outfitters*. This notebook deploys the workshop (or confirms the deployment if you used
**Open in Databricks**), then builds the platform in **five chapters** — data, pipeline, Lakebase and the app,
BI and Genie, cost and benchmarks — and hands you a **Launch card** with links to every asset.

| You get | Built with |
|---|---|
| Ingestion of orders, clickstream, support tickets & app events | Auto Loader · Zerobus Ingest · Lakebase |
| A governed medallion pipeline with data-quality rules and AI enrichment | Lakeflow Spark Declarative Pipelines · AI Functions |
| Orchestration, alerts and a daily heartbeat | Lakeflow Jobs · SQL alerts (+ Genie Code analysis) |
| BI and a semantic layer | Serverless SQL · Metric views · AI/BI dashboards · Genie Agents |
| Low-latency serving + an RT vs Serverless SQL report | Lakehouse Real-Time (Lakehouse//RT) · Warehouse Fit report |
| An operational app with an embedded dashboard and an AI assistant | Databricks Apps · Lakebase · Foundation Model APIs |
| Cost guardrails for the whole month | System tables · FinOps dashboard · cost guard |
| Guided missions and further-exploration prompts | Genie Code skills + prompts |

## Two ways to run it

**A · Guided with Genie Code (recommended).** Genie Code runs these cells one at a time and explains each layer as it
appears.
1. Once: Genie Code → **Customizations** → **Skills** → **New** → **Add from workspace folder** → pick this Git
   folder's `e2e_quickstart/.agents/skills`. The skills load straight from the folder; nothing is installed.
2. Open Genie Code in this notebook (Agent mode) and paste the start prompt from `prompts/start.md`:
   `@launchpad-start Get me started with the Databricks End-to-End Quickstart in this workspace.`
3. Come back any time with `@launchpad-start continue`.

**B · Run all.** Check the widgets at the top (the defaults usually work), then **Run all**: about **50 minutes**,
most of it the first pipeline run and a baseline benchmark.

Every bundle resource is named `[e2e_quickstart] …`, the schema is `e2e_quickstart_launchpad`, and the **TEARDOWN**
notebook removes everything.

> **Heads-up on cost:** this is a real platform running in your own workspace, so it uses real Databricks usage. The
> full 30-day experience (the setup, a month of daily data, the app, and the missions and explorations you choose)
> typically comes to **around $1,000 at list price**. You decide how much you explore; the spend alerts and the cost
> guard help you stay under the limit you set (`budget_usd`, default $1,000), and TEARDOWN removes everything when
> you're done.

> **Requirements** (details in README.md): a trial or company workspace (not Free Edition), serverless compute,
> workspace admin (recommended), **Lakehouse//RT** (an admin turns it on under **Previews**), a
> catalog on your own cloud storage (Lakehouse//RT can't read Default Storage), and
> **all 12 previews** in README.md's "Previews to turn on" list, turned on before you start (preflight checks them).

> **Existing workspace?** Open in Databricks deploys right away with the settings in `databricks.yml`. Set your
> catalog (and anything else you change) on its `dev` target, then deploy again from the **Deployments** panel or
> here. The widgets below start from those values. See "Deploy in an existing workspace" in README.md.
"""),
    md("### 1 · Install the Quickstart library"),
    magic(PIP),
    code(RESTART),
    md("### 2 · Settings  *(change the widgets at the top, then re-run from here)*"),
    code(SETUP + '''

def _from_target(name, fallback):
    """The value the bundle target sets for this variable (README.md, "Deploy in an existing workspace")."""
    v = TARGET_VARIABLES.get(name)
    return str(v) if v not in (None, "") and "${" not in str(v) else fallback

dbutils.widgets.text("catalog", _from_target("catalog", "workspace"), "1 · Catalog")
dbutils.widgets.text("notification_email", _from_target("notification_email", me), "2 · Email for alerts")
dbutils.widgets.text("budget_usd", _from_target("budget_usd", "1000"), "3 · Spend limit (USD)")
TIMEZONES = ["UTC", "America/Los_Angeles", "America/Denver", "America/Chicago", "America/New_York",
             "America/Sao_Paulo", "Europe/London", "Europe/Berlin", "Asia/Kolkata", "Asia/Singapore", "Asia/Tokyo",
             "Australia/Sydney"]
_tz = _from_target("timezone", "UTC")
dbutils.widgets.dropdown("timezone", _tz, TIMEZONES + ([_tz] if _tz not in TIMEZONES else []), "4 · Time zone")
dbutils.widgets.dropdown("data_mode", "synthetic", ["synthetic", "byod"], "5 · Data (advanced)")
dbutils.widgets.dropdown("relaunch", "no", ["no", "yes"], "6 · Re-run chapters already done")
dbutils.widgets.dropdown("overwrite_dashboards", "no", ["no", "yes"], "7 · Overwrite my dashboard edits")
dbutils.widgets.dropdown("redeploy", "no", ["no", "yes"], "8 · Deploy again if already deployed")
dbutils.widgets.dropdown("pace", "keep", ["keep", "lean", "steady"], "9 · Pace (after the launch)")

cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), budget_usd=dbutils.widgets.get("budget_usd"),
                      data_mode=dbutils.widgets.get("data_mode"),
                      notification_email=dbutils.widgets.get("notification_email"))
variables = {
    "catalog": cfg.catalog, "notification_email": cfg.notification_email, "budget_usd": int(cfg.budget_usd),
    "timezone": dbutils.widgets.get("timezone"), "data_mode": cfg.data_mode,
}
RERUN = dbutils.widgets.get("relaunch") == "yes"

from IPython.display import HTML, clear_output, display
from launchpad import chapters, context


def _progress(title):
    """Live task progress of a chapter's job run (chapters.run calls it every 15 s)."""
    def show(run):
        clear_output(wait=True)
        display(HTML(launcher.render_html(run, title)))
    return show


import json
print(f"Schema: {cfg.catalog}.{cfg.schema}")
print(json.dumps(variables, indent=2))'''),
    md("### 3 · Preflight checks\nVerifies permissions, previews, storage, models and system tables (read-only). The deploy (its setup job) and chapter 1 re-run it and fix the safe items for you (e.g. enabling Genie Code analysis on alerts), recording each change so TEARDOWN can restore it."),
    code('''from launchpad import preflight
report = preflight.run_preflight(w, cfg, fix=False, record=False, raise_on_fail=False, display_html=displayHTML)
if not report["ok"]:
    raise RuntimeError("Preflight found blocking issues — fix the FAIL items above and re-run this cell.")'''),
    md("### 4 · Deploy the bundle\nCreates the schema, warehouses, pipeline, jobs, Lakebase project, dashboards, alerts, the Genie Agent and the app. Before the Genie Agent, the deploy runs a short setup job (today's data and one pipeline run, about 10 minutes), because Genie needs its tables to exist. If the quickstart is already deployed in this catalog (by **Open in Databricks**, the bundle editor's **Deploy** or an earlier run), this step is skipped: set widget **8** to `yes` to deploy again, for example after pulling changes into the Git folder."),
    code('''ctx = context.find(w)
if ctx["deployed"] and ctx["catalog"] == cfg.catalog and dbutils.widgets.get("redeploy") == "no":
    log.ok(f"Already deployed in {ctx['catalog']}.{ctx['schema']}: skipping the deploy (widget 8 deploys again).")
else:
    if ctx["deployed"] and ctx["catalog"] != cfg.catalog:
        log.warn(f"The quickstart is deployed in catalog {ctx['catalog']}; this deploy moves it to {cfg.catalog}.")
    try:
        deployer.deploy(w, REPO, variables, target=TARGET, force=dbutils.widgets.get("overwrite_dashboards") == "yes")
    except deployer.DashboardEditsError as e:
        log.warn(deployer.dashboard_edits_message(e.keys))   # the deployment from before is intact; keep going
    ctx = context.find(w)
if not ctx["deployed"]:
    raise RuntimeError("The deploy finished but the launch job wasn't found — see the output above.")
cfg = chapters.config_from_job(context.find_launch_job(w))   # the deployed settings, for the cells below
log.ok(f"deployed · launch job {ctx['launch_job_id']} · schema {ctx['catalog']}.{ctx['schema']}")'''),
    md(_chapter_md(1)),
    code(_chapter_code(1)),
    md(_chapter_md(2)),
    code(_chapter_code(2)),
    md(_chapter_md(3)),
    code(_chapter_code(3)),
    md(_chapter_md(4)),
    code(_chapter_code(4)),
    md(_chapter_md(5)),
    code(_chapter_code(5)),
    md("### Your Launch card"),
    code('''import time
from launchpad import verify
# The app sleeps after 30 idle minutes; wake it now so it's ready to use.
_app = state.load(w, cfg.catalog, cfg.schema).get("resources", {}).get("app", {}).get("name") or cfg.app_name
try:
    if (w.apps.get(_app).compute_status.state.value or "") != "ACTIVE":
        log.step(f"Waking the app {_app} (about 1–2 minutes)…")
        w.apps.start(_app).result()
    for _ in range(12):   # compute is up; the app process takes another ~30 s to serve requests
        _st = w.apps.get(_app).app_status
        if _st and _st.state and _st.state.value == "RUNNING":
            break
        time.sleep(10)
except Exception as e:
    log.warn(f"Couldn't start the app automatically ({e}); start it from Compute → Apps.")
card = verify.run_mission(w, cfg, "M0", save=False)
displayHTML(card["card_html"])
log.ok(f"Mission M0: {card['status']} — {card['detail']}")'''),
    md("""### Pace: lean or steady  *(optional; widget 9)*
How the platform runs between your sessions. **lean** (the default): the app sleeps when idle and the platform runs once
a day. **steady** keeps the platform running like production between your sessions: the app stays on, an hourly pulse
job takes a trickle of store orders during store hours (08:00–18:59 in widget 4's time zone), moves them through the
pipeline and checks a live-orders alert, and the Genie Agent emails you a morning briefing. Steady pace uses about $25 a
day at list price. Estimates at list price; your prices may differ. Switch back any time (here, `@launchpad-finops`,
or `launchpad pace lean`); at 90% of your spend limit the cost guard switches back to lean for you. Details:
docs/BUDGET.md, "Pace"."""),
    code('''from launchpad import pace
_want = dbutils.widgets.get("pace")
if _want == "keep":
    _r = pace.status(w)
    log.info(f"pace {_r['summary']}  (set widget 9 to change it)")
else:
    _r = pace.set_pace(w, _want, timezone=dbutils.widgets.get("timezone"))
    log.ok(f"pace {_r['summary']}")'''),
    md("""
### ✅ What next?
1. Open **Mission Control** (the app link above) — it tracks your missions and spend against your limit.
2. Start **Week 1** in `docs/MISSIONS.md`; the Genie Code prompts for each mission are in `prompts/missions.md`.
3. Go deeper in any area with the further-exploration prompts in `prompts/README.md`, or ask Genie Code
   `@launchpad-explore`.
4. Watch spend on the **Quickstart · FinOps & Spend** dashboard. The cost guard emails you at 50%, 80% and 100% of
   your spend limit. To keep the platform running between sessions, see Pace above.
5. Done? Run **TEARDOWN** to delete everything.
"""),
]

TEARDOWN = [
    md("""
# 🧹 Databricks End-to-End Quickstart — TEARDOWN

Deletes **everything** the Quickstart created: the app, jobs, pipeline, warehouses, dashboards, alerts, Genie Agent,
Lakebase project (permanently), synced tables, optional endpoints, the schema `e2e_quickstart_launchpad` (all tables
and volumes), Genie Code skills from earlier releases, and its bundle files. It then restores any workspace
settings it changed and **verifies that nothing is left**.

Use this notebook rather than the bundle's **Destroy** button: Destroy removes only the bundle's resources, while
TEARDOWN also removes what the launch created through the API, and then runs Destroy itself.

It does **not** delete this Git folder, other workspace content, or historical records such as query history
and billing usage (those are system tables).

1. Run all — the first pass is a **dry run** that lists what will be deleted.
2. Type `DELETE QUICKSTART` in the **confirm** widget and re-run the last cells.
3. In Genie Code, remove the skills folder you added: **Customizations** → **Skills** → **Folders** → remove
   `…/e2e_quickstart/.agents/skills` (this deletes no files; it's a setting of yours, which TEARDOWN can't change).
"""),
    magic(PIP),
    code(RESTART),
    code(SETUP + '''

dbutils.widgets.text("catalog", str(TARGET_VARIABLES.get("catalog") or "workspace"), "1 · Catalog")
dbutils.widgets.text("demo_id", naming.DEFAULT_DEMO_ID, "2 · Demo id (advanced)")
dbutils.widgets.text("confirm", "", "3 · Type DELETE QUICKSTART to confirm")
from launchpad import teardown
cfg = LaunchpadConfig(catalog=dbutils.widgets.get("catalog"), demo_id=dbutils.widgets.get("demo_id"))
saved_state = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)   # keep a copy: the schema (and state file) will be dropped'''),
    md("### Plan (dry run)"),
    code('''plan = teardown.run(w, cfg, dry_run=True, state=saved_state)
print(f"{len(plan['planned'])} resources will be deleted:\\n")
print(teardown.format_table(plan["planned"]))
if plan["errors"]:
    log.warn(f"discovery warnings: {plan['errors']}")'''),
    md("### Delete"),
    code('''if dbutils.widgets.get("confirm").strip() != "DELETE QUICKSTART":
    dbutils.notebook.exit("Not confirmed — type DELETE QUICKSTART in widget 3 and re-run this cell.")

result = teardown.run(w, cfg, confirm="DELETE QUICKSTART", dry_run=False, state=saved_state, include_bundle_root=False)
print(teardown.format_table(result["results"]))
try:  # clean up the bundle's own deployment state (resources are already gone)
    deployer.destroy(w, REPO, {"catalog": cfg.catalog, "demo_id": cfg.demo_id, "notification_email": me},
                     target=TARGET)
except Exception as e:
    log.warn(f"bundle destroy (best-effort cleanup of bundle state): {str(e)[:300]}")
final = teardown.run(w, cfg, confirm="DELETE QUICKSTART", dry_run=False, state=saved_state, include_bundle_root=True,
                     wait_s=20)'''),
    md("### Verify"),
    code('''check = teardown.run(w, cfg, dry_run=True, state=saved_state)
if final.get("clean") and not check["planned"]:
    log.ok("Teardown complete — 0 Quickstart resources remaining.")
else:
    print(teardown.format_table(check["planned"] or final.get("failed", [])))
    raise RuntimeError("Some resources could not be deleted — see the table above, fix and re-run the Delete cell.")'''),
]


def main() -> None:
    for name, cells in (("START_HERE", START_HERE), ("TEARDOWN", TEARDOWN)):
        path = ROOT / f"{name}.py"
        path.write_text(render(cells))
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
