"""Find this workspace's Launchpad deployment from anywhere: a Genie Code chat, a notebook, a job or a laptop.

Every Genie Code skill starts with (Step 0, docs/CONTRACTS.md §11):

    import sys; sys.path.insert(0, "<quickstart>/src")
    from launchpad import context; ctx = context.show()

Skills used to have their values rendered in when the launch installed them; now Genie Code loads them straight from
the Git folder, before anything is deployed, so they look the values up here instead.

How it finds the deployment: the launch job `[e2e_quickstart] launchpad-01-launch` exists once the bundle is
deployed; its parameters hold the catalog, schema, warehouses, pipeline, app and Lakebase project, and its bootstrap
task's parameters hold the other job ids, the dashboards and the Genie Agent. The state file adds progress (chapters,
missions) once the launch has started.

Only the standard library and a databricks-sdk old enough to be preinstalled on serverless compute: REST calls go
through `api_client.do`, so newer SDK fields aren't needed. No Spark.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import naming

KEYS = (
    "catalog", "schema", "demo_id", "state_path", "files_root", "quickstart_root", "workspace_host", "user",
    "sql_warehouse_id", "rt_warehouse_id", "pipeline_id", "setup_job_id", "launch_job_id", "daily_job_id",
    "fit_job_id", "pulse_job_id", "app_name", "app_url", "lakebase_project", "genie_space_id", "budget_usd",
    "chat_model", "fast_model", "pace", "deployed", "launch_complete", "chapters", "missions",
)

# The e2e_quickstart folder this module was imported from (a Git folder, or the bundle's deployed files).
QUICKSTART_ROOT = str(Path(__file__).resolve().parents[2])

LAST_WARNING = ""  # set by find() when the state file couldn't be read

NOT_DEPLOYED = ("The quickstart isn't deployed in this workspace yet. Start with the launchpad-start skill "
                "(`@launchpad-start Get me started`, see prompts/start.md).")


def _client(w=None):
    if w is not None:
        return w
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient()


def _do(w, method: str, path: str, query: dict | None = None):
    return w.api_client.do(method, path, query=query)


def _not_found(exc: Exception) -> bool:
    msg = str(exc).lower()
    code = str(getattr(exc, "error_code", "") or "")
    return ("not found" in msg or "does not exist" in msg or "404" in msg[:60]
            or code in ("NOT_FOUND", "RESOURCE_DOES_NOT_EXIST"))


def find_launch_job(w) -> dict | None:
    """The deployed launch job with its tasks, or None if the bundle isn't deployed in this workspace."""
    resp = _do(w, "GET", "/api/2.2/jobs/list",
               query={"name": naming.JOB_LAUNCH, "expand_tasks": "true", "limit": 25}) or {}
    jobs = [j for j in resp.get("jobs") or [] if (j.get("settings") or {}).get("name") == naming.JOB_LAUNCH]
    if not jobs:
        return None
    # one copy per workspace; if there are several (an aborted deploy), the newest wins
    job = max(jobs, key=lambda j: j.get("created_time") or 0)
    settings = job.get("settings") or {}
    if not settings.get("parameters") or not settings.get("tasks"):  # older list responses omit them
        job = _do(w, "GET", "/api/2.2/jobs/get", query={"job_id": job.get("job_id")}) or job
    return job


def job_values(job: dict) -> dict:
    """Values from the launch job: its parameter defaults plus the bootstrap task's base parameters."""
    settings = job.get("settings") or {}
    out = {p.get("name"): p.get("default") for p in settings.get("parameters") or [] if p.get("name")}
    for t in settings.get("tasks") or []:
        params = ((t.get("notebook_task") or {}).get("base_parameters")) or {}
        if t.get("task_key") == "bootstrap" or "genie_space_id" in params:
            for k, v in params.items():
                if v and "{{" not in str(v):
                    out.setdefault(k, v)
    out["launch_job_id"] = str(job.get("job_id") or "")
    return out


def read_state(w, state_path: str) -> dict | None:
    """The state file as a dict, or None if it doesn't exist yet (deployed, launch not started)."""
    try:
        raw = w.files.download(state_path).contents.read()
    except Exception as exc:
        if _not_found(exc):
            return None
        raise
    return json.loads(raw.decode("utf-8")) if raw else None


def _launch_complete(s: dict) -> bool:
    if s.get("launch_complete_at"):
        return True
    return ((s.get("missions") or {}).get("M0") or {}).get("status") == "done"


def _app_url(w, app_name: str, s: dict) -> str:
    url = (((s.get("resources") or {}).get("app") or {}).get("url")) or ""
    if url or not app_name:
        return url
    try:
        return (_do(w, "GET", f"/api/2.0/apps/{app_name}") or {}).get("url") or ""
    except Exception:
        return ""


def empty(w=None) -> dict:
    ctx = {k: None for k in KEYS}
    ctx.update(quickstart_root=QUICKSTART_ROOT, deployed=False, launch_complete=False, chapters={}, missions={})
    if w is not None:
        ctx["workspace_host"] = (getattr(w.config, "host", "") or "").rstrip("/")
    return ctx


def find(w=None) -> dict:
    """Every value a skill needs (KEYS). Read-only: lists jobs, reads the state file and the app."""
    w = _client(w)
    ctx = empty(w)
    try:
        ctx["user"] = w.current_user.me().user_name
    except Exception:
        pass
    job = find_launch_job(w)
    if not job:
        return ctx
    v = job_values(job)
    catalog, schema = v.get("catalog"), v.get("schema") or naming.DEFAULT_SCHEMA
    ctx.update(
        deployed=True, catalog=catalog, schema=schema, demo_id=v.get("demo_id") or naming.DEFAULT_DEMO_ID,
        state_path=f"/Volumes/{catalog}/{schema}/{naming.VOLUME_STATE}/launchpad_state.json",
        files_root=v.get("files_root"), sql_warehouse_id=v.get("sql_warehouse_id"),
        rt_warehouse_id=v.get("rt_warehouse_id"), pipeline_id=v.get("pipeline_id"),
        setup_job_id=v.get("setup_job_id"), launch_job_id=v.get("launch_job_id"), daily_job_id=v.get("daily_job_id"),
        fit_job_id=v.get("warehouse_fit_job_id"), pulse_job_id=v.get("pulse_job_id"),
        app_name=v.get("app_name") or naming.DEFAULT_APP_NAME,
        lakebase_project=v.get("lakebase_project") or naming.DEFAULT_LAKEBASE_PROJECT,
        genie_space_id=v.get("genie_space_id"), budget_usd=v.get("budget_usd"),
        chat_model=v.get("chat_model"), fast_model=v.get("fast_model"),
    )
    global LAST_WARNING
    LAST_WARNING = ""
    try:
        s = read_state(w, ctx["state_path"]) or {}
    except Exception as exc:  # e.g. no READ VOLUME on the state volume: show what the job knows
        LAST_WARNING = f"state file not readable ({str(exc)[:160]}); progress unknown"
        s = {}
    res = s.get("resources") or {}
    jobs = res.get("jobs") or {}
    # the state file wins where it has a value (provision records the ids it found)
    for key, val in (("sql_warehouse_id", res.get("sql_warehouse_id")), ("rt_warehouse_id", res.get("rt_warehouse_id")),
                     ("pipeline_id", res.get("pipeline_id")), ("genie_space_id", res.get("genie_space_id")),
                     ("setup_job_id", jobs.get("setup")), ("daily_job_id", jobs.get("daily")),
                     ("fit_job_id", jobs.get("warehouse_fit")), ("pulse_job_id", jobs.get("pulse")),
                     ("budget_usd", (s.get("config") or {}).get("budget_usd"))):
        if val not in (None, ""):
            ctx[key] = str(val)
    ctx["app_url"] = _app_url(w, ctx["app_name"], s)
    ctx["chapters"] = {str(k): (r or {}).get("status") for k, r in sorted((s.get("chapters") or {}).items())}
    ctx["missions"] = {k: (r or {}).get("status") for k, r in sorted((s.get("missions") or {}).items())}
    ctx["launch_complete"] = _launch_complete(s)
    ctx["pace"] = ((s.get("pace") or {}).get("mode")) or "lean"
    return ctx


def next_step(ctx: dict) -> str:
    if not ctx.get("deployed"):
        return NOT_DEPLOYED
    if not ctx.get("launch_complete"):
        done = sorted(int(k) for k, v in (ctx.get("chapters") or {}).items() if v == "done" and str(k).isdigit())
        nxt = next((n for n in range(1, 6) if n not in done), 5)
        return (f"Deployed; guided build: chapter {nxt} of 5 is next (`@launchpad-start continue`, or run that "
                "chapter's cell in START_HERE).")
    done = sum(1 for k, v in (ctx.get("missions") or {}).items() if k != "M0" and v == "done")
    return (f"Launch complete; {done} of 16 missions done. Next: docs/MISSIONS.md, or `@launchpad-explore` for "
            "further-exploration prompts.")


def format_table(ctx: dict) -> str:
    rows = []
    for k in KEYS:
        v = ctx.get(k)
        if isinstance(v, dict):
            v = ", ".join(f"{a}={b}" for a, b in v.items()) or "-"
        rows.append(f"{k:<17} {v if v not in (None, '') else '-'}")
    return "\n".join(rows)


def show(w=None) -> dict:
    """find(), printed as a compact table plus what to do next. Returns the dict (KEYS)."""
    ctx = find(w)
    print(format_table(ctx))
    if LAST_WARNING:
        print(f"\n⚠ {LAST_WARNING}")
    print(f"\n→ {next_step(ctx)}")
    return ctx
