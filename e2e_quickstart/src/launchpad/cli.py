"""`launchpad` command-line interface for laptop users (the notebook path needs none of this).

  uv run launchpad deploy  -p <profile> --catalog <catalog> --email <you@company.com>
  uv run launchpad status  -p <profile> --catalog <catalog>
  uv run launchpad context -p <profile>                          (what Genie Code skills see: ids, progress, next step)
  uv run launchpad chapter -p <profile> 2                        (run one chapter of the guided build)
  uv run launchpad pace    -p <profile> steady --timezone America/New_York   (or lean, or status; docs/BUDGET.md)
  uv run launchpad fit     -p <profile> --catalog <catalog> --mode history
  uv run launchpad destroy -p <profile> --catalog <catalog> --yes
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import api, launcher, log, naming
from . import state as st
from .config import LaunchpadConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _target(profile: str) -> str:
    """The bundle target for this profile's workspace, as START_HERE picks it: the target whose workspace.host matches
    (e.g. `fevm` in the workshop team's workspace), otherwise the default target `dev`."""
    from . import deployer

    try:
        host = api.client(profile).config.host
        return deployer.target_for_host(deployer.bundle_targets(str(REPO_ROOT)), host)
    except Exception as exc:  # no PyYAML, unreadable databricks.yml or profile: the default target
        log.warn(f"bundle target not resolved ({str(exc)[:120]}); using dev")
        return "dev"


def _bundle(profile: str, args: list[str], variables: dict, capture: bool = False) -> str:
    # DATABRICKS_CLI points at a specific CLI binary (e.g. a newer one than the one on PATH)
    exe = os.environ.get("DATABRICKS_CLI") or shutil.which("databricks")
    if not exe:
        sys.exit("The Databricks CLI (>= 1.30) is required: https://docs.databricks.com/dev-tools/cli/install")
    cmd = [exe, "bundle", *args, "-t", _target(profile), "-p", profile,
           *[f"--var={k}={v}" for k, v in variables.items() if v not in (None, "")]]
    log.step(" ".join(cmd[:4]) + " …")
    if capture:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(out.stderr or out.stdout)
        return out.stdout
    rc = subprocess.run(cmd, cwd=REPO_ROOT).returncode
    if rc != 0:
        sys.exit(rc)
    return ""


def _variables(a) -> dict:
    v = {"catalog": a.catalog, "notification_email": getattr(a, "email", None),  # the schema name is fixed by the bundle
         "budget_usd": getattr(a, "budget", None), "timezone": getattr(a, "timezone", None),
         "demo_id": a.demo_id}
    if getattr(a, "paused", False):
        v["schedule_pause_status"] = "PAUSED"
    for kv in getattr(a, "var", None) or []:
        k, _, val = kv.partition("=")
        v[k] = val
    return v


def _cfg(a) -> LaunchpadConfig:
    return LaunchpadConfig(catalog=a.catalog, schema=a.schema, demo_id=a.demo_id)


def cmd_deploy(a) -> None:
    w = api.client(a.profile)
    variables = _variables(a)
    if not variables.get("notification_email"):
        variables["notification_email"] = api.current_user(w)
    _bundle(a.profile, ["deploy", "--auto-approve"], variables)
    log.ok("bundle deployed")
    if a.no_launch:
        return
    summary = json.loads(_bundle(a.profile, ["summary", "-o", "json"], variables, capture=True))
    job_id = summary["resources"]["jobs"]["launch"]["id"]
    _run_and_follow(w, int(job_id), "Launch")


def _run_and_follow(w, job_id: int, title: str, params: dict | None = None) -> None:
    run_id = launcher.find_active_run(w, job_id) or launcher.run_job(w, job_id, params)
    log.step(f"{title} run {run_id}: {w.config.host}/jobs/{job_id}/runs/{run_id}")
    last = {"txt": ""}

    def show(run):
        txt = launcher.render_text(run)
        if txt != last["txt"]:
            print("\n" + txt, flush=True)
            last["txt"] = txt

    run = launcher.wait(w, run_id, on_update=show)
    if launcher.succeeded(run):
        log.ok(f"{title} succeeded")
    else:
        sys.exit(f"{title} finished with {run.get('state')}")


def cmd_launch(a) -> None:
    w = api.client(a.profile)
    jobs = {j.settings.name: j.job_id for j in w.jobs.list(name=naming.JOB_LAUNCH)}
    if naming.JOB_LAUNCH not in jobs:
        sys.exit("launch job not found — run `launchpad deploy` first")
    _run_and_follow(w, jobs[naming.JOB_LAUNCH], "Launch")


def cmd_status(a) -> None:
    w = api.client(a.profile)
    s = st.load(w, a.catalog, a.schema)
    r = s.get("resources", {})
    print(json.dumps({"owner": s.get("owner"), "created_at": s.get("created_at"), "resources": r,
                      "missions": s.get("missions"), "registry_count": len(s.get("registry", []))}, indent=2))


def cmd_fit(a) -> None:
    w = api.client(a.profile)
    jobs = {j.settings.name: j.job_id for j in w.jobs.list(name=naming.JOB_WAREHOUSE_FIT)}
    if naming.JOB_WAREHOUSE_FIT not in jobs:
        sys.exit("warehouse fit job not found — run `launchpad deploy` first")
    params = {"mode": a.mode, "lookback_days": a.lookback_days, "max_replay_usd": a.max_replay_usd}
    _run_and_follow(w, jobs[naming.JOB_WAREHOUSE_FIT], "Warehouse Fit", params)


def cmd_context(a) -> None:
    """Print what the Genie Code skills see after Step 0 (`launchpad.context`): the deployment's ids and progress."""
    from . import context

    w = api.client(a.profile)
    if a.json:
        print(json.dumps(context.find(w), indent=2, default=str))
    else:
        context.show(w)


def cmd_chapter(a) -> None:
    """Run one chapter of the guided build (what START_HERE's chapter cells do)."""
    from . import chapters

    w = api.client(a.profile)
    ch = chapters.get(a.n)
    log.step(f"Chapter {ch.n} · {ch.title} — {ch.minutes}, {ch.cost}")
    last = {"txt": ""}

    def show(run):
        txt = launcher.render_text(run)
        if txt != last["txt"]:
            print("\n" + txt, flush=True)
            last["txt"] = txt

    try:
        r = chapters.run(w, a.n, rerun=a.rerun, on_update=show)
    except chapters.ChapterError as e:
        sys.exit(str(e))
    log.ok(f"Chapter {r['chapter']} {r['status']}{(' (' + r['note'] + ')') if r['note'] else ''}")
    for t in r["tour"]:
        print(f"  • {t}")


def cmd_pace(a) -> None:
    """Show or switch the pace (lean | steady): how much of the budget runs on its own."""
    from . import pace

    w = api.client(a.profile)
    try:
        if a.mode == "status":
            r = pace.status(w)
            sync = "in sync" if r["schedule_in_sync"] else "out of sync (the daily job fixes it, or re-run this)"
            log.info(f"pace {r['summary']}")
            log.info(f"pulse job {r['pulse_job_id'] or '-'}: schedule {sync}")
        else:
            r = pace.set_pace(w, a.mode, timezone=a.timezone, start_hour=a.start_hour, end_hour=a.end_hour,
                              briefing_hour=a.briefing_hour)
            log.ok(f"pace {r['summary']}")
            log.info(f"pulse schedule: {r['pulse_schedule']} · app: {r['app']}")
    except pace.PaceError as e:
        sys.exit(str(e))
    for label, usd in r["estimate"]["lines"]:
        print(f"  {label:<55} ${usd:>8,.2f}")
    print(f"  {'Runs by itself over 30 days (estimate)':<55} ${r['estimate']['automated_usd']:>8,.2f}")


def cmd_destroy(a) -> None:
    from . import teardown  # imported lazily: owned by the ops module

    w = api.client(a.profile)
    cfg = _cfg(a)
    saved = st.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    plan = teardown.run(w, cfg, dry_run=True, state=saved)
    print(teardown.format_table(plan["planned"]))
    if not a.yes:
        answer = input("Type DELETE LAUNCHPAD to permanently delete everything listed above: ")
        if answer.strip() != "DELETE LAUNCHPAD":
            sys.exit("aborted")
    result = teardown.run(w, cfg, confirm="DELETE LAUNCHPAD", dry_run=False, state=saved, include_bundle_root=False)
    print(teardown.format_table(result["results"]))
    if not a.keep_bundle:
        try:
            _bundle(a.profile, ["destroy", "--auto-approve"], _variables(a))
        except SystemExit as e:  # resources were already removed by the sweeper; bundle state cleanup is best-effort
            log.warn(f"bundle destroy reported: {e}")
    final = teardown.run(w, cfg, confirm="DELETE LAUNCHPAD", dry_run=False, state=saved, include_bundle_root=True,
                         wait_s=20)
    check = teardown.run(w, cfg, dry_run=True, state=saved)
    if final.get("clean") and not check["planned"]:
        log.ok("teardown complete — 0 Launchpad resources remaining")
    else:
        print(teardown.format_table(check["planned"] or final.get("failed", [])))
        sys.exit("teardown incomplete — re-run `launchpad destroy`")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="launchpad", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-p", "--profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT"))
        sp.add_argument("--catalog", required=True)
        sp.add_argument("--schema", default=naming.DEFAULT_SCHEMA)
        sp.add_argument("--demo-id", dest="demo_id", default=naming.DEFAULT_DEMO_ID)

    d = sub.add_parser("deploy", help="deploy the bundle and run the launch job")
    common(d)
    d.add_argument("--email")
    d.add_argument("--budget", default=None)
    d.add_argument("--timezone", default=None)
    d.add_argument("--var", action="append", help="extra bundle variable k=v (repeatable)")
    d.add_argument("--paused", action="store_true", help="deploy with schedules paused (testing)")
    d.add_argument("--no-launch", action="store_true")
    d.set_defaults(fn=cmd_deploy)

    for name, fn, hlp in (("launch", cmd_launch, "re-run the launch job"), ("status", cmd_status, "show state")):
        sp = sub.add_parser(name, help=hlp)
        common(sp)
        sp.set_defaults(fn=fn)

    c = sub.add_parser("context", help="what the Genie Code skills see: the deployment's ids, progress, next step")
    c.add_argument("-p", "--profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT"))
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_context)

    ch = sub.add_parser("chapter", help="run one chapter (1-5) of the guided build")
    ch.add_argument("-p", "--profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT"))
    ch.add_argument("n", type=int, choices=range(1, 6))
    ch.add_argument("--rerun", action="store_true", help="run the chapter again even if it's done")
    ch.set_defaults(fn=cmd_chapter)

    pc = sub.add_parser("pace", help="show or switch the pace: lean (default) or steady (docs/BUDGET.md)")
    pc.add_argument("-p", "--profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT"))
    pc.add_argument("mode", choices=["status", "lean", "steady"])
    pc.add_argument("--timezone", default=None, help="IANA time zone of the store hours, e.g. America/New_York")
    pc.add_argument("--start-hour", dest="start_hour", type=int, default=None, help="store hours start (0-23)")
    pc.add_argument("--end-hour", dest="end_hour", type=int, default=None, help="store hours end (0-23, inclusive)")
    pc.add_argument("--briefing-hour", dest="briefing_hour", type=int, default=None, help="Genie briefing hour")
    pc.set_defaults(fn=cmd_pace)

    f = sub.add_parser("fit", help="run the Warehouse Fit report")
    common(f)
    f.add_argument("--mode", default="synthetic", choices=["synthetic", "history", "both"])
    f.add_argument("--lookback-days", dest="lookback_days", default="14")
    f.add_argument("--max-replay-usd", dest="max_replay_usd", default="10")
    f.set_defaults(fn=cmd_fit)

    x = sub.add_parser("destroy", help="delete everything Launchpad created")
    common(x)
    x.add_argument("--yes", action="store_true")
    x.add_argument("--keep-bundle", action="store_true", help="skip `bundle destroy` (sweeper only)")
    x.set_defaults(fn=cmd_destroy)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
