"""End-to-end test against a live workspace. Deploys Launchpad into a dedicated schema with schedules PAUSED,
runs launch, verifies mission M0, runs the daily job once, then tears everything down and asserts nothing is left.

  DATABRICKS_CONFIG_PROFILE=<profile> LP_IT_CATALOG=<catalog> \
    uv run pytest tests/integration -m integration -s

Costs a few dollars of DBUs (90-day backfill at scale 0.25 by default).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from launchpad import api, launcher, naming
from launchpad import state as st
from launchpad.config import LaunchpadConfig

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[2]
PROFILE = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
CATALOG = os.environ.get("LP_IT_CATALOG", "workspace")
SCHEMA = os.environ.get("LP_IT_SCHEMA", "launchpad_it")
DEMO_ID = os.environ.get("LP_IT_DEMO_ID", "launchpad-it")
SCALE = os.environ.get("LP_IT_SCALE", "0.25")


def bundle(*args: str) -> str:
    w = api.client(PROFILE)
    variables = {"catalog": CATALOG, "schema": SCHEMA, "demo_id": DEMO_ID, "scale": SCALE,
                 "notification_email": api.current_user(w), "schedule_pause_status": "PAUSED",
                 "app_name": "launchpad-it-ops", "lakebase_project": "launchpad-it-db"}
    cmd = ["databricks", "bundle", *args, "-t", "default", "-p", PROFILE,
           *[f"--var={k}={v}" for k, v in variables.items()]]
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout


@pytest.fixture(scope="module")
def w():
    return api.client(PROFILE)


@pytest.fixture(scope="module")
def cfg():
    return LaunchpadConfig(catalog=CATALOG, schema=SCHEMA, demo_id=DEMO_ID, app_name="launchpad-it-ops",
                           lakebase_project="launchpad-it-db")


@pytest.fixture(scope="module")
def deployed(w):
    bundle("validate")
    bundle("deploy", "--auto-approve")
    return json.loads(bundle("summary", "-o", "json"))


def _run(w, job_id, params=None):
    run = launcher.wait(w, launcher.run_job(w, job_id, params), poll_s=20)
    assert launcher.succeeded(run), launcher.render_text(run)
    return run


def test_01_launch(w, cfg, deployed):
    _run(w, int(deployed["resources"]["jobs"]["launch"]["id"]))
    s = st.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    assert s["missions"].get("M0", {}).get("status") == "done", s["missions"]


def test_02_daily(w, deployed):
    _run(w, int(deployed["resources"]["jobs"]["daily"]["id"]))


def test_03_teardown_leaves_nothing(w, cfg, deployed):
    from launchpad import teardown

    saved = st.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
    teardown.run(w, cfg, confirm="DELETE LAUNCHPAD", dry_run=False, state=saved, include_bundle_root=False)
    try:
        bundle("destroy", "--auto-approve")
    except AssertionError as e:  # resources already removed by the sweeper
        print("bundle destroy:", e)
    final = teardown.run(w, cfg, confirm="DELETE LAUNCHPAD", dry_run=False, state=saved, include_bundle_root=True,
                         wait_s=20)
    check = teardown.run(w, cfg, dry_run=True, state=saved)
    assert final.get("clean") and not check["planned"], teardown.format_table(check["planned"] or final["failed"])
    assert api.get_or_none(w, f"/api/2.1/unity-catalog/schemas/{cfg.catalog}.{cfg.schema}") is None
    assert not [j for j in naming.ALL_JOBS if list(w.jobs.list(name=j))
                and any((x.settings.tags or {}).get("launchpad") == DEMO_ID for x in w.jobs.list(name=j))]
