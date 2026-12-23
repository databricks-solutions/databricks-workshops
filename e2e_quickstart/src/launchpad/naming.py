"""Canonical names (see docs/CONTRACTS.md §1). Import these instead of hard-coding strings."""

from __future__ import annotations

# The workshop's namespace in databricks-solutions/databricks-workshops. Every bundle resource gets
# presets.name_prefix (WORKSHOP_PREFIX) in front of the name written in resources/*.yml; the schema becomes
# WORKSHOP + "_launchpad". Apps, volumes and Lakebase projects get no prefix, so their names carry it themselves.
WORKSHOP = "e2e_quickstart"
WORKSHOP_PREFIX = f"[{WORKSHOP}] "
BUNDLE_NAME = WORKSHOP
UI_FOLDER = WORKSHOP  # /Users/<you>/e2e_quickstart holds the dashboards and the Genie Agent

PREFIX = "launchpad"
DISPLAY_PREFIX = "Quickstart"


def deployed(base: str) -> str:
    """Name of a bundle resource as deployed: presets.name_prefix + the name in resources/*.yml."""
    return f"{WORKSHOP_PREFIX}{base}"


def strip_workshop_prefix(name: str | None) -> str:
    """`[e2e_quickstart] launchpad-02-daily` -> `launchpad-02-daily`; other names are returned unchanged."""
    n = (name or "").strip()
    p = WORKSHOP_PREFIX.strip()
    return n[len(p):].strip() if n.lower().startswith(p.lower()) else n


# Display names that start with these (lowercased, workshop prefix stripped) follow the naming convention too.
DISPLAY_NAME_STARTS = ("quickstart ·", "quickstart serverless sql", "quickstart lakehouse rt", "quickstart ops console")

SQL_WAREHOUSE_NAME = deployed("Quickstart Serverless SQL")
RT_WAREHOUSE_NAME = deployed("Quickstart Lakehouse RT")
PIPELINE_NAME = deployed("launchpad-medallion")

JOB_SETUP = deployed("launchpad-00-setup")  # run during deploy (job_runs.setup_run) so the Genie Agent's tables exist
JOB_LAUNCH = deployed("launchpad-01-launch")
JOB_DAILY = deployed("launchpad-02-daily")
JOB_WAREHOUSE_FIT = deployed("launchpad-03-warehouse-fit")
JOB_EVENING_GUARD = deployed("launchpad-04-evening-guard")
JOB_PULSE = deployed("launchpad-05-pulse")  # hourly in store hours, steady pace only (src/launchpad/pace.py)
ALL_JOBS = (JOB_SETUP, JOB_LAUNCH, JOB_DAILY, JOB_WAREHOUSE_FIT, JOB_EVENING_GUARD, JOB_PULSE)
# state["resources"]["jobs"] key of each job
JOB_KEYS = {JOB_SETUP: "setup", JOB_LAUNCH: "launch", JOB_DAILY: "daily", JOB_WAREHOUSE_FIT: "warehouse_fit",
            JOB_EVENING_GUARD: "evening_guard", JOB_PULSE: "pulse"}

DASHBOARD_EXECUTIVE = deployed("Quickstart · Executive Overview")
DASHBOARD_FINOPS = deployed("Quickstart · FinOps & Spend")
DASHBOARD_WAREHOUSE_FIT = deployed("Quickstart · Warehouse Fit")

# The Genie Agent is a bundle resource (resources/genie.yml, key GENIE_RESOURCE_KEY): its title there is the base
# title and presets.name_prefix adds the workshop prefix.
GENIE_SPACE_BASE_TITLE = "Quickstart · Lakeshore Analyst"
GENIE_SPACE_TITLE = deployed(GENIE_SPACE_BASE_TITLE)
GENIE_RESOURCE_KEY = "lakeshore_analyst"

DEFAULT_SCHEMA = f"{WORKSHOP}_launchpad"
DEFAULT_DEMO_ID = WORKSHOP
DEFAULT_APP_NAME = "e2e-quickstart-ops"
DEFAULT_LAKEBASE_PROJECT = "e2e-quickstart-db"
LAKEBASE_BRANCH = "production"
LAKEBASE_ENDPOINT = "primary"
LAKEBASE_DATABASE = "databricks_postgres"  # built-in default DB of every Lakebase project

VOLUME_LANDING = "landing"
VOLUME_REPORTS = "reports"
VOLUME_STATE = "state"

SKILL_PREFIX = "launchpad-"

TAG_KEY = "launchpad"
TAG_MODULE_KEY = "launchpad_module"
MODULES = (
    "foundation",
    "ingest",
    "pipeline",
    "jobs",
    "warehousing",
    "realtime",
    "lakebase",
    "app",
    "ai",
    "genie",
    "finops",
    "fit",
    "optional",
)

ENTITIES = ("customers", "products", "stores", "orders", "clickstream", "tickets")


def alert_name(what: str) -> str:
    """Display name of a bundle alert as deployed."""
    return deployed(f"{DISPLAY_PREFIX} · {what}")


def is_launchpad_name(name: str | None) -> bool:
    """True if a resource name follows the Quickstart naming convention (display or technical names)."""
    if not name:
        return False
    n = strip_workshop_prefix(name).lower()
    return (n.startswith(PREFIX) or n.startswith("[launchpad") or n.startswith("launchpad ·")
            or n.startswith(WORKSHOP) or n.startswith(WORKSHOP.replace("_", "-"))
            or any(n.startswith(d.lower()) for d in DISPLAY_NAME_STARTS))
