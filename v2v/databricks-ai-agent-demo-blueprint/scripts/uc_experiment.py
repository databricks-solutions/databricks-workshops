"""
Make sure NEW MLflow experiments are created UC-backed. This is the only way the skill creates or
selects an experiment by name.

- Name doesn't exist: ensure the UC schema exists, then create the experiment with Unity Catalog
  trace storage (never a silent managed experiment, which is what a bare
  `mlflow.set_experiment(<new name>)` would create).
- Name already exists (UC-backed or managed): select it and use it as-is. Existing experiments are
  never modified or converted; for a managed one a one-line note says its traces aren't in UC.

Notebook / Python:
    from uc_experiment import get_or_create_uc_experiment
    exp = get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA)   # also makes it the active experiment
    EXP_ID = exp.experiment_id

Agent Bricks CLI project (run BEFORE the first `agentbricks dev` / `agentbricks deploy`, because the
CLI only creates managed experiments):
    python uc_experiment.py --agent-toml path/to/agent.toml --catalog <catalog> --schema <schema>
"""

import argparse
import sys

import mlflow
from mlflow.entities.trace_location import UnityCatalog

# Tag that MLflow sets on experiments linked to a UC schema for trace storage
# (the same check the Agent Bricks CLI uses to detect UC-backed experiments).
UC_TRACE_TAG = "mlflow.experiment.databricksTraceDestinationPath"


def is_uc_backed(experiment) -> bool:
    return bool((getattr(experiment, "tags", None) or {}).get(UC_TRACE_TAG))


def _ensure_schema(catalog: str, schema: str) -> None:
    """The UC schema must exist before binding, or MLflow leaves an orphan experiment behind."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound

    w = WorkspaceClient()
    try:
        w.schemas.get(f"{catalog}.{schema}")
    except NotFound:
        w.schemas.create(name=schema, catalog_name=catalog)


def get_or_create_uc_experiment(name: str, catalog: str, schema: str):
    """Select experiment `name` and make it active, creating it UC-backed if it doesn't exist yet.

    Existing experiments are used as-is and never modified. Raises RuntimeError only for a deleted
    experiment (MLflow can't select it) or if a newly created experiment didn't end up UC-backed.
    """
    mlflow.set_tracking_uri("databricks")
    existing = mlflow.get_experiment_by_name(name)
    if existing is not None:
        if existing.lifecycle_stage != "active":
            raise RuntimeError(f"Experiment {name!r} is deleted. Restore it in the UI, or use a new name.")
        if not is_uc_backed(existing):
            print(f"Note: using existing experiment {name!r} as-is; it is managed, so its traces are not in "
                  "Unity Catalog. Use a new name if you want UC trace storage.")
        return mlflow.set_experiment(experiment_id=existing.experiment_id)
    _ensure_schema(catalog, schema)
    exp = mlflow.set_experiment(
        experiment_name=name,
        trace_location=UnityCatalog(catalog_name=catalog, schema_name=schema),
    )
    if not is_uc_backed(mlflow.get_experiment(exp.experiment_id)):
        raise RuntimeError(f"Experiment {name!r} was created but is not UC-backed; check UC permissions.")
    return exp


def experiment_name_from_agent_toml(path: str) -> str:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    name = (cfg.get("tracing") or {}).get("experiment_name")
    if not name:
        raise SystemExit(f"No [tracing].experiment_name in {path}; run `agentbricks tracing bind` first.")
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Create or verify a UC-backed MLflow experiment.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--name", help="Experiment path, e.g. /Users/<you>/<project>")
    src.add_argument("--agent-toml", help="Read [tracing].experiment_name from an Agent Bricks agent.toml")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--schema", required=True)
    a = ap.parse_args()
    exp_name = a.name or experiment_name_from_agent_toml(a.agent_toml)
    try:
        e = get_or_create_uc_experiment(exp_name, a.catalog, a.schema)
    except RuntimeError as err:
        sys.exit(f"ERROR: {err}")
    exp = mlflow.get_experiment(e.experiment_id)
    where = exp.tags.get(UC_TRACE_TAG) or "managed (existing, left as-is)"
    print(f"Experiment ready: {exp_name} (id {e.experiment_id}) -> {where}")
