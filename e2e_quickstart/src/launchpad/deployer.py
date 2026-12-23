"""Run `databricks bundle …` from inside a Databricks notebook (START_HERE / TEARDOWN).

The CLI preinstalled on serverless compute can't run in this mode, so we download the pinned official release
from GitHub, verify its SHA-256 against the published checksums, stage a copy of the repo in /tmp and run the
bundle commands with the notebook's own credentials. If GitHub egress is blocked, callers fall back to the
Git folder's **Deploy** button (see README).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import stat
import re
import subprocess
import sys
import urllib.request
import zipfile

CLI_VERSION = "1.31.0"
CLI_DIR = "/tmp/launchpad-cli"
STAGE_DIR = "/tmp/launchpad-src"
_RELEASES = "https://github.com/databricks/cli/releases/download"
_SKIP = {".git", ".venv", "node_modules", "__pycache__", ".databricks", ".pytest_cache", ".ruff_cache"}


class DeployError(RuntimeError):
    pass


def platform_suffix() -> str:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    return f"{platform.system().lower()}_{arch}"


def _http_get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "launchpad-deployer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (https only, fixed host)
        return resp.read()


def _expected_sha(sums: str, filename: str) -> str:
    for line in sums.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == filename:
            return parts[0].lower()
    raise DeployError(f"{filename} not found in SHA256SUMS")


def ensure_cli(version: str = CLI_VERSION, dest_dir: str = CLI_DIR) -> str:
    """Download + verify the Databricks CLI release once per session; returns the executable path."""
    exe = os.path.join(dest_dir, "databricks")
    if os.path.exists(exe):
        out = subprocess.run([exe, "--version"], capture_output=True, text=True)
        if version in out.stdout:
            return exe
    name = f"databricks_cli_{version}_{platform_suffix()}.zip"
    try:
        blob = _http_get(f"{_RELEASES}/v{version}/{name}")
        sums = _http_get(f"{_RELEASES}/v{version}/databricks_cli_{version}_SHA256SUMS").decode()
    except Exception as exc:
        raise DeployError(
            f"Could not download the Databricks CLI from GitHub ({exc}). Your workspace may block outbound "
            "internet from serverless compute. Use the Deployments icon in databricks.yml instead (see the README troubleshooting table)."
        ) from exc
    actual = hashlib.sha256(blob).hexdigest()
    if actual != _expected_sha(sums, name):
        raise DeployError(f"checksum mismatch for {name}: refusing to run it")
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(dest_dir)
    os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def auth_env(w) -> dict:
    """Environment for the CLI subprocess using the caller's current credentials (notebook / job / profile)."""
    headers = w.config.authenticate()
    auth = headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise DeployError("could not obtain a bearer token for the CLI")
    env = {k: v for k, v in os.environ.items() if not k.startswith("DATABRICKS_")}
    home = "/tmp/launchpad-home"
    os.makedirs(home, exist_ok=True)
    env.update({
        "DATABRICKS_HOST": w.config.host,
        "DATABRICKS_TOKEN": auth.split(" ", 1)[1],
        "DATABRICKS_AUTH_TYPE": "pat",
        "HOME": home,
        "DATABRICKS_CLI_UPGRADE_CHECK": "false",
    })
    return env


def stage_repo(src_root: str, dest: str = STAGE_DIR) -> str:
    """Copy the repo (Git folder) to local disk; the CLI writes a .databricks cache dir next to databricks.yml."""
    src_root = src_root.rstrip("/")
    if not os.path.isfile(os.path.join(src_root, "databricks.yml")):
        raise DeployError(f"{src_root} is not the Quickstart repo root (databricks.yml missing)")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(src_root, dest, ignore=lambda d, names: [n for n in names if n in _SKIP])
    return dest


def bundle_targets(src_root: str) -> dict:
    """The `targets` mapping of the bundle's databricks.yml (PyYAML is imported lazily; the notebooks install it)."""
    import yaml

    with open(os.path.join(src_root, "databricks.yml")) as f:
        return (yaml.safe_load(f) or {}).get("targets") or {}


def _bare_host(host: str | None) -> str:
    h = (host or "").strip().lower()
    for scheme in ("https://", "http://"):
        if h.startswith(scheme):
            h = h[len(scheme):]
    return h.rstrip("/")


def target_for_host(targets: dict, host: str | None) -> str:
    """The target whose workspace.host is this workspace (a target you added for a specific workspace), otherwise the
    default target (`dev`, which sets no host and deploys wherever it's opened)."""
    here = _bare_host(host)
    for name, t in targets.items():
        if here and _bare_host(((t or {}).get("workspace") or {}).get("host")) == here:
            return name
    for name, t in targets.items():
        if (t or {}).get("default"):
            return name
    return "dev"


def target_variables(targets: dict, target: str) -> dict:
    """Variable overrides a target sets (e.g. a per-environment catalog)."""
    return dict(((targets.get(target) or {}).get("variables")) or {})


def var_args(variables: dict) -> list[str]:
    return [f"--var={k}={v}" for k, v in variables.items() if v is not None and str(v) != ""]


def run_cli(exe: str, args: list[str], cwd: str, env: dict, stream: bool = True, timeout: int = 3600) -> str:
    """Run the CLI, streaming output into the notebook; raises DeployError on non-zero exit."""
    proc = subprocess.Popen([exe, *args], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        if stream:
            sys.stdout.write(line)
            sys.stdout.flush()
    rc = proc.wait(timeout=timeout)
    out = "".join(lines)
    if rc != 0:
        raise DeployError(f"`databricks {' '.join(args[:2])}` failed (exit {rc}):\n{out[-4000:]}")
    return out


class DashboardEditsError(DeployError):
    """`bundle deploy` stopped because bundle-managed dashboards were edited in the UI (e.g. mission M6)."""

    def __init__(self, keys: list[str], output: str):
        self.keys = keys
        super().__init__(dashboard_edits_message(keys) + "\n\n" + output[-1500:])


def modified_dashboards(output: str) -> list[str]:
    """Bundle keys the CLI refused to overwrite because they were edited in the UI. CLI 1.31 does this for dashboards
    (and genie_agents); for genie_spaces it doesn't compare the remote definition at all, so the Genie Agent never
    shows up here (see GENIE_EDITS_NOTE). The pattern also accepts "genie space" in case a later CLI adds the check."""
    return re.findall(r'(?:dashboard|genie space|genie agent) "([^"]+)" has been modified remotely', output)


GENIE_EDITS_NOTE = (
    "Genie Agent edits (mission M7 / prompt P7, or the Genie UI) are a different case: the CLI doesn't compare the "
    "Genie Agent's definition with the workspace, so a redeploy keeps your edits until the definition in the repo "
    "(src/genie/lakeshore_analyst.json → resources/genie.yml) changes; that deploy then replaces them without asking. "
    "To keep an edit for good, add it to src/genie/lakeshore_analyst.json and run scripts/build_genie_resource.py.")


def dashboard_edits_message(keys: list[str]) -> str:
    names = ", ".join(keys)
    return (f"You edited bundle-managed dashboard(s) in the UI ({names}) — for example in mission M6. Deploying would "
            "overwrite those edits, so the deploy stopped and nothing changed. Choose one:\n"
            "  • Keep your edits and save them into the repo: in a terminal on your clone run\n"
            + "".join(f"      BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_notification_email=<email> "
                      f"databricks bundle generate dashboard --resource {k} --force\n" for k in keys)
            + "    (no terminal? open the dashboard → ⋮ → Export, and replace the file in the Git folder's src/dashboards/)\n"
            "    commit src/dashboards/, then set widget 7 to 'yes' and re-run this cell (nothing is lost: the repo now\n"
            "    holds your version).\n"
            "  • Keep your edits, skip the redeploy: everything else is already deployed — continue with the next cell.\n"
            "  • Discard your edits: set the widget '7 · Overwrite my dashboard edits' to 'yes' and re-run this cell.\n"
            + GENIE_EDITS_NOTE)


def deploy(w, src_root: str, variables: dict, target: str = "dev", force: bool = False) -> dict:
    """`bundle deploy`. force=True overwrites dashboards edited in the UI (only when the user chose to discard them)."""
    exe = ensure_cli()
    cwd = stage_repo(src_root)
    env = auth_env(w)
    args = ["bundle", "deploy", "-t", target, "--auto-approve", *(["--force"] if force else []), *var_args(variables)]
    try:
        run_cli(exe, args, cwd, env)
    except DeployError as exc:
        keys = modified_dashboards(str(exc))
        if keys and not force:
            raise DashboardEditsError(keys, str(exc)) from None
        raise
    return summary(w, src_root, variables, target, exe=exe, cwd=cwd, env=env)


def summary(w, src_root: str, variables: dict, target: str = "dev", exe=None, cwd=None, env=None) -> dict:
    exe = exe or ensure_cli()
    cwd = cwd or stage_repo(src_root)
    env = env or auth_env(w)
    out = run_cli(exe, ["bundle", "summary", "-t", target, "-o", "json", *var_args(variables)], cwd, env, stream=False)
    return json.loads(out[out.index("{"):])


def destroy(w, src_root: str, variables: dict, target: str = "dev") -> str:
    exe = ensure_cli()
    cwd = stage_repo(src_root)
    env = auth_env(w)
    return run_cli(exe, ["bundle", "destroy", "-t", target, "--auto-approve", *var_args(variables)], cwd, env)
