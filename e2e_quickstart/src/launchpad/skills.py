"""The repo's Genie Code skills (`.agents/skills/launchpad-*`).

Nothing is installed any more. Genie Code loads the skills straight from the Git folder: Genie Code →
Customizations → Skills → New → Add from workspace folder → `<git folder>/e2e_quickstart/.agents/skills` (a parent
folder whose sub-folders each hold a SKILL.md). Coding agents on a laptop (Genie Code CLI, Claude Code, Codex) read the
same folder from a clone. Every skill starts with "Step 0 · Load this deployment", which looks the deployment's
values up at run time (`launchpad.context`), so a skill works before anything is deployed and needs no rendering.

Older versions copied rendered skills to `/Users/<me>/.assistant/skills/launchpad-*`; TEARDOWN still removes those.
"""

from __future__ import annotations

import os
import re

from . import naming

WORKSPACE_SKILLS_DIR = "/Workspace/.assistant/skills"

# The contract every skill follows (docs/CONTRACTS.md §11); tests/unit/test_repo_consistency.py checks it.
STEP0_HEADING = "## Step 0 · Load this deployment"
STEP0_IMPORT = "from launchpad import context; ctx = context.show()"


def skills_source_dir(files_root: str) -> str:
    return os.path.join(files_root, ".agents", "skills")


def user_skills_dir(user: str) -> str:
    """Where older versions installed the skills (TEARDOWN cleans it up)."""
    return f"/Users/{user}/.assistant/skills"


def list_local_skills(source_dir: str) -> list[str]:
    if not os.path.isdir(source_dir):
        return []
    return sorted(
        d for d in os.listdir(source_dir)
        if d.startswith(naming.SKILL_PREFIX) and os.path.isfile(os.path.join(source_dir, d, "SKILL.md"))
    )


_CTX_REF = re.compile(r"""\{ctx\[["']([a-z_]+)["']\]\}""")


def ctx_keys_used(text: str) -> set[str]:
    """Keys a skill reads from the context, as ctx["key"] (Python) or {ctx["key"]} (SQL, paths, prose)."""
    return set(re.findall(r"""ctx\[["']([a-z_]+)["']\]""", text))


def render(text: str, ctx: dict) -> str:
    """Fill a skill's values in the way Genie Code does after Step 0: <catalog>, <schema> and {ctx["key"]}.
    Used by tests/integration/validate_skills.py to run a skill's SQL and commands as written."""
    text = text.replace("<catalog>", str(ctx.get("catalog") or "")).replace("<schema>", str(ctx.get("schema") or ""))
    return _CTX_REF.sub(lambda m: str(ctx.get(m.group(1)) if ctx.get(m.group(1)) is not None else ""), text)
