---
name: launchpad-teardown
description: Explain or run the Quickstart teardown — list everything the Quickstart created and delete it safely with verification. Use for "tear down", "delete the quickstart", "clean up", "remove everything", "stop paying".
---

# Teardown (mission M17)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

TEARDOWN deletes everything Quickstart created and verifies nothing is left: app, jobs, pipeline, warehouses,
dashboards, alerts, Genie Agent, Lakebase project (permanent), synced tables, optional endpoints, the schema
`<catalog>.<schema>` with all tables and volumes, Genie Code skills installed by earlier versions, bundle files — and restores
workspace settings it changed. It never deletes the user's Git folder or anything not named/tagged Quickstart.

## Steps
1. Always start with a **dry run** and show the list:
   ```python
   from launchpad import api, teardown; from launchpad.config import QuickstartConfig
   w = api.client(); cfg = QuickstartConfig(catalog=ctx["catalog"], schema=ctx["schema"], demo_id=ctx["demo_id"])
   teardown.run(w, cfg, dry_run=True)
   ```
2. Only if the user explicitly confirms, tell them to open the **TEARDOWN** notebook at the root of their Git
   folder, type `DELETE QUICKSTART` in the confirm widget and run all. Do not run the destructive step yourself.
3. Afterwards the TEARDOWN notebook prints "0 resources remaining". Then remind the user to remove the skills folder
   they added in Genie Code (Customizations → Skills → **Folders** → remove `…/e2e_quickstart/.agents/skills`; that
   deletes no files) and, when they no longer need it, the Git folder. Billing for deleted resources stops
   immediately; usage records stay in system tables (that's expected).
