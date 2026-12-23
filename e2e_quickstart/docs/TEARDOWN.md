# Tearing down the Databricks End-to-End Quickstart

Open the **TEARDOWN** notebook (or run `./scripts/launchpad destroy -p <profile>`). The first pass is a dry run, so it
only shows what would be removed until you type the confirmation phrase.

Its widgets are **1 · Catalog**, **2 · Demo id (advanced)** and **3 · Type DELETE QUICKSTART to confirm**. Bundle
resources are named `[e2e_quickstart] <name>`; the tables below use the short names.

1. Run all. The **Plan** cell is a dry run: read the table of what will be deleted.
2. Type `DELETE QUICKSTART` in widget **3** and re-run the last cells.
3. The last line should read **0 Quickstart resources remaining**. If it does not, the notebook lists what is left.
4. In Genie Code, remove the skills folder you added: **Customizations** → **Skills** → **Folders** → remove
   `…/e2e_quickstart/.agents/skills`. It's your own setting, so TEARDOWN can't change it; removing it deletes no files.

## What gets deleted

The Quickstart only deletes an object when **both** hold:

- its name follows the workshop's convention (the `[e2e_quickstart] ` prefix, or the names `e2e-quickstart-ops`,
  `e2e-quickstart-db` and `e2e_quickstart_launchpad`), **and**
- it carries the demo tag `launchpad = <demo_id>`, **or** it is recorded in the Quickstart's state file, **or** it sits in
  the workshop folder `/Users/<you>/e2e_quickstart`.

Anything else with a similar name (for example a job called `launchpad-report` that is not part of this demo, or a
dashboard named `Quickstart · Sales` in another folder) is listed as **kept** and never touched.

TEARDOWN also runs the bundle's **Destroy** at the end. Destroy alone leaves the objects the launch and the missions
created through the API, which TEARDOWN removes first:

| Resource | Removed by teardown |
|---|---|
| Jobs (`launchpad-01-launch` … `-05-pulse`, plus any mission jobs). Running runs are cancelled first. | yes |
| Lakeflow pipeline `launchpad-medallion` | yes |
| Ops app `e2e-quickstart-ops` | yes (stopped, then deleted) |
| Dashboards: Executive Overview, FinOps & Spend, Warehouse Fit | yes (moved to trash) |
| SQL alerts `Quickstart · …` (spend, revenue drop, sentiment spike, data quality) | yes (moved to trash) |
| Genie Agent `Quickstart · Lakeshore Analyst` (a bundle resource, so Destroy also removes it) and other Genie Agents the demo created | yes |
| Synced table `gold_customer_360` (Lakebase) and other registered synced tables | yes |
| Serving endpoint created by mission M16a | yes |
| Delta share and recipient, registered model and MLflow experiment created by the M16 missions | yes |
| Lakebase branches created by missions (e.g. `dev` from prompt P9) | yes (with the project) |
| Lakebase Autoscaling project `e2e-quickstart-db` | yes, **purged** (data is not recoverable) |
| Schema `<catalog>.e2e_quickstart_launchpad` with its tables, volumes and the state file | yes (`DROP SCHEMA … CASCADE`) |
| SQL warehouses `Quickstart Serverless SQL` and `Quickstart Lakehouse RT` | yes |
| Genie Code skills `launchpad-*` that an older version installed under `/Users/<you>/.assistant/skills` (this version installs none) | yes |
| The folder `/Users/<you>/e2e_quickstart` and the bundle folder `.bundle/e2e_quickstart/<target>` (only if they hold nothing else) | yes |
| Workspace settings the Quickstart changed (for example the Run Genie Code analysis on alert fire setting) | **restored** to the value they had before |

## What is not deleted

- **The Git folder** that holds this repository and the TEARDOWN notebook itself.
- **Your catalog.** The Quickstart uses an existing catalog and only drops the demo schema inside it. A catalog is only
  dropped if the Quickstart created it itself (recorded in the state file).
- **Billing and query history.** `system.billing.*` and `system.query.history` are account records. They keep the
  demo's usage for the retention period; the FinOps dashboard shows it until then.
- **Your other workspace objects,** including anything with a similar name that does not belong to this demo.
- **Trash.** Dashboards and alerts go to the workspace trash, which Databricks empties on its own schedule.

## Verify

After the run, the notebook re-scans the workspace with the same rules and prints anything still there. Because
the scan reads the same listings the deletions read, a freshly trashed dashboard or alert can take a few seconds to
disappear from them; re-run the teardown (dry run) to confirm.

## Safety notes

- Teardown needs the state file to know the demo's resources. If the state file was removed, only tagged and
  folder-located objects are found; untagged resources must be removed by hand.
- Re-running teardown is safe: objects already gone are reported as "gone".
- A workspace holds one copy of the workshop, because its names are fixed. If the schema `e2e_quickstart_launchpad`
  already exists, the deploy fails before it creates anything else, so a second copy cannot overwrite this one.
