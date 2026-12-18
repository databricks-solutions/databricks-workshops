# Start here with Genie Code

Genie Code is the front door to this quickstart: it checks your workspace, deploys, and builds the platform in five
chapters, explaining each layer as it appears. The prompts below drive the `launchpad-start` skill, which runs the
tested cells of the **START_HERE** notebook, so the result is the same every time; only Genie Code's wording varies.

## Before the first prompt (once, about 2 minutes)

1. **Get the files:** Workspace → **Create** → **Git folder** with
   `https://github.com/databricks-solutions/databricks-workshops` (or use **Open in Databricks** once it's published).
2. **Add the skills:** open Genie Code → **Customizations** → **Skills** → **New** → **Add from workspace folder** →
   select `<your Git folder>/e2e_quickstart/.agents/skills`. The skills load straight from the folder; nothing is
   copied or installed. You should see 19 `launchpad-*` skills. If the list is empty, click **Refresh**.
3. **Turn on the previews:** all 12 in the README's [Previews to turn on](../README.md#previews-to-turn-on) list,
   under **Previews** (a workspace admin). Lakehouse//RT also needs your Databricks account team to enable its Beta
   first. Preflight tells you which are still off.
4. **Open `e2e_quickstart/START_HERE`**, then open Genie Code in it and switch to **Agent mode**.

## The prompts

Copy one into Genie Code exactly as written. Typing `@` opens a picker of tables and other objects. Press **Esc** and
keep typing: Genie Code loads the skill from the name in your prompt.

**Start**: checks the workspace, deploys (or confirms an Open in Databricks deploy), then offers chapter 1.
```
@launchpad-start Get me started with the Databricks End-to-End Quickstart in this workspace.
```

**Continue**: picks up at the next chapter that isn't done, in this chat or a new one.
```
@launchpad-start continue
```

**Where am I?**: what's deployed, which chapters are done, and what the next step costs.
```
@launchpad-start Where am I? Show what's deployed, which chapters are done and what's next.
```

**Explain a chapter first**: what it builds, its time and cost, and what to look at afterwards. Nothing runs.
```
@launchpad-start Explain chapter 2 before we run it: what it builds, what it costs and what to look at afterwards.
```

**Skip ahead**: runs a chapter now (only if the chapters before it are done).
```
@launchpad-start Run chapter 3 now.
```

**Keep going**: runs the remaining chapters one after another, with a short tour after each.
```
@launchpad-start Build the rest of the chapters without stopping, and give me a short tour after each one.
```

**Something failed**: finds the failed task, explains it with Diagnose Error, fixes it and resumes.
```
@launchpad-start Chapter 2 failed. Find out why, fix it and resume.
```

**Validation:** 2026-12-16, in Genie Code (Agent mode) in a test workspace, with the skills registered from the
folder:
- **Where am I?** Genie Code loaded `launchpad-start` from the plain-text mention and ran its Step 0. It reported the
  deployment, the chapters and the missions correctly.
- **A chapter run** (chapter 3, re-run). Genie Code ran START_HERE's Install and Settings cells, then the chapter
  cell: a 3-task partial run of the launch job, SUCCESS in about 2 minutes. It then reported the checkpoint and the
  tour.
- **The chapters themselves:** run with the same code from a terminal (`launchpad chapter N`), all five passed.

## The chapters

| Ch | What it builds | Time | Cost* |
|---|---|---|---|
| 0 | Readiness check and deploy (the deploy builds today's data, runs the pipeline once and creates the Genie Agent) | ≈ 10–15 min | ≈ $1–5 |
| 1 | **Land the data**: 90 days of synthetic Lakeshore Outfitters data as files in the `landing` volume | ≈ 8–10 min | ≈ $0.50 |
| 2 | **Build the medallion**: the Lakeflow pipeline over 90 days (Auto Loader, AUTO CDC, expectations, AI Functions) | ≈ 17 min | ≈ $29 |
| 3 | **Serve it**: Lakebase tables and a synced table for the Ops Console app | ≈ 4–5 min | < $1 |
| 4 | **Analyze**: a tour of the dashboards, the Genie Agent and the alerts (nothing to run) | your time | ≈ $1–2 |
| 5 | **Optimize and verify**: cost snapshot, a quick Lakehouse//RT vs Serverless SQL benchmark, the launch check | ≈ 8 min | ≈ $2–3 |

\* List prices measured in a test workspace on AWS us-east-1, Dec 2026; yours may differ. About $28 of chapter 2 is AI
Functions enriching the last 7 days of support tickets in one batch; the bundle variable `ai_backfill_days=0` skips
it, but then the AI ticket columns only fill up day by day.

No Genie Code in your workspace? Open START_HERE and click **Run all** instead (about 50 minutes): it runs the
same cells in order.

## After chapter 5

- **The 30-day missions:** [docs/MISSIONS.md](../docs/MISSIONS.md), with a Genie Code prompt for each in
  [missions.md](missions.md).
- **Go deeper in any area:** the further-exploration prompts in [README.md](README.md), or ask
  `@launchpad-explore What should I try next?`.
- **Done?** Run **TEARDOWN** (or ask `@launchpad-teardown`).
