---
name: launchpad-explore
description: Choose-your-own-adventure guide for the Databricks End-to-End Quickstart — suggests the next 3 further-exploration prompts (Explore, Build, Stretch) from the repo's prompt library, matched to what the user wants to dig into, what they've already done and the budget left, or lists one area's full menu. Use for "what next", "explore more", "go deeper", "more prompts", "choose your own adventure", "what else can I try".
---

# Explore further (choose your own adventure)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

## 1 · Load the prompt library
The library is `<quickstart>/prompts/explore/NN_<area>.md`; the format is defined in `<quickstart>/prompts/README.md`.
```python
import glob, os, re
items = []
for f in sorted(glob.glob(os.path.join(ctx["quickstart_root"], "prompts", "explore", "*.md"))):
    text = open(f).read()
    for m in re.finditer(r"^### (X-[A-Z]+-\d+) · (.+?)\n(.*?)(?=^### |\Z)", text, re.M | re.S):
        body = m.group(3)
        field = lambda k: (re.search(rf"^- \*\*{k}:\*\* (.+)$", body, re.M) or [None, ""])[1]
        prompt = re.search(r"```text\n(.*?)```", body, re.S)
        items.append({"id": m.group(1), "title": m.group(2), "area": os.path.basename(f)[3:-3],
                      "level": field("Level"), "time": field("Time"), "cost": field("Cost"),
                      "skills": field("Skills"), "creates": field("Creates"), "undo": field("Undo"),
                      "prompt": prompt.group(1).strip() if prompt else ""})
print(len(items), "prompts in", len({i["area"] for i in items}), "areas")
```

## 2 · Know where the user is
- Chapters and missions done: `ctx["chapters"]`, `ctx["missions"]`. If `ctx["launch_complete"]` is false, offer only
  prompts for areas whose chapter is done (Ch1 → 01; Ch2 → 02, 03; Ch3 → 09, 10; Ch4 → 06, 07, 08, 04; Ch5 → 05, 13,
  12) and suggest finishing the setup with `launchpad-start`.
- Spent so far: `SELECT round(sum(usd), 2) FROM <catalog>.<schema>.fin_usage_daily WHERE attributed_by <> 'none'`
  vs `ctx["budget_usd"]` (see `launchpad-finops`; billing lags a few hours).
- Previews: `from launchpad import preflight; previews = preflight.preview_status()` (read-only; Previews-page
  name → on/off). If a prompt you'd offer names a preview that's off, say so in its line, for example "needs Genie
  Agent Subagents (Beta) on under Previews (a workspace admin)", or offer another prompt instead.

## 3 · Offer three paths
- If the user named an area (e.g. "dashboards", "Lakebase"), pick from that area; otherwise use the area of the
  last chapter or mission they finished, plus one adjacent area.
- Offer **one Explore, one Build and one Stretch**, numbered, each on one line: ID, title, time, cost, and what it
  creates. Skip any whose ID the user already did in this chat. Drop the Stretch if less than ~15% of the spend limit is
  left, and say why.
- "Show me everything about <area>": list that area's menu as a table (ID, title, level, time, cost).

## 4 · Run the choice
Print the chosen prompt verbatim, then carry it out by following the skill(s) it names (load that skill), including
Step 0 and its verify step. **Before a Stretch prompt, or anything estimated over ~$5, state the cost and wait for a
yes.** When it's done, say what was created and how to undo it (the prompt's **Undo** line), then offer the next three.

## Verify
Before offering the next three, run the verify step of the skill the prompt used and quote its result (rows, ids,
states). If the prompt matches a mission, also run `src/notebooks/ops/verify` with that `mission=<id>`.

## Rules
Everything a prompt creates stays in `<catalog>.<schema>`, or is named `launchpad-…` / `Launchpad · …`, tagged
`launchpad=<demo_id>` and registered in the state file, so TEARDOWN removes it. Never touch non-Launchpad
resources. Costs in the library are estimates at list price; say so.
