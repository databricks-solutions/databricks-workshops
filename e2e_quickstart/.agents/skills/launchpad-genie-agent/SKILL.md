---
name: launchpad-genie-agent
description: Improve the Launchpad Genie Agent "Launchpad · Lakeshore Analyst" — add instructions, sample questions, trusted example SQL and benchmarks, then re-run benchmarks. Use for "improve Genie", "Genie got it wrong", "add a sample question", "Genie benchmark".
---

# Improve the Genie Agent (mission M7)

## Step 0 · Load this deployment
Run once per chat, in a Python cell on serverless. `<quickstart>` is the `e2e_quickstart` folder that holds this
skill's `.agents` folder (for a Git folder: `/Workspace/Users/<you>/<repo>/e2e_quickstart`).
```python
import sys; sys.path.insert(0, "<quickstart>/src")
from launchpad import context; ctx = context.show()
```
Below, `<catalog>`, `<schema>` and `ctx["…"]` mean the values it prints. If it says the quickstart isn't deployed
yet, switch to the `launchpad-start` skill.

Genie Agent: `{ctx["workspace_host"]}/genie/rooms/{ctx["genie_space_id"]}` on warehouse `{ctx["sql_warehouse_id"]}`, in
`/Users/<you>/e2e_quickstart`. It's a bundle resource: the deploy creates it from `resources/genie.yml`, which
`scripts/build_genie_resource.py` generates from `{ctx["files_root"]}/src/genie/lakeshore_analyst.json` (tables,
text_instructions, sample_questions, example_sqls, benchmarks). The steps below apply a change right away through the
API (`launchpad.genie.create_or_update_space`). A redeploy keeps that change until the definition in the repo changes;
that deploy then replaces it. To keep it for good, add the same entries to `src/genie/lakeshore_analyst.json` in the
user's Git folder and run `scripts/build_genie_resource.py` there (say so to the user).

## Steps
1. Reproduce the problem: ask the Genie Agent the user's question (Genie UI, or the Conversation API) and read the SQL.
2. Write the correct SQL yourself and TEST it on the Serverless SQL warehouse.
3. Fix the Genie Agent with the smallest change that works, in this order of preference:
   a. add an `example_sqls` entry (question + tested SQL) for this kind of question. **Genie can only query the
      Genie Agent's own tables** — if your SQL needs a table that isn't in `tables`, add it first (identifier + a one-line
      description), otherwise Genie ignores the example and keeps estimating. Example: exact return rates need the
      line-level `gold_sales_lines` (`status = 'returned'`); without it Genie estimates them from
      `gold_product_performance` (product-level 90-day rates weighted by 30-day units);
   b. add/clarify a `text_instructions` line (definitions, default time windows, which table to prefer);
   c. add column descriptions/synonyms on the relevant table.
4. Apply it (Python, from a notebook):
   ```python
   import json
   from launchpad import api, genie
   w = api.client(); d = json.load(open(f'{ctx["quickstart_root"]}/src/genie/lakeshore_analyst.json'))
   d["tables"].append({"identifier": "{catalog}.{schema}.gold_sales_lines",       # only if the SQL needs it
                       "description": "Order lines (non-cancelled orders) with status; use for exact return rates."})
   d["example_sqls"].append({"question": "...", "sql": "..."})   # your change; write tables as {catalog}.{schema}.<t>
   d["benchmarks"].append({"question": "...", "sql": "..."})     # same question + SQL as the ground truth
   genie.create_or_update_space(w, definition=d, catalog=ctx["catalog"], schema=ctx["schema"],
       warehouse_id=ctx["sql_warehouse_id"], parent_path="", space_id=ctx["genie_space_id"])
   ```
   (Or edit the instructions in the Genie UI — also fine; mention it won't be in the repo.)
5. Add the question as a **benchmark** and run benchmarks in the Genie UI (Benchmarks tab); report accuracy.

## Guardrails
The Genie Agent runs on Serverless SQL; Lakehouse Real-Time (Lakehouse//RT, Beta) doesn't support it. Don't add tables outside
`<catalog>.<schema>`. Keep instructions short and factual.
