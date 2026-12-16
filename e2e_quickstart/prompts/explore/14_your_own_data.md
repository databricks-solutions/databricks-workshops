# 14 · Your own data

Bring your own data (BYOD) runs the same pipeline, dashboards, Genie Agent and app on your tables: you map them onto
the Launchpad data contract, a validator proves the mapping, and an activation exports your data into the landing
volume. Only SELECTs run against your tables. These prompts go from "does my data fit?" to a full switch, and back.
See [../../docs/BYOD.md](../../docs/BYOD.md). Format and conventions: [../README.md](../README.md). Costs are
estimates at list price.

### X-BYOD-1 · Does my data fit the contract?
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-byod`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-byod My data is in <catalog>.<schema>. Without writing anything, list its tables and tell me which
Launchpad contract entities (customers, products, stores, orders, clickstream, tickets) each could map to, which
required columns are missing, and what that means for the dashboards and the Genie Agent.
```

### X-BYOD-2 · Try the worked example first
- **Level:** Explore
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-byod`
- **Creates:** nothing (a validation report only)
- **Undo:** nothing to undo

```text
@launchpad-byod Validate the worked TPC-H mapping in tests/fixtures/byod_tpch_mapping.yml against samples.tpch without
activating it, and explain each check the validator ran and the patterns the mapping uses (CASE for codes, windowed
facts).
```

### X-BYOD-3 · Map one entity first
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-byod`
- **Creates:** a draft `byod_mapping.yml` in the Launchpad state volume
- **Undo:** delete the file; TEARDOWN drops the schema and its volumes

```text
@launchpad-byod My data is in <catalog>.<schema>. Map only the customers entity onto the Launchpad contract, save the
mapping, validate it and fix any failures. Do not map other entities and do not activate.
```

### X-BYOD-4 · A Genie test plan for my data
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-byod`, `launchpad-genie-agent`
- **Creates:** nothing (a list of questions with expected SQL)
- **Undo:** nothing to undo

```text
@launchpad-byod Based on my tables in <catalog>.<schema> and the mapping so far, write 10 business questions my team
would ask, with the SQL answer for each written directly against my source tables. I'll use them as Genie Agent
benchmarks after activation.
```

### X-BYOD-5 · Switch Launchpad to my data
- **Level:** Stretch
- **Time:** 60 min
- **Cost:** ~$5–20 (estimate; depends on your data volume and the pipeline full refresh)
- **Skills:** `launchpad-byod`, `launchpad-finops`
- **Creates:** your data in the landing volume and the Launchpad tables; the synthetic files move to `landing/_archive/`
- **Undo:** follow "Going back to synthetic data" in docs/BYOD.md, or TEARDOWN and launch again

```text
@launchpad-byod My full mapping validates with no failures. Tell me the estimated cost of activation for my data
volume, wait for my yes, then activate BYOD, run the pipeline full refresh, and show me the dashboard and Genie Agent
working on my data.
```

### X-BYOD-6 · My warehouse choice, on my real workload
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$5–8 (estimate; replay capped at $5)
- **Skills:** `launchpad-warehouse-fit`
- **Creates:** two Warehouse Fit history runs (rows in `fit_*`)
- **Undo:** nothing to undo

```text
@launchpad-warehouse-fit First analyze my last 14 days of query history statically with no replay. Then replay only
the 5 patterns with the most SELECT volume, with a $5 replay budget, and tell me which of my team's workloads would
move to Lakehouse//RT, the share of SELECT volume that is, and what to test next.
```
