# 10 · Databricks Apps: the Ops Console

The Ops Console is a Databricks App (FastAPI + React) that ties the Quickstart together: Mission Control, the embedded
Executive dashboard, the Latency Race, Live Orders, Ask AI and Warehouse Fit. It runs as its own service principal
with only the resources it declares. These prompts explain how it's wired, watch it run, change it safely and build
a second small app.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price; the app bills about
$0.48/h while it runs and sleeps after 30 idle minutes.

### X-APP-1 · How the Ops Console is wired
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0.50 (estimate)
- **Skills:** `launchpad-app`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-app Explain how the Ops Console works: for each page, which app resource it uses (warehouses, Lakebase,
model endpoints, the Warehouse Fit job, the state volume) and which code file serves it. Then check whether the app
is running and start it if I'm about to use it.
```

### X-APP-2 · Read the logs while you click
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0.50 plus app time (estimate)
- **Skills:** `launchpad-app`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-app I'll run one Latency Race and place one order in the Ops Console. Show me how to open the app's logs
(Logs page or /logz), then find and explain the log lines for both actions, including how long each backend call took.
```

### X-APP-3 · Who is the app?
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-app`, `launchpad-governance`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-app Show me the Ops Console's service principal, every resource and permission it has, who can use the
app, and one permission you'd remove if this went to production. Explain how the app authenticates without your token.
```

### X-APP-4 · Ask AI vs the Genie Agent
- **Level:** Explore
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-app`, `launchpad-genie-agent`
- **Creates:** chats in the app and conversations in the Genie Agent
- **Undo:** nothing to undo

```text
@launchpad-app Give me three questions to ask both in the Ops Console's Ask AI page and in the Lakeshore Analyst
Genie Agent. After I've asked them, compare the answers and the SQL or tool calls behind them, and explain when each
approach is the better fit.
```

### X-APP-5 · Add a backend endpoint
- **Level:** Build
- **Time:** 40 min
- **Cost:** ~$1 plus a redeploy (estimate)
- **Skills:** `launchpad-app`
- **Creates:** a new route in `apps/ops-console` in your Git folder
- **Undo:** revert the change in your Git folder and redeploy

```text
@launchpad-app In my Git folder, add a backend-only route GET /api/top-products to the Ops Console that returns the
top 10 products by 30-day revenue from gold_product_performance on the Lakehouse//RT warehouse, following the
existing server code's style. Tell me how to redeploy, then how to call it from my browser.
```

### X-APP-6 · What the app really costs
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-app`, `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-app Using the FinOps tables and system.billing.usage for this workspace, show how many hours the Ops
Console ran each day this week and what that cost, compare it with the always-on cost, and explain the idle-stop
setting and how to change it.
```

### X-APP-7 · A second, small app
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$1–2 (estimate; ~$0.48/h while it runs)
- **Skills:** `launchpad-app`
- **Creates:** app `launchpad-store-lookup` with source in `/Users/<you>/e2e_quickstart/store-lookup` (registered)
- **Undo:** stop and delete the app; TEARDOWN deletes it and the folder

```text
@launchpad-app Build a tiny second app, launchpad-store-lookup: a single page where I pick a store and see its last
30 days of orders and revenue from gold_store_daily, using the Quickstart Serverless SQL warehouse as an app resource
with CAN_USE. Deploy it, register it, give me its URL, and stop it when I say I'm done.
```
