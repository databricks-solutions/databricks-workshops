# 06 · AI/BI dashboards

Three dashboards ship with the Quickstart: **Quickstart · Executive Overview** (also embedded in the app),
**Quickstart · FinOps & Spend** and **Quickstart · Warehouse Fit**. These prompts take them apart, then use Genie Code
in the dashboard editor to build your own. New dashboards keep the bundle's ones untouched, so a redeploy never
conflicts with your work.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-DASH-1 · Tour the Executive Overview
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-dashboard`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-dashboard Give me a guided tour of Quickstart · Executive Overview: what each page (Overview, Customers,
Products & stores, Digital & support) answers, which filters cross-filter which widgets, and three questions to try
with its Ask Genie button.
```

### X-DASH-2 · What's behind a widget
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-dashboard`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-dashboard Read the Executive Overview's definition and list its datasets with the tables each one reads.
Explain three of the queries in plain language, and point out which ones use the metric view mv_lakeshore_sales and
why that matters.
```

### X-DASH-3 · A dashboard from one sentence
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$2 (estimate)
- **Skills:** `launchpad-dashboard`
- **Creates:** dashboard `Quickstart · Store operations` in `/Users/<you>/e2e_quickstart` (registered)
- **Undo:** delete the dashboard; TEARDOWN deletes it

```text
@launchpad-dashboard Create a new dashboard "Quickstart · Store operations" in my e2e_quickstart folder on the
Quickstart Serverless SQL warehouse: revenue per store type, the top 10 stores by revenue over 30 days, daily orders
per region, and a store map. Test every dataset query first, then build it with Genie Code in the dashboard editor
and register it.
```

### X-DASH-4 · Filters and parameters that work across pages
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-dashboard`
- **Creates:** changes to your `Quickstart · Store operations` dashboard
- **Undo:** remove the filters; TEARDOWN deletes the dashboard

```text
@launchpad-dashboard In "Quickstart · Store operations", add a region filter that applies to every widget and a date
range parameter that drives the daily orders chart. Explain the difference between a filter and a parameter here.
```

### X-DASH-5 · Make it presentable
- **Level:** Build
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-dashboard`
- **Creates:** changes to your `Quickstart · Store operations` dashboard
- **Undo:** revert in the editor; TEARDOWN deletes the dashboard

```text
@launchpad-dashboard Use Genie Code in the dashboard editor of "Quickstart · Store operations" to add titles and
one-line descriptions to every widget, a header text box, and a consistent color for each store type. Publish it.
```

### X-DASH-6 · A weekly snapshot in your inbox
- **Level:** Stretch
- **Time:** 15 min
- **Cost:** ~$1 per scheduled run (estimate; it wakes the warehouse)
- **Skills:** `launchpad-dashboard`, `launchpad-finops`
- **Creates:** a weekly schedule with you as subscriber on your own dashboard
- **Undo:** delete the schedule; TEARDOWN deletes the dashboard

```text
@launchpad-dashboard Add a weekly Monday 08:00 schedule to "Quickstart · Store operations" with me as the only email
subscriber, run it once now, and tell me what each run will cost. Never add schedules to the three bundle dashboards.
```

### X-DASH-7 · The business user's view in Databricks One
- **Level:** Stretch
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-dashboard`, `launchpad-genie-agent`
- **Creates:** nothing (opens published assets in Databricks One)
- **Undo:** nothing to undo

```text
@launchpad-dashboard Show me how a business user would find Quickstart in Databricks One: which published dashboards and
the Lakeshore Analyst Genie Agent they'd see, how to open them, and three questions to ask there. Tell me what
permissions a colleague would need.
```
