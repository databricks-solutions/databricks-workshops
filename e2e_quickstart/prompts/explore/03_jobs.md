# 03 · Jobs: orchestration with Lakeflow Jobs

Five bundle jobs run the Quickstart: the deploy-time setup, the launch, the daily heartbeat, Warehouse Fit and the evening
cost guard. These prompts read their design, run parts of them, break and repair them, and build new jobs with
triggers, loops and branches, always as separate `launchpad-…` jobs so a redeploy never overwrites your work.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-JOBS-1 · Tour the daily job
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-jobs`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-jobs Explain the launchpad-02-daily job: draw its task graph in text, explain why the cost guard runs
with run_if ALL_DONE, why the six alerts wait for it, where failure emails are set, and summarize its last 5 runs
with durations.
```

### X-JOBS-2 · STANDARD vs performance-optimized serverless
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-jobs`, `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-jobs Compare task start-up times between the daily job (STANDARD serverless) and the setup and launch
jobs (performance-optimized) from their run history, and tell me when each mode is the right choice for cost and
for latency.
```

### X-JOBS-3 · Run only what you need
- **Level:** Build
- **Time:** 15 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-jobs`, `launchpad-alerts`
- **Creates:** one daily-job run with a subset of tasks
- **Undo:** nothing to undo

```text
@launchpad-jobs Re-run only the six alert tasks of the daily job as a task subset, wait for it, and show me each
alert's result. Then explain how much cheaper this was than a full daily run and when the + modifier would help.
```

### X-JOBS-4 · A report that runs when the data changes
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$0.50 per run (estimate)
- **Skills:** `launchpad-jobs`
- **Creates:** job `launchpad-revenue-report` (tagged, registered), a notebook in `/Users/<you>/e2e_quickstart`, table `x_revenue_report`
- **Undo:** delete the job; TEARDOWN deletes it, the folder and the schema

```text
@launchpad-jobs Create a job launchpad-revenue-report with a table update trigger on gold_daily_sales, starting
PAUSED. Its serverless notebook appends yesterday's revenue by channel to x_revenue_report. Register the job, run it
once by hand, show me the table, and ask me before unpausing the trigger.
```

### X-JOBS-5 · Fan out with a for each task
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$1 per run (estimate)
- **Skills:** `launchpad-jobs`
- **Creates:** job `launchpad-region-check` (tagged, registered), a notebook in `/Users/<you>/e2e_quickstart`, table `x_region_check`
- **Undo:** delete the job; TEARDOWN deletes it, the folder and the schema

```text
@launchpad-jobs Build a job launchpad-region-check with a for each task over the regions in gold_daily_sales
(concurrency 2). Each iteration writes that region's last-7-day revenue, orders and change vs the prior week to
x_region_check. Register it, run it once and show me the results and the iteration view.
```

### X-JOBS-6 · Branch on data quality with if/else
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$2 (estimate, including one dq_spike daily run)
- **Skills:** `launchpad-jobs`, `launchpad-alerts`
- **Creates:** job `launchpad-dq-gate` (tagged, registered), notebooks in `/Users/<you>/e2e_quickstart`, table `x_dq_incidents`
- **Undo:** delete the job; TEARDOWN deletes it, the folder and the schema

```text
@launchpad-jobs Build a job launchpad-dq-gate: a first task computes the share of rows the pipeline's expectations
dropped in the last 24 hours and sets it as a task value; an if/else condition task checks it against 1%; the true
branch writes an incident row to x_dq_incidents. Run it now (expect the false branch), then run the daily job with
scenario dq_spike and run the gate again to show the true branch.
```

### X-JOBS-7 · Genie Code as a weekly reviewer
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$1 per run plus Genie Code usage (estimate)
- **Skills:** `launchpad-jobs`, `launchpad-ops-brief`
- **Creates:** job `launchpad-weekly-review` (tagged, registered, schedule PAUSED)
- **Undo:** delete the job; TEARDOWN deletes it

```text
@launchpad-jobs Create a job launchpad-weekly-review with a paused weekly schedule and a placeholder notebook task,
register it, then walk me through adding a Genie Code task in the job editor whose prompt reviews the week's revenue,
alerts and spend using the launchpad-ops-brief skill and writes a summary to ops_daily_brief with source
genie_code_job_task. Run it once and open the Genie Code conversation it produced.
```
