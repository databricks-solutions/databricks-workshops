# 08 · Alerts: SQL Alerts V2

Six bundle alerts watch Launchpad: revenue drop, sentiment spike, data quality and spend at 50/80/100% of the spend limit.
The daily job evaluates them once a day, and scenarios let you make them fire on purpose. These prompts explain
them, fire them, investigate them with Genie Code, and add alerts of your own.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-ALERT-1 · How the six alerts work
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-alerts`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-alerts Explain each Launchpad alert: its query, threshold and current state, why their own schedules are
paused, and how the daily job evaluates all six with one warehouse wake-up.
```

### X-ALERT-2 · Fire the sentiment spike and explain it
- **Level:** Explore
- **Time:** 30 min
- **Cost:** ~$2 (estimate, one daily-job run)
- **Skills:** `launchpad-alerts`, `launchpad-jobs`
- **Creates:** one scenario day of data (a spike of negative tickets on the next day without data)
- **Undo:** nothing to undo (the next normal day continues as usual)

```text
@launchpad-alerts Run the daily job with scenario sentiment_spike, wait for it, confirm the Sentiment spike alert
triggered, then break the negative tickets of that day down by AI category and channel and tell me what a support
lead should do first.
```

### X-ALERT-3 · Fire the data quality alert and find the cause
- **Level:** Explore
- **Time:** 30 min
- **Cost:** ~$2 (estimate, one daily-job run)
- **Skills:** `launchpad-alerts`, `launchpad-pipeline`
- **Creates:** one scenario day of data (bad rows on the next day without data)
- **Undo:** nothing to undo

```text
@launchpad-alerts Run the daily job with scenario dq_spike, confirm the Data quality alert triggered, then use the
pipeline event log to find which expectation dropped the rows and how many, and show me 5 of the offending raw rows
from bronze.
```

### X-ALERT-4 · A churn-risk alert of your own
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-alerts`
- **Creates:** alert `Launchpad · Churn risk` in `/Users/<you>/e2e_quickstart` (paused, registered)
- **Undo:** delete the alert; TEARDOWN deletes it

```text
@launchpad-alerts Create a new alert "Launchpad · Churn risk" that triggers when more than 25% of customers in
gold_customer_360 are high churn risk. Test the query, create it paused, register it, evaluate it once and tell me
its state.
```

### X-ALERT-5 · Let Genie Code investigate the revenue drop (Beta)
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$2–3 plus Genie Code usage (estimate)
- **Skills:** `launchpad-alerts`, `launchpad-jobs`
- **Creates:** one scenario day of data; turns on Genie Code analysis for the Revenue drop alert
- **Undo:** turn the analysis option off again

```text
@launchpad-alerts Check that the Alertv2 Genie Analysis preview (Beta) is on, walk me through enabling "Run Genie Code
analysis on alert fire" for Launchpad · Revenue drop, run the daily job with scenario revenue_dip, and then help me
read Genie Code's explanation and check it against the data.
```

### X-ALERT-6 · An alert on a metric view
- **Level:** Stretch
- **Time:** 30 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-alerts`, `launchpad-sql`
- **Creates:** alert `Launchpad · Margin dip` in `/Users/<you>/e2e_quickstart` (paused, registered)
- **Undo:** delete the alert; TEARDOWN deletes it

```text
@launchpad-alerts Create "Launchpad · Margin dip": it triggers when yesterday's Margin % from mv_lakeshore_sales is
below 90% of its 28-day average. Write the query with MEASURE(), test it, create the alert paused, register it and
evaluate it once.
```

### X-ALERT-7 · An alert that drives a job
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-alerts`, `launchpad-jobs`
- **Creates:** job `launchpad-alert-flow` (tagged, registered), a notebook in `/Users/<you>/e2e_quickstart`
- **Undo:** delete the job; TEARDOWN deletes it and the folder

```text
@launchpad-alerts Build a job launchpad-alert-flow whose first task evaluates "Launchpad · Churn risk" (from X-ALERT-4)
as an alert task, followed by an if/else on the alert's result: when it triggered, a notebook writes the 20 highest-value
high-risk customers to x_churn_watchlist. Register the job and run it once.
```
