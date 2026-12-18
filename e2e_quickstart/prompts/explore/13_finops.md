# 13 · FinOps: what it costs and who's spending

Launchpad tracks its own spend every day (`fin_usage_daily`, attributed by resource id and tags), projects the
month, and protects your spend limit with alerts and an automatic cost guard. These prompts answer cost questions with
data, measure the cost of single actions, and build chargeback views you could reuse for real workloads.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price; billing data lags a few
hours.

### X-FIN-1 · Where did the money go?
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-finops How much has the Launchpad demo spent so far, by module and by product, and which three resources
cost the most? Put it next to the plan in fin_budget_plan.
```

### X-FIN-2 · Burn rate and the 30-day projection
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-finops What's my average daily spend over the last 7 days, the projected 30-day total, and how far am I
from the 50/80/100% alerts and the 90% safe mode? Explain why the projection overstates things in the first week.
```

### X-FIN-3 · What's running right now?
- **Level:** Explore
- **Time:** 5 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-finops Is anything from Launchpad running and billing right now: the two warehouses, the app, the Lakebase
endpoint, any job runs or endpoints from the missions? Tell me what each costs per hour and what would stop it on
its own.
```

### X-FIN-4 · What did that one action cost?
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-finops`, `launchpad-jobs`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-finops Find the cost of the last daily job run and the last Warehouse Fit run from system.billing.usage
using their job run ids (this workspace only, joined to list prices), broken down by task where possible, and compare
with the estimates in docs/BUDGET.md.
```

### X-FIN-5 · A tag-based chargeback table
- **Level:** Build
- **Time:** 25 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** table `x_chargeback` in the Launchpad schema
- **Undo:** `DROP TABLE` it; TEARDOWN drops the schema

```text
@launchpad-finops Build x_chargeback: daily list-price spend for the last 14 days grouped by the launchpad_module tag
and product, from system.billing.usage for this workspace only. Show the result, and explain how a team would reuse
this pattern with their own cost-center tags.
```

### X-FIN-6 · Guardrails, explained with a dry run
- **Level:** Build
- **Time:** 15 min
- **Cost:** ~$0.50 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** a status row in `fin_guard_events`
- **Undo:** nothing to undo

```text
@launchpad-finops Run the cost guard in status mode and explain its output: the thresholds, what safe mode would do
at 90% (in order), what it never touches, and the last 10 guard events. Don't change any settings.
```

### X-FIN-7 · An account budget for the demo (account admin)
- **Level:** Stretch
- **Time:** 20 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-finops`
- **Creates:** an account-level budget filtered on the `launchpad` tag (not a workspace object)
- **Undo:** delete the budget in the account console; TEARDOWN doesn't remove account objects

```text
@launchpad-finops I'm an account admin. Walk me through creating an account budget for the Launchpad demo, filtered
on the launchpad tag, with email alerts at 50% and 100% of my Launchpad budget, and a Unity Gateway budget for Genie
Code. Explain how these differ from the demo's own alerts and why Block usage is approximate.
```

### X-FIN-8 · Steady pace: keep the platform running between sessions
- **Level:** Build
- **Time:** 10 min
- **Cost:** ~$25 a day while it's on (estimate; the always-on app and the hourly pulse's warehouse wake-ups)
- **Skills:** `launchpad-finops`
- **Creates:** nothing new: it turns on the pulse job's schedule, keeps the app on and starts the Genie briefing email
- **Undo:** `@launchpad-finops switch back to lean pace` (the cost guard also does it at 90% of the spend limit)

```text
@launchpad-finops Show my current pace and the 30-day estimate for steady pace with store hours 8 to 18 in
<my time zone>. Explain what steady pace runs (the app, store orders, the hourly pulse, the Genie morning briefing)
and what it costs per day. If I confirm, switch to steady pace and show the pulse job's new schedule.
```
