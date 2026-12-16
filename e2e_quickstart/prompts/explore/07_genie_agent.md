# 07 · Genie Agent: Launchpad · Lakeshore Analyst

The Lakeshore Analyst is a Genie Agent (formerly a Genie space) over Launchpad's gold tables and metric view, created
by the bundle. These prompts look at how it answers, measure it with benchmarks, teach it, call it from code, and try
the newer accuracy and multi-agent features.
Format and conventions: [../README.md](../README.md). Costs are estimates at list price.

### X-GENIE-1 · Five questions and their SQL
- **Level:** Explore
- **Time:** 15 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** conversations in the Genie Agent
- **Undo:** nothing to undo

```text
@launchpad-genie-agent Ask the Lakeshore Analyst five questions of increasing difficulty (from "revenue last week" to
a why-question about churn), and for each show me the SQL Genie wrote, the tables it chose, and whether you agree
with the answer after checking it yourself.
```

### X-GENIE-2 · Inside the agent's definition
- **Level:** Explore
- **Time:** 10 min
- **Cost:** ~$0 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** nothing
- **Undo:** nothing to undo

```text
@launchpad-genie-agent Summarize how the Lakeshore Analyst is set up: its tables, text instructions, sample questions,
example SQL and benchmarks, from src/genie/lakeshore_analyst.json and the live agent. Point out anything that differs
between the two.
```

### X-GENIE-3 · Benchmark it and fix one miss
- **Level:** Build
- **Time:** 30 min
- **Cost:** ~$2–3 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** a benchmark run and one improvement to the Genie Agent
- **Undo:** remove the added example; a redeploy that changes the repo's definition also resets it

```text
@launchpad-genie-agent Run the Lakeshore Analyst's benchmarks, show me which questions were rated Bad and why, fix the
one with the clearest cause using the smallest change the skill allows, and re-run that benchmark question.
```

### X-GENIE-4 · Teach it a business term
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** one text instruction and one example SQL in the Genie Agent
- **Undo:** remove them; a redeploy that changes the repo's definition also resets them

```text
@launchpad-genie-agent Teach the Lakeshore Analyst that a "loyal customer" means a gold or platinum loyalty tier
customer with at least 3 orders in the last 90 days. Test the SQL, add the definition and one example, then ask
"How many loyal customers do we have by region?" and compare with your SQL.
```

### X-GENIE-5 · Ask Genie from code
- **Level:** Build
- **Time:** 20 min
- **Cost:** ~$1 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** conversations in the Genie Agent
- **Undo:** nothing to undo

```text
@launchpad-genie-agent Use the Genie Conversation API from Python to ask the Lakeshore Analyst "Which categories had
the highest return rate last month?", poll until it answers, then print the generated SQL and the first rows of the
result. Explain how an app or another agent would use this.
```

### X-GENIE-6 · Inspect a hard answer (Public Preview)
- **Level:** Stretch
- **Time:** 20 min
- **Cost:** ~$1–2 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** conversations in the Genie Agent
- **Undo:** nothing to undo

```text
@launchpad-genie-agent Ask the Lakeshore Analyst a question that needs several joins, for example "Which region's
high churn-risk customers had the most negative tickets in the last 30 days?", then rerun it with Inspect (the
Genie Answer Inspection preview, Public Preview) and compare the two SQL queries and answers against your own.
```

### X-GENIE-7 · A support agent and a router (Beta)
- **Level:** Stretch
- **Time:** 45 min
- **Cost:** ~$2–3 (estimate)
- **Skills:** `launchpad-genie-agent`
- **Creates:** Genie Agents `Launchpad · Support Analyst` and `Launchpad · Lakeshore Router` in `/Users/<you>/e2e_quickstart` (registered)
- **Undo:** delete both; TEARDOWN deletes them

```text
@launchpad-genie-agent If the Genie Agent Subagents preview (Beta) is on, create a "Launchpad · Support Analyst"
Genie Agent over gold_ticket_insights and silver_tickets, and a "Launchpad · Lakeshore Router" that uses it and the
Lakeshore Analyst as subagents. Register both, ask the router one sales and one support question, and show which
subagent answered. If the preview is off, stop and tell me who can turn it on.
```
