# Databricks notebook source
import sys

def _lp_files_root():
    try:
        v = dbutils.widgets.get("files_root")
        if v:
            return v
    except Exception:
        pass
    p = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    root = p.split("/src/notebooks/")[0]
    return root if root.startswith("/Workspace") else "/Workspace" + root

sys.path.insert(0, f"{_lp_files_root()}/src")
from launchpad.config import LaunchpadConfig
from launchpad import api, state, log
cfg = LaunchpadConfig.from_widgets(dbutils)
w = api.client()

# COMMAND ----------

# MAGIC %md
# MAGIC # Genie morning briefing (steady pace)
# MAGIC Asks the Lakeshore Analyst Genie Agent the questions in `src/genie/briefing.json` (one conversation, so it shows
# MAGIC up as one chat in the Genie Agent's history) and writes one row per answer to `genie_briefings`. The next task,
# MAGIC the alert "Genie morning briefing", emails them. The pulse's gate runs this once a day, at the first pulse at or
# MAGIC after the briefing hour. A question Genie can't answer is recorded as `failed`; the task fails only if every
# MAGIC question did (for example, the Genie Agent is missing).

# COMMAND ----------

import datetime as dt

from launchpad import briefing, pace

s = state.load(w, cfg.catalog, cfg.schema, cfg.demo_id)
space_id = (s.get("resources") or {}).get("genie_space_id")
if not space_id:
    raise RuntimeError("No Genie Agent id in the state file: run chapter 1 (bootstrap) again, or the launch job.")
rec = pace.get(s)
questions = briefing.load_questions(f"{_lp_files_root()}/src/genie/briefing.json")
log.banner(f"Genie briefing · {len(questions)} questions · Genie Agent {space_id}")

rows = briefing.run(w, space_id, questions)
for r in rows:
    (log.ok if r["status"] == "answered" else log.warn)(f"{r['position']}. {r['question']}\n   {r['answer']}")

# COMMAND ----------

spark.sql(f"""CREATE TABLE IF NOT EXISTS {cfg.table('genie_briefings')} (
  briefing_date DATE, briefed_at TIMESTAMP, position INT, question STRING, answer STRING, status STRING,
  generated_sql STRING, conversation_id STRING, message_id STRING)""")
now = dt.datetime.now(dt.timezone.utc)
local_day = pace.local_now(rec, now).date()
data = [(local_day, now.replace(tzinfo=None), int(r["position"]), r["question"], r["answer"], r["status"],
         r.get("sql") or "", r.get("conversation_id") or "", r.get("message_id") or "") for r in rows]
schema = ("briefing_date DATE, briefed_at TIMESTAMP, position INT, question STRING, answer STRING, status STRING, "
          "generated_sql STRING, conversation_id STRING, message_id STRING")
spark.createDataFrame(data, schema).write.mode("append").saveAsTable(cfg.table_plain("genie_briefings"))
answered = sum(1 for r in rows if r["status"] == "answered")
log.ok(f"{answered} of {len(rows)} answered · saved to {cfg.table_plain('genie_briefings')}")
if rows and rows[0].get("conversation_id"):
    log.info(f"continue in Genie: {w.config.host}/genie/rooms/{space_id}/chats/{rows[0]['conversation_id']}")
if not answered:
    raise RuntimeError("Genie answered none of the briefing questions (see the log above).")
dbutils.notebook.exit(f"{answered}/{len(rows)} answered")
