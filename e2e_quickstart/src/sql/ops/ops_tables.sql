-- Tables written by Genie Code tasks and skills (created empty by the launch so they can INSERT immediately).
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ops_daily_brief (
  brief_date DATE COMMENT 'Day the brief describes (normally yesterday, UTC)',
  generated_at TIMESTAMP,
  source STRING COMMENT 'genie_code_job_task | genie_code_chat | manual',
  headline STRING,
  pipeline_status STRING,
  revenue DOUBLE,
  revenue_7d_avg DOUBLE,
  revenue_change_pct DOUBLE,
  orders BIGINT,
  dq_dropped_rows BIGINT,
  negative_tickets BIGINT,
  spend_to_date_usd DOUBLE,
  budget_usd DOUBLE,
  anomalies STRING,
  brief_markdown STRING
) COMMENT 'Daily ops brief written by the Genie Code job task.';

-- Steady pace: the Genie Agent's morning briefing (src/notebooks/ops/genie_briefing.py; emailed by the
-- "Genie morning briefing" alert).
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.genie_briefings (
  briefing_date DATE COMMENT 'Local date of the briefing (in the schedule time zone).',
  briefed_at TIMESTAMP,
  position INT,
  question STRING,
  answer STRING,
  status STRING COMMENT 'answered | failed',
  generated_sql STRING,
  conversation_id STRING,
  message_id STRING
) COMMENT 'One row per Genie briefing question.'
