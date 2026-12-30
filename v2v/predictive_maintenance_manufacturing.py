# Databricks notebook source

# MAGIC %md
# MAGIC # Equipment Failure, Sensor Anomaly, Scrap & Downtime Prediction for Manufacturing
# MAGIC **For plant managers and reliability engineers:** score every asset's **failure risk** and every production run's **scrap risk**, catch **abnormal sensor readings** as they happen, **forecast downtime and maintenance cost**, and explain **what's driving the change**, all with **Databricks AI Functions in SQL**. There's no model registry, no serving endpoint and no data-science backlog. **MLflow** checks every prediction against a planted answer key. **Genie** and an **AI/BI dashboard** then put the answers in front of the plant.
# MAGIC
# MAGIC **Industry:** Manufacturing · Energy & Utilities · Aviation: any operation that runs critical rotating equipment and production lines
# MAGIC
# MAGIC Every morning meeting starts with the same questions: *Which assets will fail this month? Is anything acting up right now? Which runs today will scrap parts, and why did scrap go up? How much downtime should we plan for next quarter?* The data to answer them already exists in the historian, the MES, the quality system and the CMMS. It just sits in four different places.
# MAGIC This notebook brings it together in **Unity Catalog** and answers each question with one SQL call to an AI Function.
# MAGIC
# MAGIC | Section | Question | Databricks capability |
# MAGIC |---|---|---|
# MAGIC | **1 · Failure prediction** | Which equipment is most likely to fail in the next 30 days, and how many days does it have left? | `ai_predict_class` · `ai_predict_value` · **MLflow** hold-out precision / recall / F1 |
# MAGIC | **2 · Sensor anomalies** | Are any sensors showing abnormal readings right now? | `ai_detect_anomalies` ×3 (vibration, temperature with ambient as a covariate, oil particles) · **MLflow** detection rate |
# MAGIC | **3 · Scrap & quality** | Which upcoming runs are at risk of high scrap, and what's driving scrap up? | `ai_predict_class` · `ai_predict_value` · `ai_top_drivers` · **MLflow** hold-out accuracy |
# MAGIC | **4 · Downtime & cost** | How much unplanned downtime and maintenance cost next quarter, and why did downtime change? | `ai_forecast` ×2 · `ai_top_drivers` |
# MAGIC | **5 · Maintenance text** | What's hiding in technician notes, and what should we do next? | `ai_classify` · `ai_analyze_sentiment` · `ai_summarize` · `ai_gen` · **MLflow** `mlflow.genai.evaluate` |
# MAGIC | **6 · Wrap-up** | How do the plant and reliability teams use this every day? | **Genie** agent, one-page **AI/BI dashboard**, **lineage**, the **MLflow** trust layer |
# MAGIC | 💬 | After every section: **ask Genie** the same question in plain English, no SQL | **Genie** agent on Unity Catalog |
# MAGIC | 🛠 | After every section: a **Try it yourself** exercise and the tables built so far in **Unity Catalog**, plus a *Build more* list at the end | |
# MAGIC
# MAGIC ---
# MAGIC ### How to run
# MAGIC 1. Keep the default **Serverless** compute. Steps that use `ai_detect_anomalies`, `ai_forecast` or `ai_top_drivers` run on Databricks SQL, so the notebook sends their SQL to a **Serverless or Pro SQL warehouse** in your workspace (it finds one for you).
# MAGIC 2. A **workspace admin** enables these on the **Previews** page (profile menu → *Previews*): **Predictive AI Functions** (Beta: `ai_predict_class`, `ai_predict_value`, `ai_detect_anomalies`) and the **AI Functions** preview for `ai_gen`. `ai_forecast` v2 and `ai_top_drivers` are generally available (GA); some workspaces, such as those with the compliance security profile, also need **AI Forecast V2** turned on. **If any AI Function cell fails, check this first.**
# MAGIC 3. Run **S.0–S.3** and set the widgets (`catalog`, `schema`, …) to a location where you can create tables. Then either **Run all** (about 40 minutes), or, better for learning, run one section at a time. Each section ends with a **💬 Ask Genie** cell and a **🛠 Try it yourself** exercise.
# MAGIC 4. **Every section and cell is numbered** (S.1, 0.1, 1.1 …). Look for the number in each cell's title.
# MAGIC 5. **New to some of the code?** Ask **Genie Code** to explain any cell: click into it, open Genie Code and type `/explain` (or ask *"what does this cell do?"*).
# MAGIC
# MAGIC > ⚠️ **If an AI Function cell fails** (e.g. *function not found* / *not enabled*), a **workspace admin** needs to turn on the previews: profile menu → **Previews** → enable **Predictive AI Functions** and the **AI Functions** previews. Then re-run the failed cell. The `ai_detect_anomalies` and `ai_forecast` steps also fall back automatically, to a rolling-baseline detector and to `ai_forecast` version 1, so the rest of the notebook keeps running. Check the `method` / `model_version` column.
# MAGIC
# MAGIC > **No data? No problem.** Section 0 generates a realistic, fully synthetic plant: 200 assets across 5 sites, 18 months of 4-hourly telemetry, daily production runs, quality inspections and maintenance work orders. It also writes an answer key (`ground_truth`) with 80 planted failures, anomalies, scrap spikes and quality drifts, so MLflow can score every prediction. **Have your own data?** See *"Bring your own data"* (step 0.8).
# MAGIC
# MAGIC **Terms used in this notebook:** **RUL** = remaining useful life (days until failure) · **life used** = runtime hours since the last overhaul ÷ the OEM-rated hours · **scrap rate** = units scrapped ÷ units produced · **high scrap** = a run with scrap above 5% · **hold-out** = past rows whose outcome is hidden from the AI Function and used to check it · **precision** = share of the flagged items that were right · **recall** = share of the real events that were flagged · **AUC** = how well a score ranks positives above negatives (0.5 = random, 1 = perfect).
# MAGIC
# MAGIC *The company, sites, equipment makers, people and numbers are all fictitious.*

# COMMAND ----------

# MAGIC %md
# MAGIC ## S. Setup: choose where to write the demo tables
# MAGIC Four short setup steps. The **widgets** (the notebook's parameters) drive everything below.
# MAGIC
# MAGIC | Step | What it does |
# MAGIC |---|---|
# MAGIC | **S.0** | Installs MLflow 3, scikit-learn, Faker and the Databricks SDK in **one** `%pip` call and restarts Python |
# MAGIC | **S.1** | Creates the widgets |
# MAGIC | **S.2** | Selects the catalog and the `v2v_mfg_maintenance` schema (the bundle creates the schema) and turns the widget values into SQL session variables |
# MAGIC | **S.3** | Loads the Python helper functions used later (Unity Catalog links, SQL warehouse runner, Genie, MLflow, dashboard) |
# MAGIC
# MAGIC | Widget | Meaning | Default |
# MAGIC |---|---|---|
# MAGIC | `catalog` / `schema` | Where tables are created in **Unity Catalog**. The deployed bundle creates the schema in the `workspace` catalog. Change both widgets only to use a schema that you created | `workspace` / `v2v_mfg_maintenance` |
# MAGIC | `anomaly_threshold` | 0–1, passed to `ai_detect_anomalies`. Lower = more sensitive | `0.95` |
# MAGIC | `question` / `custom_question` | What to ask Genie in step 8.1 | starter questions |
# MAGIC
# MAGIC > 🧭 **Where are the widgets?** They show up once you run **S.1**, in one of two places depending on your layout:
# MAGIC > * **A bar across the top** of the notebook (the classic layout), or
# MAGIC > * **A panel on the left-hand side**: click the **Parameters** icon (the parameters symbol in the left sidebar) to open it.
# MAGIC >
# MAGIC > Same widgets either way. Use whichever you prefer.
# MAGIC
# MAGIC > 🔁 **Changed a widget?** Re-run **S.2 and S.3**, then the cells you want to refresh (or just **Run all**).

# COMMAND ----------

# DBTITLE 1,S.0 Install the libraries for the MLflow accuracy checks
# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.9" "scikit-learn>=1.5" faker "databricks-sdk>=0.70"

# COMMAND ----------

# DBTITLE 1,S.0b Restart Python so the new libraries load
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,S.1 Create the widgets (parameters)
# Widgets — they appear in the bar at the top of the notebook, or in the left-hand Parameters panel
GENIE_QUESTIONS = [
    "Which equipment is most likely to fail in the next 30 days?",
    "Which sensors are showing anomalies this week?",
    "What's driving the increase in scrap rate this month?",
    "How much unplanned downtime should we expect next quarter for turbines?",
    "What maintenance actions are recommended for high-risk equipment?",
    "Show me all critical equipment with failure probability above 80%",
]
dbutils.widgets.text("catalog", "workspace", "1. Catalog")
dbutils.widgets.text("schema", "v2v_mfg_maintenance", "2. Schema")
dbutils.widgets.dropdown("anomaly_threshold", "0.95", ["0.90", "0.95", "0.99"], "3. Anomaly sensitivity (lower = more alerts)")
dbutils.widgets.dropdown("question", GENIE_QUESTIONS[0], GENIE_QUESTIONS, "4. Ask Genie (any time)")
dbutils.widgets.text("custom_question", "", "5. ...or type your own Genie question")

# COMMAND ----------

# DBTITLE 1,S.2 Create the catalog and schema → session variables
# Changed a widget? Re-run this cell (S.2) and the helpers (S.3), then the cells you want to refresh.
cat = dbutils.widgets.get("catalog").strip() or "workspace"
sch = dbutils.widgets.get("schema").strip() or "v2v_mfg_maintenance"
if spark.sql(f"SHOW CATALOGS LIKE '{cat}'").count() == 0:   # an existing catalog is used as-is; only a missing one is created
    try:
        spark.sql(f"CREATE CATALOG `{cat}` COMMENT 'V2V workshop demos (synthetic data)'")
    except Exception as e:
        fallback = spark.sql("SELECT current_catalog()").first()[0]
        print(f"⚠️ Catalog '{cat}' doesn't exist and you can't create it — using the current catalog '{fallback}' instead.")
        cat = fallback
spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{cat}`.`{sch}` COMMENT 'Predictive maintenance & quality: failure, anomaly, scrap and downtime (synthetic data)'")
spark.sql(f"USE `{cat}`.`{sch}`")

num = lambda name, default: float(dbutils.widgets.get(name) or default)
spark.sql(f"DECLARE OR REPLACE VARIABLE anomaly_threshold DOUBLE DEFAULT {num('anomaly_threshold', 0.95)}")
display(spark.sql("""SELECT current_catalog() AS catalog, current_schema() AS schema, anomaly_threshold,
       current_date() AS today, add_months(current_date(), -12) AS first_snapshot"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ### S.3 Load the helper functions
# MAGIC Step S.3 **doesn't create any tables or change any data**. It only defines Python helpers that the rest of the notebook calls, which keeps later cells short and readable:
# MAGIC
# MAGIC | Helper | Used in | What it does |
# MAGIC |---|---|---|
# MAGIC | `WorkspaceClient()`, `CATALOG`, `SCHEMA` | everywhere | Connects to this workspace with **your** identity and remembers where the demo tables live (from S.2) |
# MAGIC | `pick_warehouse()` / `run_on_sql_warehouse()` | steps 2.1–2.3, 3.3, 4.1–4.3 | Finds a **Serverless or Pro SQL warehouse** and sends the `ai_detect_anomalies` / `ai_top_drivers` / `ai_forecast` SQL to it *exactly as written*, passing in your widget values |
# MAGIC | `uc_url()`, `button()`, `show_uc_cards()` | step 0.6 and the end of every section | Builds clickable **Unity Catalog** links and the table cards (layer · rows · sample · lineage) |
# MAGIC | `create_or_sync_genie()`, `ask_genie()`, `show_genie_answer()`, and `ask()` once the agent exists (step 0.7) | every 💬 Ask Genie step | Asks the **Genie agent** a question through the Genie API and shows the answer, the SQL Genie wrote and a *Continue in Genie* link |
# MAGIC | `experiment()`, `show_run()` | steps 1.5, 2.5, 3.5, 5.5 | Opens the notebook's **MLflow experiment**. It's created with **Unity Catalog trace storage** (traces land in UC tables you can query with SQL) and reused only if it's active. Also shows a link to each run |
# MAGIC | `eval_dataset()` | steps 1.5, 2.5, 3.5, 5.5 | Creates (or updates) a versioned **MLflow evaluation dataset stored in Unity Catalog**. It shows in the experiment's *Datasets* tab |
# MAGIC | `publish_dashboard()` | step 6.2 | Builds the one-page AI/BI dashboard with the Genie agent attached |
# MAGIC
# MAGIC When it finishes it prints the catalog / schema and the SQL warehouse it will use. **Re-run this cell whenever you change the `catalog` or `schema` widget** (after S.2).
# MAGIC
# MAGIC > 💡 **Don't fully understand a cell?** Ask **Genie Code** to explain it: click into the cell, open Genie Code and type `/explain`, or just ask *"what does this cell do?"* in plain English.

# COMMAND ----------

# DBTITLE 1,S.3 Helper functions — Unity Catalog links, SQL warehouse runner, Genie, MLflow, dashboard
import json, time, uuid, html, re
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
CATALOG, SCHEMA = spark.sql("SELECT current_catalog(), current_schema()").first()
HOST = w.config.host.rstrip("/")
try:
    ORG = f"?o={w.get_workspace_id()}"
except Exception:
    ORG = ""
NB_PATH = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
NB_FOLDER = NB_PATH.rsplit("/", 1)[0]
fq = lambda t: f"{CATALOG}.{SCHEMA}.{t}"
_q = lambda s: str(s).replace("'", "''")

def _api(method, path, body=None, query=None):
    return w.api_client.do(method, path, body=body, query=query)

# ---------------------------------------------------------------- SQL warehouse (ai_forecast / ai_detect_anomalies / Genie)
def pick_warehouse():
    # Serverless or Pro SQL warehouses only (skip Classic and real-time / special-purpose warehouses)
    whs = [x for x in w.warehouses.list() if str(x.warehouse_type).endswith("PRO")]
    if not whs:
        raise Exception("Create a Serverless or Pro SQL warehouse — ai_forecast, ai_detect_anomalies and Genie run on Databricks SQL.")
    whs.sort(key=lambda x: ("RUNNING" not in str(x.state), not x.enable_serverless_compute))
    return whs[0]
WAREHOUSE = pick_warehouse()

def run_on_sql_warehouse(statement, **variables):
    """Runs the SQL exactly as written on the SQL warehouse. Keyword args become SQL variables: name=(type, value or SQL expression)."""
    decl = "".join(f"  DECLARE {k} {t} DEFAULT {v};\n" for k, (t, v) in variables.items())
    wrapped = f"BEGIN\n{decl}{statement.strip()}\nEND" if decl else statement.strip()
    r = w.statement_execution.execute_statement(statement=wrapped, warehouse_id=WAREHOUSE.id, catalog=CATALOG, schema=SCHEMA, wait_timeout="50s")
    while r.status.state.value in ("PENDING", "RUNNING"):
        time.sleep(5)
        r = w.statement_execution.get_statement(r.statement_id)
    if r.status.state.value != "SUCCEEDED":
        raise Exception(f"SQL warehouse '{WAREHOUSE.name}': {r.status.error.message if r.status.error else r.status.state}")
    print(f"✓ Ran on SQL warehouse '{WAREHOUSE.name}'")

# ---------------------------------------------------------------- Unity Catalog links and cards
def uc_url(*parts, tab=None):
    q = ORG + ((("&" if ORG else "?") + f"activeTab={tab}") if tab else "")
    return f"{HOST}/explore/data/" + "/".join(parts) + q

def volume_url(name):
    return f"{HOST}/explore/data/volumes/{CATALOG}/{SCHEMA}/{name}{ORG}"

FONT = "font-family:DM Sans,Helvetica,Arial,sans-serif"
def button(label, url, color="#FF3621"):
    return (f'<a href="{url}" target="_blank" style="display:inline-block;margin:4px 8px 4px 0;padding:8px 14px;'
            f'background:{color};color:white;border-radius:6px;text-decoration:none;font-weight:600;{FONT};font-size:13px">'
            f'{html.escape(label)} ↗</a>')

ROLE_COLOR = {}
def existing_tables():
    return {r.tableName for r in spark.sql(f"SHOW TABLES IN `{CATALOG}`.`{SCHEMA}`").collect() if not r.isTemporary}

def show_uc_cards(roles=None, title=None, volume=None):
    have, cards = existing_tables(), []
    if volume:
        n = len(dbutils.fs.ls(f"/Volumes/{CATALOG}/{SCHEMA}/{volume}"))
        cards.append(f"""<div style="border:1px solid #e0e0e0;border-radius:10px;padding:12px 14px;width:280px;{FONT}">
          <div style="font-size:11px;font-weight:700;color:#FF3621;text-transform:uppercase;letter-spacing:.04em">Volume · unstructured files</div>
          <div style="font-size:15px;font-weight:700;margin:4px 0"><a href="{volume_url(volume)}" target="_blank" style="color:#1B3139">{volume}</a></div>
          <div style="font-size:12px;color:#555;min-height:32px">{n:,} files governed like a table</div>
          <div style="font-size:12px;margin-top:6px"><a href="{volume_url(volume)}" target="_blank">browse &amp; preview the files</a></div></div>""")
    for t, (role, desc, _) in TABLE_INFO.items():
        if t not in have or (roles and role not in roles):
            continue
        if spark.table(f"`{CATALOG}`.`{SCHEMA}`.`{t}`").columns == ["placeholder"]:
            continue   # an empty Genie placeholder that a later step fills in
        n = spark.sql(f"SELECT count(*) FROM `{CATALOG}`.`{SCHEMA}`.`{t}`").first()[0]
        cards.append(f"""<div style="border:1px solid #e0e0e0;border-radius:10px;padding:12px 14px;width:280px;{FONT}">
          <div style="font-size:11px;font-weight:700;color:{ROLE_COLOR.get(role, '#FF3621')};text-transform:uppercase;letter-spacing:.04em">{role}</div>
          <div style="font-size:15px;font-weight:700;margin:4px 0"><a href="{uc_url(CATALOG, SCHEMA, t)}" target="_blank" style="color:#1B3139">{t}</a></div>
          <div style="font-size:12px;color:#555;min-height:32px">{desc}</div>
          <div style="font-size:12px;margin-top:6px">{n:,} rows · <a href="{uc_url(CATALOG, SCHEMA, t, tab='sample')}" target="_blank">sample</a> ·
          <a href="{uc_url(CATALOG, SCHEMA, t, tab='lineage')}" target="_blank">lineage</a></div></div>""")
    displayHTML(f"""<div style="{FONT}">{f'<div style="font-size:16px;font-weight:700;margin-bottom:6px">{title}</div>' if title else ''}
      {button(f"Open {CATALOG}.{SCHEMA} in Unity Catalog", uc_url(CATALOG, SCHEMA), "#1B3139")}
      <div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:10px">{''.join(cards)}</div></div>""")

def describe_tables():
    """(Re)applies business descriptions — CREATE OR REPLACE resets them, and Genie relies on them."""
    have = existing_tables()
    for t, (role, desc, _) in TABLE_INFO.items():
        if t not in have:
            continue
        if spark.table(fq(t)).columns == ["placeholder"]:
            continue   # Genie placeholder — keeps its 'populated by a later step' comment
        try:
            spark.sql(f"COMMENT ON TABLE {fq(t)} IS '{_q(desc)}'")
        except Exception:
            continue   # e.g. a table managed by an AI Function task
        cols = None
        for (tt, col), cc in globals().get("COLUMN_COMMENTS", {}).items():
            if tt != t:
                continue
            cols = cols or [r.col_name for r in spark.sql(f"SHOW COLUMNS IN {fq(t)}").collect()]   # SQL, so VARIANT columns are fine
            if col in cols:
                spark.sql(f"ALTER TABLE {fq(t)} ALTER COLUMN `{col}` COMMENT '{_q(cc)}'")

# ---------------------------------------------------------------- Genie
def md_to_html(t):
    t = html.escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    out, in_list = [], False
    for line in t.splitlines():
        if re.match(r"^\s*[-*] ", line):
            if not in_list: out.append("<ul style='margin:4px 0 4px 18px;padding:0'>"); in_list = True
            out.append("<li>" + re.sub(r"^\s*[-*] ", "", line) + "</li>")
        else:
            if in_list: out.append("</ul>"); in_list = False
            out.append(line + "<br>")
    if in_list: out.append("</ul>")
    return "".join(out)

hexid = lambda: uuid.uuid4().hex
def genie_space(tables, functions):
    return {
        "version": 2,
        "config": {"sample_questions": sorted([{"id": hexid(), "question": [x]} for x in GENIE_QUESTIONS], key=lambda x: x["id"])},
        "data_sources": {"tables": [{"identifier": fq(t)} for t in sorted(tables)]},
        "instructions": {
            "text_instructions": [{"id": hexid(), "content": [GENIE_INSTRUCTIONS]}],
            "example_question_sqls": sorted([{"id": hexid(), "question": [q], "sql": [s]} for q, s in GENIE_EXAMPLES], key=lambda x: x["id"]),
            **({"sql_functions": sorted([{"id": hexid(), "identifier": fq(f)} for f in functions], key=lambda x: (x["id"], x["identifier"]))} if functions else {}),
        },
    }

def _genie_wanted():
    have = existing_tables()
    tables = sorted(t for t, (_, _, g) in TABLE_INFO.items() if g and t in have)
    funcs = [f for f in globals().get("GENIE_FUNCTIONS", [])
             if spark.sql(f"SHOW USER FUNCTIONS IN `{CATALOG}`.`{SCHEMA}` LIKE '{f}'").count() > 0]
    return tables, funcs

def create_or_sync_genie():
    """Creates (or reuses) the Genie agent and adds tables / functions that later steps have built."""
    global GENIE_SPACE_ID, GENIE_URL
    describe_tables()
    tables, funcs = _genie_wanted()
    existing = next((s for s in _api("GET", "/api/2.0/genie/spaces").get("spaces", []) if s.get("title") == GENIE_TITLE), None)
    if existing:
        GENIE_SPACE_ID = existing["space_id"]
        g = _api("GET", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}", query={"include_serialized_space": "true"})
        cur = json.loads(g["serialized_space"])
        have_t = sorted(x["identifier"] for x in cur["data_sources"].get("tables", []))
        have_f = sorted(x["identifier"] for x in cur.get("instructions", {}).get("sql_functions", []))
        have_i = [x["content"][0] for x in cur.get("instructions", {}).get("text_instructions", [])]
        have_q = sorted(x["question"][0] for x in cur.get("instructions", {}).get("example_question_sqls", []))
        if (have_t != [fq(t) for t in tables] or have_f != sorted(fq(f) for f in funcs) or have_i != [GENIE_INSTRUCTIONS]
                or have_q != sorted(q for q, _ in GENIE_EXAMPLES)):
            _api("PATCH", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}", body={"serialized_space": json.dumps(genie_space(tables, funcs))})
    else:
        GENIE_SPACE_ID = _api("POST", "/api/2.0/genie/spaces", body={
            "title": GENIE_TITLE, "description": GENIE_INSTRUCTIONS.splitlines()[0], "warehouse_id": WAREHOUSE.id,
            "parent_path": f"/Workspace/Users/{w.current_user.me().user_name}",
            "serialized_space": json.dumps(genie_space(tables, funcs))})["space_id"]
        print(f"Created Genie agent '{GENIE_TITLE}'")
    GENIE_URL = f"{HOST}/genie/rooms/{GENIE_SPACE_ID}{ORG}"

def ask_genie(question, timeout_s=300):
    """Asks the Genie agent a question and returns answer text, generated SQL, result DataFrame and chat link."""
    t0 = time.time()
    m = _api("POST", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/start-conversation", body={"content": question})
    conv, mid = m["conversation_id"], m["message_id"]
    while True:
        msg = _api("GET", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{conv}/messages/{mid}")
        if msg.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED") or time.time() - t0 > timeout_s:
            break
        time.sleep(3)
    res = {"question": question, "texts": [], "sql": "", "df": None, "followups": [], "status": msg.get("status"),
           "seconds": round(time.time() - t0), "url": f"{HOST}/genie/rooms/{GENIE_SPACE_ID}/chats/{conv}{ORG}"}
    for a in msg.get("attachments", []) or []:
        if a.get("text"):
            res["texts"].append(a["text"].get("content", ""))
        if a.get("query"):
            q = a["query"]
            if q.get("description"):
                res["texts"].append(q["description"])
            res["sql"] = q.get("query", "")
            try:
                r = _api("GET", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{conv}/messages/{mid}/attachments/{a['attachment_id']}/query-result")
                sr = r.get("statement_response", {})
                cols = [c["name"] for c in sr.get("manifest", {}).get("schema", {}).get("columns", [])]
                rows = sr.get("result", {}).get("data_array", []) or []
                if cols and rows:
                    res["df"] = spark.createDataFrame(rows, schema=", ".join(f"`{c}` string" for c in cols))
            except Exception as e:
                res["texts"].append(f"(Could not fetch the result table: {e})")
        if a.get("suggested_questions"):
            res["followups"] += a["suggested_questions"].get("questions", [])
    if msg.get("status") == "FAILED" and not res["texts"]:
        res["texts"].append(str(msg.get("error", "Genie could not answer this question.")))
    return res

def show_genie_answer(res, before=None):
    """Renders a Genie answer. `before` = (step label, lines of hand-written SQL it replaces)."""
    sql = res["sql"] or ""
    sql_lines = len([l for l in sql.splitlines() if l.strip()])
    tables = sorted(set(re.findall(r"\b" + re.escape(SCHEMA) + r"\.`?(\w+)", sql))) if sql else []
    answer = md_to_html("\n".join(res["texts"])) or ("Genie ran the query below — its result is in the table under this card."
                                                      if res["sql"] else "Genie is still working on this one — open it in Genie to see the answer.")
    compare = ""
    if before:
        compare = f"""<div style="display:flex;gap:12px;margin:10px 0 12px">
          <div style="flex:1;background:#F9F7F4;border-radius:8px;padding:10px 12px">
            <div style="font-size:11px;font-weight:700;color:#5A6F77;text-transform:uppercase">Without Genie</div>
            <div style="font-size:14px;margin-top:4px">{html.escape(before[0])} needed <b>{before[1]} lines of hand-written code</b> — written and maintained by an analyst.</div></div>
          <div style="flex:1;background:#FFF1EE;border-radius:8px;padding:10px 12px">
            <div style="font-size:11px;font-weight:700;color:#FF3621;text-transform:uppercase">With Genie</div>
            <div style="font-size:14px;margin-top:4px">One plain-English question. Genie wrote <b>{sql_lines} line{"s" if sql_lines != 1 else ""} of SQL</b>{f" across {len(tables)} governed table" + ("s" if len(tables) != 1 else "") if tables else ""} in <b>{res['seconds']} seconds</b>.</div></div></div>"""
    sql_html = (f'<details style="margin-top:8px"><summary style="cursor:pointer;color:#1B3139;font-weight:600">Show the SQL Genie wrote</summary>'
                f'<pre style="background:#f6f6f6;padding:10px;border-radius:6px;white-space:pre-wrap;font-size:12px">{html.escape(sql)}</pre></details>') if sql else ""
    fu = ("<div style='margin-top:10px;font-size:12px;color:#555'><b>Try next:</b> " + " · ".join(html.escape(f) for f in res["followups"][:3]) + "</div>") if res["followups"] else ""
    displayHTML(f"""<div style="{FONT};border:1px solid #e0e0e0;border-left:5px solid #FF3621;border-radius:10px;padding:16px;max-width:1100px">
      <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.04em">Business user asks Genie</div>
      <div style="font-size:18px;font-weight:700;margin:2px 0 4px">“{html.escape(res['question'])}”</div>
      {compare}
      <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.04em">Genie answers</div>
      <div style="font-size:14px;margin-top:4px;line-height:1.45">{answer}</div>
      {sql_html}{fu}
      <div style="margin-top:12px">{button("Continue this conversation in Genie", res["url"])}{button("Open the Genie agent", GENIE_URL, "#1B3139")}</div></div>""")
    if res["df"] is not None:
        display(res["df"])

def ask(question, before=None):
    """Ask the Genie agent a question in plain English and show the answer here."""
    create_or_sync_genie()
    show_genie_answer(ask_genie(question), before=before)

# ---------------------------------------------------------------- MLflow — the trust layer (AI agent & ML demo blueprint patterns)
import os
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = WAREHOUSE.id    # MLflow reads the UC trace tables through this warehouse

def experiment():
    """Opens this notebook's MLflow experiment. A new one is created with Unity Catalog trace storage (traces become UC tables
    you can query with SQL); an existing, active one is used as-is."""
    from mlflow.entities.trace_location import UnityCatalog
    mlflow.set_registry_uri("databricks-uc")
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp and exp.lifecycle_stage == "active":
        return mlflow.set_experiment(experiment_id=exp.experiment_id)
    if exp:
        raise Exception(f"An experiment named '{EXPERIMENT_NAME}' is in the trash — restore it in the Experiments UI or change EXPERIMENT_NAME in S.3.")
    return mlflow.set_experiment(experiment_name=EXPERIMENT_NAME, trace_location=UnityCatalog(catalog_name=CATALOG, schema_name=SCHEMA))

def show_run(run, label):
    url = f"{HOST}/ml/experiments/{run.info.experiment_id}/runs/{run.info.run_id}{ORG}"
    displayHTML(f'<div style="{FONT};font-size:13px">MLflow · {html.escape(label)}: <b>{html.escape(run.info.run_name)}</b> '
                f'{button("Open the run", url, "#1B3139")}</div>')

def eval_dataset(name, records):
    """A versioned MLflow evaluation dataset stored in Unity Catalog (shows in the experiment's Datasets tab).
    merge_records de-duplicates by inputs, so re-running only updates expectations."""
    from mlflow.genai.datasets import create_dataset, get_dataset
    experiment()
    try:
        ds = get_dataset(name=fq(name))
    except Exception:
        ds = create_dataset(name=fq(name))
    ds.merge_records(records)
    return ds

def set_alias(model_name, alias, version):
    mlflow.MlflowClient(registry_uri="databricks-uc").set_registered_model_alias(model_name, alias, str(version))

# ---------------------------------------------------------------- Lakeflow Jobs with AI Function tasks
def show_task(task, ui_name, what):
    """Renders an AI Function task definition: what it does, its input and output, and the full JSON the Jobs API receives."""
    a = task["ai_function_task"]
    src = a["volume"]["volume_path"] if "volume" in a else f"{a['delta_table']['table_name']} · column {a['delta_table']['input_column']}"
    out = f"{a['output']['catalog']}.{a['output']['schema']}.{a['output']['table']}"
    displayHTML(f"""<div style="{FONT};border:1px solid #e0e0e0;border-left:5px solid #1B3139;border-radius:10px;padding:10px 14px;margin:6px 0;max-width:1100px">
      <div style="font-size:11px;font-weight:700;color:#5A6F77;text-transform:uppercase;letter-spacing:.04em">AI Function task · {ui_name}</div>
      <div style="font-size:15px;font-weight:700;margin:2px 0">{task['task_key']}</div><div style="font-size:13px">{html.escape(what)}</div>
      <div style="font-size:12px;color:#555;margin-top:4px"><b>Input</b> {html.escape(src)} &nbsp;→&nbsp; <b>Output</b> {out}</div>
      <details style="margin-top:6px"><summary style="cursor:pointer;font-size:12px;font-weight:600">Show the task JSON</summary>
      <pre style="background:#f6f6f6;padding:8px;border-radius:6px;white-space:pre-wrap;font-size:11px">{html.escape(json.dumps(task, indent=2))}</pre></details></div>""")

def create_or_update_job(settings):
    global JOB_URL
    jobs = _api("GET", "/api/2.2/jobs/list", query={"name": settings["name"]}).get("jobs", [])
    if jobs:
        job_id = jobs[0]["job_id"]
        _api("POST", "/api/2.2/jobs/reset", body={"job_id": job_id, "new_settings": settings})
    else:
        job_id = _api("POST", "/api/2.2/jobs/create", body=settings)["job_id"]
    JOB_URL = f"{HOST}/jobs/{job_id}{ORG}"
    return job_id

def start_job_run(job_id):
    run_id = _api("POST", "/api/2.2/jobs/run-now", body={"job_id": job_id})["run_id"]
    return _api("GET", "/api/2.2/jobs/runs/get", query={"run_id": run_id})

def wait_for_run(run_id, label):
    """Waits for a job run and shows every task's result and duration."""
    t0, last = time.time(), ""
    while True:
        r = _api("GET", "/api/2.2/jobs/runs/get", query={"run_id": run_id})
        if r["state"]["life_cycle_state"] in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            break
        running = ", ".join(t["task_key"] for t in r.get("tasks", []) if t.get("state", {}).get("life_cycle_state") == "RUNNING") or r["state"]["life_cycle_state"].lower()
        if running != last:
            print(f"{round((time.time() - t0) / 60, 1):>5} min  running: {running}")
            last = running
        time.sleep(20)
    tasks_html = "".join(
        f"<tr><td style='padding:2px 10px'>{t['task_key']}</td><td style='padding:2px 10px'>{t['state'].get('result_state', '')}</td>"
        f"<td style='padding:2px 10px' align=right>{round((t.get('end_time', 0) - t.get('start_time', 0)) / 60000, 1)} min</td></tr>"
        for t in sorted(r.get("tasks", []), key=lambda t: t.get("start_time", 0)))
    displayHTML(f"""<div style="{FONT};font-size:14px">Run <b>{label}</b> finished: <b>{r['state'].get('result_state')}</b>
      ({round((r.get('end_time', 0) - r.get('start_time', 0)) / 60000, 1)} minutes in total)
      <table style="font-size:12px;margin:6px 0">{tasks_html}</table>{button("Open the job run (see the graph)", r["run_page_url"])}</div>""")
    assert r["state"].get("result_state") == "SUCCESS", f"Job run did not succeed — open {r['run_page_url']} and use Repair run"
    return r

def run_job(job_id, label):
    return wait_for_run(start_job_run(job_id)["run_id"], label)

# ---------------------------------------------------------------- AI/BI dashboard
_wid = lambda: uuid.uuid4().hex[:8]
def _pos(x, y, wd, h):
    return {"x": x, "y": y, "width": wd, "height": h}
def text_widget(md, x, y, wd, h):
    return {"widget": {"name": _wid(), "multilineTextboxSpec": {"lines": [md]}}, "position": _pos(x, y, wd, h)}
def counter_widget(ds, col, title, x, y, wd, h=3):
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": True,
            "fields": [{"name": col, "expression": f"`{col}`"}]}}],
            "spec": {"version": 2, "widgetType": "counter", "encodings": {"value": {"fieldName": col, "displayName": title}},
                     "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def table_widget(ds, cols, title, x, y, wd, h):
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": True,
            "fields": [{"name": c, "expression": f"`{c}`"} for c in cols]}}],
            "spec": {"version": 2, "widgetType": "table", "encodings": {"columns": [{"fieldName": c, "displayName": c.replace("_", " ")} for c in cols]},
                     "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def _chart(kind, ds, xcol, ycol, color, title, x, y, wd, h, xscale, horizontal=False):
    fields = [{"name": xcol, "expression": f"`{xcol}`"}, {"name": f"sum({ycol})", "expression": f"SUM(`{ycol}`)"}]
    if color:
        fields.append({"name": color, "expression": f"`{color}`"})
    cat_enc = {"fieldName": xcol, "scale": {"type": xscale}, "displayName": xcol.replace("_", " ")}
    val_enc = {"fieldName": f"sum({ycol})", "scale": {"type": "quantitative"}, "displayName": ycol.replace("_", " ")}
    enc = {"x": val_enc, "y": cat_enc} if horizontal else {"x": cat_enc, "y": val_enc}
    if color:
        enc["color"] = {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color.replace("_", " ")}
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": False, "fields": fields}}],
            "spec": {"version": 3, "widgetType": kind, "encodings": enc, "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def bar_widget(ds, xcol, ycol, color, title, x, y, wd, h, horizontal=False):
    return _chart("bar", ds, xcol, ycol, color, title, x, y, wd, h, "categorical", horizontal)
def line_widget(ds, xcol, ycol, color, title, x, y, wd, h):
    return _chart("line", ds, xcol, ycol, color, title, x, y, wd, h, "temporal")

def publish_dashboard(name, datasets, widgets):
    """Creates (or updates) a one-page AI/BI dashboard with the Genie agent attached, publishes it and returns its URL."""
    spec = {"datasets": [{"name": k, "displayName": k, "queryLines": [v]} for k, v in datasets.items()],
            "pages": [{"name": "main", "displayName": name, "pageType": "PAGE_TYPE_CANVAS", "layout": widgets}],
            "uiSettings": {"genieSpace": {"isEnabled": True, "overrideId": GENIE_SPACE_ID, "enablementMode": "ENABLED"}}}
    body = {"display_name": name, "warehouse_id": WAREHOUSE.id, "serialized_dashboard": json.dumps(spec)}
    found = [d for d in _api("GET", "/api/2.0/lakeview/dashboards", query={"page_size": 200}).get("dashboards", [])
             if d.get("display_name") == name and d.get("lifecycle_state") != "TRASHED"]
    if found:
        did = found[0]["dashboard_id"]
        _api("PATCH", f"/api/2.0/lakeview/dashboards/{did}", body=body)
    else:
        did = _api("POST", "/api/2.0/lakeview/dashboards", body=dict(body, parent_path=NB_FOLDER))["dashboard_id"]
    _api("POST", f"/api/2.0/lakeview/dashboards/{did}/published", body={"embed_credentials": True, "warehouse_id": WAREHOUSE.id})
    return f"{HOST}/dashboardsv3/{did}/published{ORG}"
DASHBOARD_NAME = f"Plant reliability & quality — failure, anomalies, scrap, downtime ({SCHEMA})"
EXPERIMENT_NAME = f"{NB_FOLDER}/Predictive maintenance — AI Functions accuracy ({SCHEMA})"

# table -> (layer shown on the card, description, include in the Genie agent?)
TABLE_INFO = {
    "equipment": ("Bronze · source", "Equipment master: 200 assets, type, OEM, site, line, OEM-rated hours, criticality", True),
    "sensor_readings": ("Bronze · source", "Historian: 4-hourly vibration, temperature, pressure, current, rpm, oil particles, runtime hours", False),
    "production_runs": ("Bronze · source", "MES: one run per machine per day (completed runs and the next 7 days scheduled)", True),
    "maintenance_logs": ("Bronze · source", "CMMS work orders: preventive, corrective, emergency, inspection, with technician notes", False),
    "inspection_results": ("Bronze · source", "Quality system: dimensions, surface finish and hardness vs spec per run", False),
    "ground_truth": ("Answer key", "Planted failures, anomalies, scrap spikes and quality drifts, plus each work order's true category", False),
    "equipment_features": ("Silver", "Monthly snapshots per asset: 30-day sensor stats, maintenance history, life used and the 30-day failure label", False),
    "equipment_features_with_rul": ("Silver", "The same snapshots with days_to_failure (the RUL target)", False),
    "failure_predictions": ("ai_predict_class", "FAIL / OK in the next 30 days with confidence, for the hold-out and today's snapshot", False),
    "rul_predictions": ("ai_predict_value", "Predicted days to failure for the hold-out and today's snapshot", False),
    "gold_failure_risk": ("Gold", "Today: every asset's 30-day failure probability, predicted days to failure and key sensor stats", True),
    "vibration_anomalies": ("ai_detect_anomalies", "Last 7 days of vibration readings scored against 12 months of history", False),
    "temperature_anomalies": ("ai_detect_anomalies", "Last 7 days of temperature readings, with site ambient temperature as a covariate", False),
    "oil_anomalies": ("ai_detect_anomalies", "Last 7 days of oil particle counts", False),
    "gold_sensor_anomalies": ("Gold", "Every anomalous reading in the last 7 days: asset, metric, observed vs expected and bounds", True),
    "production_features": ("Silver", "Per run: machine, SKU, lot, operator, shift, conditions, trailing sensor / scrap / inspection stats, high_scrap label", False),
    "scrap_predictions": ("ai_predict_class", "High-scrap prediction and confidence for the hold-out and the scheduled runs", False),
    "scrap_rate_predictions": ("ai_predict_value", "Predicted scrap rate for the hold-out and the scheduled runs", False),
    "scrap_drivers": ("ai_top_drivers", "What drives the scrap-rate change: last 30 days vs the 30 days before", True),
    "gold_scrap_risk": ("Gold", "Scheduled runs (next 7 days) with scrap risk, probability and predicted scrap rate", True),
    "downtime_forecast": ("ai_forecast", "Unplanned downtime hours by equipment type: next 3 months with 90% intervals", True),
    "cost_forecast": ("ai_forecast", "Maintenance cost (parts + labor) by site: next 3 months with 90% intervals", True),
    "downtime_drivers": ("ai_top_drivers", "What drives the unplanned-downtime change: last 90 days vs the 90 days before", True),
    "wo_classified": ("ai_classify", "Every work order with its failure category from the technician notes", True),
    "wo_sentiment": ("ai_analyze_sentiment", "Technician-note sentiment per work order", True),
    "shift_equipment_summary": ("Silver", "Yesterday's shift per machine: sensor averages, scrap rate, latest technician note", False),
    "shift_health_briefs": ("ai_summarize", "Shift-end equipment health brief per machine (yesterday)", False),
    "maintenance_recommendations": ("ai_gen", "Recommended maintenance actions for the highest-risk assets", True),
}
ROLE_COLOR.update({"Bronze · source": "#5A6F77", "Silver": "#2272B4", "Gold": "#00A972", "Answer key": "#98102A"})
print(f"Writing to {CATALOG}.{SCHEMA} · SQL warehouse for ai_detect_anomalies / ai_forecast / ai_top_drivers / Genie: '{WAREHOUSE.name}'")
displayHTML(button(f"Open {CATALOG}.{SCHEMA} in Unity Catalog", uc_url(CATALOG, SCHEMA), "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Generate synthetic data *(skip 0.1–0.4 if you bring your own)*
# MAGIC
# MAGIC **Ironwood Industrial** (fictitious) runs **5 plants** (*Site A–E*) that machine pump housings, shafts, valve bodies and flanges, and press panels and braces. The plants are kept running by turbines, compressors, conveyors and pumps. Step 0.1 writes 18 months of what its plant systems record:
# MAGIC
# MAGIC | Source system | Table | What's in it |
# MAGIC |---|---|---|
# MAGIC | **Asset register** | `equipment` | 200 assets of 6 types (CNC machine, press, turbine, compressor, conveyor, pump): OEM, install date, site, line, OEM-rated hours between overhauls, criticality |
# MAGIC | **Historian** | `sensor_readings` | A reading **every 4 hours** for 18 months (about 3,300 per asset): vibration, temperature, pressure, motor current, rpm, oil particles, runtime hours. Timestamps are unique per asset and well under `ai_detect_anomalies`' 8,192-rows-per-series limit |
# MAGIC | **MES** | `production_runs` | One run per CNC machine / press per day (shift, operator, SKU, raw-material lot, units, scrap, cycle and setup time, shop-floor temperature and humidity), **plus the next 7 days scheduled** |
# MAGIC | **Quality** | `inspection_results` | Per run: two dimensions, surface finish and hardness against spec and tolerance → PASS / FAIL |
# MAGIC | **CMMS** | `maintenance_logs` | Preventive, inspection, corrective and emergency work orders with downtime, parts cost, labor hours and **technician notes**. `ai_gen` writes the notes for the breakdowns in step 0.2, some detailed and some terse |
# MAGIC
# MAGIC **Planted events, all recorded in `ground_truth`** (80 in total):
# MAGIC * **30 gradual failures**: vibration rises, temperature drifts and oil particles climb for 4–8 weeks before the failure. **20 already happened** (with a work order). **10 are about to happen**: those assets are degrading right now and will fail in the next 3–18 days, with no work order yet. Section 1 has to find them.
# MAGIC * **20 sudden anomalies**: bearing seizures (vibration and temperature together), overheating and contamination spikes. **14 happened in the last 7 days** and are still **open alerts with no work order** (section 2 has to catch them), including **TURB-042**. The 6 older ones led to emergency repairs.
# MAGIC * **20 scrap spikes**: raw-material lot **LOT-2847**, whose second heat of steel (from 24 days ago) is below hardness spec; operator **OP-15**, who moved to the Site B night shift 30 days ago; and 8 older bad lots (section 3).
# MAGIC * **10 quality drifts**: tool wear makes dimensions creep toward the tolerance limit before a machine fails.
# MAGIC * Also recorded: the **true failure category** of every breakdown work order, for scoring `ai_classify` (section 5).
# MAGIC
# MAGIC > ⚠️ **Step 0.1 starts fresh:** it replaces the demo tables in the schema from S.2. **Don't run it against a schema that holds your own data.** Skip to step 0.8 instead.
# MAGIC
# MAGIC All randomness is seeded, so results are reproducible, and dates are relative to today, so the data always looks current.

# COMMAND ----------

# DBTITLE 1,0.1 Generate the asset register, historian, MES, quality and CMMS data
# ---- Synthetic plant data: 200 assets, 5 sites, 18 months of 4-hourly telemetry, production, quality and maintenance
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
TODAY = pd.Timestamp.now().normalize()                       # every date is relative to today, so the data always looks current
DAYS = 548                                                  # ~18 months
SITES = ["Site A", "Site B", "Site C", "Site D", "Site E"]
TYPES = {   # type: (id prefix, count, OEM-rated hours between overhauls, OEMs)
    "CNC machine": ("CNC", 45, 20000, ["Norvik Machine Tools", "Tamura Precision", "Brightline CNC"]),
    "Press":       ("PRS", 30, 25000, ["Hallstrom Presses", "Orion Forming", "Kato Hydraulics"]),
    "Turbine":     ("TURB", 45, 30000, ["Aurex Power", "Meridian Turbomachinery", "Stellan Energy"]),
    "Compressor":  ("COMP", 30, 24000, ["Polar Air Systems", "Vantor Compressors", "Kestrel Pneumatics"]),
    "Conveyor":    ("CONV", 25, 35000, ["Linmark Conveyors", "Rollway Systems"]),
    "Pump":        ("PUMP", 25, 22000, ["Fluxa Pumps", "Deepwell Industrial", "Carro Flow"]),
}
# normal operating point per type: vibration mm/s, temperature °C, pressure bar, current A, rpm, oil particles / mL
BASE = {"CNC machine": (2.0, 45, 6.0, 30, 8000, 1500), "Press": (3.5, 50, 180.0, 60, 1200, 2500),
        "Turbine": (4.0, 85, 12.0, 200, 3600, 1200), "Compressor": (3.0, 75, 8.5, 90, 1780, 2000),
        "Conveyor": (1.5, 38, 1.0, 15, 1750, 800), "Pump": (2.5, 55, 10.0, 40, 2950, 1800)}
PRODUCING = ("CNC machine", "Press")

# ---------------------------------------------------------------- 0.1 equipment master
rows = []
for etype, (pfx, n, rated, oems) in TYPES.items():
    crit_p = [.45, .40, .15] if etype in ("Turbine", "Compressor") else [.15, .45, .40]
    for i in range(1, n + 1):
        site = SITES[(i - 1) % 5]
        rows.append(dict(equipment_id=f"{pfx}-{i:03d}", equipment_type=etype, manufacturer=oems[(i * 7) % len(oems)],
                         install_date=(TODAY - pd.Timedelta(days=int(rng.uniform(365, 12 * 365)))).date(),
                         site=site, line=f"{site[-1]}-L{(i - 1) // 5 % 4 + 1}", rated_hours=int(rated),
                         criticality=str(rng.choice(["Critical", "Important", "Standard"], p=crit_p))))
equipment = pd.DataFrame(rows)
E = len(equipment)
eq_idx = {e: k for k, e in enumerate(equipment.equipment_id)}
etype_of = dict(zip(equipment.equipment_id, equipment.equipment_type))
site_of = dict(zip(equipment.equipment_id, equipment.site))
producing_ids = list(equipment[equipment.equipment_type.isin(PRODUCING)].equipment_id)
other_ids = list(equipment[~equipment.equipment_type.isin(PRODUCING)].equipment_id)

# ---------------------------------------------------------------- planted events (all recorded in ground_truth)
MODE_BY_TYPE = {"CNC machine": ["Bearing", "Calibration"], "Press": ["Hydraulic", "Seal"], "Turbine": ["Bearing", "Bearing", "Seal"],
                "Compressor": ["Seal", "Bearing"], "Conveyor": ["Bearing", "Electrical"], "Pump": ["Seal", "Bearing", "Electrical"]}
CATEGORY_OF_MODE = {"Bearing": "bearing_wear", "Seal": "seal_leak", "Hydraulic": "hydraulic_failure", "Electrical": "electrical_fault", "Calibration": "calibration_drift"}
MODE_OF_CATEGORY = {"bearing_wear": "Bearing", "seal_leak": "Seal", "electrical_fault": "Electrical", "hydraulic_failure": "Hydraulic",
                    "calibration_drift": "Calibration", "overheating": "Electrical", "contamination": "Hydraulic", "vibration_issue": "Bearing"}
spike_pool = [e for e in equipment.equipment_id if e != "TURB-042"]
grad_prod = list(rng.choice(producing_ids, 14, replace=False))
crit_other = [e for e in other_ids if e != "TURB-042" and equipment.criticality[eq_idx[e]] == "Critical"]
first3 = list(rng.choice(crit_other, 3, replace=False))
grad_other = first3 + list(rng.choice([e for e in other_ids if e != "TURB-042" and e not in first3], 13, replace=False))
upcoming = grad_prod[:5] + grad_other[:5]                  # degrading right now, fail in the next 3-18 days
past = grad_prod[5:] + grad_other[5:]
gradual = []                                                # (equipment, failure day offset, degradation lead days, mode, quality drift?)
for e in past:
    F = float(rng.uniform(-330, -12)); gradual.append([e, F, float(rng.uniform(30, 60)), str(rng.choice(MODE_BY_TYPE[etype_of[e]])), False])
for e in upcoming:
    F = float(rng.uniform(3, 18)); gradual.append([e, F, max(float(rng.uniform(30, 60)), F + 16), str(rng.choice(MODE_BY_TYPE[etype_of[e]])), False])
for g in gradual:                                           # tool wear on 10 producing machines: dimensions creep toward tolerance
    if g[0] in grad_prod[:4] + grad_prod[5:11]:
        g[4] = True
        if etype_of[g[0]] == "CNC machine" and rng.random() < .6:
            g[3] = "Calibration"
used = {g[0] for g in gradual}
spike_eq = ["TURB-042"] + list(rng.choice([e for e in spike_pool if e not in used], 19, replace=False))
SPIKE_KINDS = ["vibration"] * 8 + ["temperature"] * 6 + ["oil_particles"] * 6
spikes = []                                                 # (equipment, day offset of the spike, metric)
for k, e in enumerate(spike_eq):
    when = float(rng.uniform(-6.6, -0.6)) if k < 14 else float(rng.uniform(-300, -20))
    spikes.append((e, when, SPIKE_KINDS[k]))
SPIKE_CATEGORY = {"vibration": "bearing_wear", "temperature": "overheating", "oil_particles": "contamination"}
SPIKE_TEXT = {"vibration": "Sudden vibration spike (bearing seizure)", "temperature": "Sudden temperature spike (overheating / cooling loss)",
              "oil_particles": "Sudden oil-particle spike (contamination / seal blowout)"}

planted_days = {}
for e, F, L, *_ in gradual: planted_days.setdefault(e, []).append((F - L - 10, F + 10))
for e, s_, _ in spikes: planted_days.setdefault(e, []).append((s_ - 10, s_ + 10))
util_of = {e: float(rng.uniform(.55, .95)) for e in equipment.equipment_id}
r0_of = {e: float(rng.uniform(.1, .8)) for e in equipment.equipment_id}
life_est = {e: r0_of[e] + DAYS * 24 * util_of[e] / equipment.rated_hours[eq_idx[e]] for e in equipment.equipment_id}
background = []                                              # (equipment, day offset, category, warning days or 0)
for e in equipment.equipment_id:                             # unplanned breakdowns — hazard rises with wear
    rate = .45 / 365 * (0.6 + .8 * min(life_est[e], 1.6))
    for d in np.where(rng.random(DAYS) < rate)[0] - DAYS:
        if any(a <= d <= b for a, b in planted_days.get(e, [])): continue
        cat = str(rng.choice(["bearing_wear", "seal_leak", "electrical_fault", "hydraulic_failure", "calibration_drift", "overheating",
                              "contamination", "vibration_issue"], p=[.2, .15, .15, .1, .1, .1, .1, .1]))
        background.append((e, float(d + rng.uniform(0, .9)), cat, float(rng.uniform(25, 45)) if rng.random() < .75 else 0.0))
for e in [x for x in producing_ids if etype_of[x] == "Press" and site_of[x] == "Site B"]:   # last 90 days: Site B presses, hydraulic trouble
    for d in rng.uniform(-88, -2, int(rng.integers(2, 4))):
        background.append((e, float(d), "hydraulic_failure", float(rng.uniform(20, 35))))

# ---------------------------------------------------------------- site climate (daily)
day_offsets = np.arange(-DAYS, 7)                           # history + the next 7 days (scheduled runs)
doy = (TODAY + pd.to_timedelta(day_offsets, unit="D")).day_of_year.values
ambient = {s: 22 + 6 * np.sin(2 * np.pi * (doy - 110) / 365) + i * 1.2 - 2 + rng.normal(0, 1.2, len(doy)) for i, s in enumerate(SITES)}
humidity = {s: np.clip(50 + 12 * np.sin(2 * np.pi * (doy - 150) / 365) + i * 2 + rng.normal(0, 5, len(doy)), 20, 90) for i, s in enumerate(SITES)}
day_pos = lambda d: int(d + DAYS)                            # day offset -> index in the climate arrays

# ---------------------------------------------------------------- 0.2 sensor readings — every 4 hours, unique per equipment
NOW_SLOT = pd.Timestamp.now().floor("4h") - pd.Timedelta(hours=4)
times = pd.date_range(TODAY - pd.Timedelta(days=DAYS), NOW_SLOT, freq="4h")
T = len(times)
dsec = ((times - TODAY) / pd.Timedelta(days=1)).values      # day offset of each reading (negative = past)
hours = times.hour.values
dpos = np.floor(dsec).astype(int) + DAYS
overhauls = {}                                               # equipment -> list of day offsets when runtime resets (major repair)
for e, F, L, m, q in gradual:
    if F < 0: overhauls.setdefault(e, []).append(F)
for e, s, m in spikes:
    if s < -7: overhauls.setdefault(e, []).append(s)          # the last 7 days' spikes haven't been repaired yet
parts = []
for k, r in equipment.iterrows():
    e, et = r.equipment_id, r.equipment_type
    v0, t0, p0, c0, n0, o0 = [b * rng.normal(1, .07) for b in BASE[et]]
    util = util_of[e]
    run_h = np.cumsum(4 * util * rng.normal(1, .05, T))
    runtime = r.rated_hours * r0_of[e] + run_h
    for o in sorted(overhauls.get(e, [])):                   # runtime since the last overhaul restarts after a major repair
        after = dsec >= o
        if after.any():
            runtime[after] = runtime[after] - runtime[after][0] + r.rated_hours * rng.uniform(0, .04)
    life = runtime / r.rated_hours
    amb = ambient[r.site][dpos]
    vib = v0 * (1 + .15 * np.clip(life, 0, 1.6)) * rng.lognormal(0, .08, T)
    temp = t0 + .35 * (amb - 22) + 1.5 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, t0 * .025, T)
    pres = p0 * rng.normal(1, .03, T)
    cur = c0 * (1 + .04 * np.clip(life, 0, 1.6)) * rng.normal(1, .04, T)
    rpm = n0 * rng.normal(1, .01, T)
    oil = o0 * (1 + .2 * np.clip(life, 0, 1.6)) * rng.lognormal(0, .1, T)
    for g in [g for g in gradual if g[0] == e]:
        _, F, L, mode, _q = g
        frac = np.clip((dsec - (F - L)) / L, 0, 1) * (dsec < F)
        a = {"Bearing": (1.6, 14, .9, .02, .06), "Seal": (.6, 9, 2.2, .18, .03), "Hydraulic": (.7, 12, 1.4, .25, .05),
             "Electrical": (.6, 18, .4, .02, .3), "Calibration": (.9, 6, .5, .02, .04)}[mode]
        vib *= 1 + a[0] * frac ** 1.5
        temp += a[1] * frac
        oil *= 1 + a[2] * frac ** 1.5
        pres *= 1 - a[3] * frac
        cur *= 1 + a[4] * frac
    for be, d, cat, warn in [x for x in background if x[0] == e and x[3] > 0]:   # milder warning before most unplanned breakdowns
        frac = np.clip((dsec - (d - warn)) / warn, 0, 1) * (dsec < d)
        a = {"Bearing": (1.6, 14, .9, .02, .06), "Seal": (.6, 9, 2.2, .18, .03), "Hydraulic": (.7, 12, 1.4, .25, .05),
             "Electrical": (.6, 18, .4, .02, .3), "Calibration": (.9, 6, .5, .02, .04)}[MODE_OF_CATEGORY[cat]]
        vib *= 1 + .55 * a[0] * frac ** 1.5
        temp += .55 * a[1] * frac
        oil *= 1 + .55 * a[2] * frac ** 1.5
        pres *= 1 - .55 * a[3] * frac
        cur *= 1 + .55 * a[4] * frac
    for se, s, metric in [x for x in spikes if x[0] == e]:
        i0 = int(np.searchsorted(dsec, s))
        idx = np.arange(i0, min(i0 + (3 if metric == "oil_particles" else 2), T))
        if metric == "vibration": vib[idx] *= rng.uniform(3.5, 5); temp[idx] += rng.uniform(14, 20)   # a seizing bearing also heats up
        elif metric == "temperature": temp[idx] += rng.uniform(22, 32)
        else: oil[idx] *= rng.uniform(3.5, 5)
    parts.append(pd.DataFrame({"equipment_id": e, "reading_ts": times, "vibration_mm_s": vib.round(3), "temperature_c": temp.round(2),
                               "pressure_bar": pres.round(3), "current_amps": cur.round(2), "rpm": rpm.round(1),
                               "oil_particle_count": oil.round().astype("int32"), "runtime_hours": runtime.round(1)}))
sensor_readings = pd.concat(parts, ignore_index=True)
sensor_readings.insert(0, "reading_id", sensor_readings.equipment_id + "-" + sensor_readings.reading_ts.dt.strftime("%Y%m%d%H"))
life_now = {e: float(d.runtime_hours.iloc[-1]) / float(equipment.rated_hours[eq_idx[e]]) for e, d in zip(equipment.equipment_id, parts)}
del parts

# ---------------------------------------------------------------- 0.3 production runs (CNC machines and presses), one per machine per day
SKUS = {   # sku: (description, dim1 spec, dim1 tol, dim2 spec, dim2 tol, Ra spec, hardness spec, cycle s, base scrap)
    "CNC machine": {"SKU-HSG-210": ("Pump housing", 82.0, .05, 41.5, .04, 1.6, 28, 210, .012),
                    "SKU-SHF-114": ("Drive shaft", 25.0, .02, 310.0, .10, .8, 45, 95, .010),
                    "SKU-VLV-502": ("Valve body", 60.0, .04, 33.0, .03, 1.2, 32, 260, .014),
                    "SKU-FLG-075": ("Flange", 150.0, .08, 18.0, .05, 3.2, 22, 70, .008)},
    "Press": {"SKU-PNL-410": ("Door panel", 920.0, .5, 1.2, .05, 1.0, 18, 6, .015),
              "SKU-BRC-220": ("Brace", 240.0, .3, 3.0, .08, 1.6, 20, 4, .010),
              "SKU-CVR-118": ("Cover plate", 410.0, .4, 2.0, .06, 1.2, 19, 5, .012)},
}
SHIFTS = ["Day", "Swing", "Night"]
ops = {(s, sh): [f"OP-{i * 9 + j * 3 + r + 1:02d}" for r in range(3)] for i, s in enumerate(SITES) for j, sh in enumerate(SHIFTS)}
ops[("Site B", "Swing")], ops[("Site B", "Night")] = ops[("Site B", "Night")], ops[("Site B", "Swing")]   # OP-15 works nights at Site B
lot_no = iter(range(2101, 9999))
site_lots = {}
for s in SITES:                                              # each site gets a new raw-material lot every 4-7 days
    d, lots = -DAYS, []
    while d < 7:
        n = int(rng.integers(4, 8)); lots += [f"LOT-{next(lot_no)}"] * n; d += n
    site_lots[s] = lots[:DAYS + 7]
LOT_BAD = {}                                                 # 8 historical bad lots (hardness out of spec) -> scrap spikes
for k in range(8):
    s = SITES[k % 5]; d = int(rng.integers(-500, -45))
    LOT_BAD[site_lots[s][day_pos(d)]] = float(rng.uniform(.05, .09))
LOT_BAD["LOT-2847"] = .085
recent_lot_eq = list(rng.choice([e for e in producing_ids if e not in used], 7, replace=False))   # LOT-2847: last month, 7 machines
lot2847_days = set(range(-52, -7))                            # a large bar-stock lot; its second heat (from day -24) is soft
lot2847_next = list(rng.choice([e for e in producing_ids if e not in recent_lot_eq], 4, replace=False))   # what's left of it, tomorrow
siteB_night = [e for e in producing_ids if site_of[e] == "Site B"]
drift = {g[0]: (g[1] - 21, g[1]) for g in gradual if g[4]}  # quality drift window: 21 days before the failure
grad_window = {g[0]: (g[1] - g[2], g[1]) for g in gradual}
run_rows = []
run_no = iter(range(1, 10 ** 7))
for e in producing_ids:
    et, s = etype_of[e], site_of[e]
    skus = list(rng.choice(list(SKUS[et]), 3, replace=False))
    life0 = life_now[e]
    prev_sku = None
    for d in range(-DAYS, 7):
        sku = str(rng.choice(skus, p=[.5, .3, .2]))
        shift = str(rng.choice(SHIFTS, p=[.4, .35, .25]))
        lot = site_lots[s][day_pos(d)]
        op = str(rng.choice(ops[(s, shift)]))
        if e in recent_lot_eq and d in lot2847_days: lot = "LOT-2847"
        if d == 1 and e in lot2847_next: lot = "LOT-2847"
        if op == "OP-15" and d < -30: op = ops[("Site B", "Night")][0]                       # OP-15 worked days until 30 days ago...
        if e in siteB_night and shift == "Day" and d < -30 and rng.random() < .3: op = "OP-15"
        if e in siteB_night and shift == "Night" and d >= -30 and rng.random() < .8: op = "OP-15"   # ...then moved to Site B nights
        if d == 1 and e in siteB_night[:3]: shift, op = "Night", "OP-15"
        spec = SKUS[et][sku]
        lot_bad = (.085 if d >= -24 else 0.0) if lot == "LOT-2847" else LOT_BAD.get(lot, 0)
        setup = float(np.clip(rng.normal(22 if sku == prev_sku else 38, 7), 8, 75)); prev_sku = sku
        life = max(life0 - (0 - d) * 24 * .75 / TYPES[et][2], .05)
        amb, hum = ambient[s][day_pos(d)], humidity[s][day_pos(d)]
        q = 0.0
        if e in drift and drift[e][0] <= d < drift[e][1]:
            q = (d - drift[e][0]) / 21                       # 0 -> 1 over the drift window
        g = grad_window.get(e)
        degr = float(np.clip((d - g[0]) / (g[1] - g[0]), 0, 1)) if g and g[0] <= d < g[1] else 0.0
        scrap = (spec[8] + .006 + .03 * max(life - .8, 0) + (.004 if shift == "Night" else 0) + .0006 * max(setup - 30, 0)
                 + .0015 * max(hum - 60, 0) + .03 * degr + .07 * q ** 1.5 + lot_bad
                 + (.05 if op == "OP-15" and d >= -30 else 0)) * rng.lognormal(0, .18)
        units = int(rng.uniform(120, 400) if et == "CNC machine" else rng.uniform(800, 2500))
        done = d < 0
        scrapped = int(round(units * min(scrap, .6))) if done else None
        run_rows.append(dict(run_id=f"RUN-{next(run_no):07d}", equipment_id=e, run_date=(TODAY + pd.Timedelta(days=d)).date(), shift=shift,
                             operator_id=op, product_sku=sku, material_lot=lot, units_produced=units if done else None,
                             units_scrapped=scrapped, scrap_rate=round(scrapped / units, 4) if done else None,
                             cycle_time_sec=round(spec[7] * (1 + .05 * life) * rng.normal(1, .04), 2), setup_time_min=round(setup, 1),
                             ambient_temp_c=round(float(amb + rng.normal(0, .5)), 1), humidity_pct=round(float(hum), 1),
                             _q=q, _lot_bad=lot_bad, _d=d))
production_runs = pd.DataFrame(run_rows)

# ---------------------------------------------------------------- 0.5 inspection results (one per completed run)
pr = production_runs[production_runs._d < 0].reset_index(drop=True)
spec_arr = np.array([SKUS[etype_of[e]][s][1:7] for e, s in zip(pr.equipment_id, pr.product_sku)], dtype=float)
n = len(pr)
q = pr._q.values
d1 = spec_arr[:, 0] + rng.normal(0, spec_arr[:, 1] / 4, n) + q * spec_arr[:, 1] * rng.uniform(.8, 1.3, n)
d2 = spec_arr[:, 2] + rng.normal(0, spec_arr[:, 3] / 4, n) + q * spec_arr[:, 3] * rng.uniform(.5, 1.0, n)
ra = spec_arr[:, 4] * rng.uniform(.55, .9, n) * (1 + .5 * q)
hard = spec_arr[:, 5] + 2 + rng.normal(0, .8, n) - 40 * pr._lot_bad.values
ok = (np.abs(d1 - spec_arr[:, 0]) <= spec_arr[:, 1]) & (np.abs(d2 - spec_arr[:, 2]) <= spec_arr[:, 3]) & (ra <= spec_arr[:, 4]) & (hard >= spec_arr[:, 5])
inspection_results = pd.DataFrame({"inspection_id": "INS-" + pr.run_id.str[4:], "run_id": pr.run_id, "equipment_id": pr.equipment_id,
    "inspection_date": pr.run_date, "dimension_1_mm": d1.round(4), "dimension_1_spec": spec_arr[:, 0], "dimension_1_tol": spec_arr[:, 1],
    "dimension_2_mm": d2.round(4), "dimension_2_spec": spec_arr[:, 2], "dimension_2_tol": spec_arr[:, 3],
    "surface_finish_ra": ra.round(3), "surface_finish_spec": spec_arr[:, 4], "hardness_hrc": hard.round(1), "hardness_spec": spec_arr[:, 5],
    "pass_fail": np.where(ok, "PASS", "FAIL")})

# ---------------------------------------------------------------- 0.4 maintenance work orders
wo = []
ROOT = {"bearing_wear": "Bearing fatigue from lubrication starvation", "seal_leak": "Shaft seal hardened and leaking",
        "electrical_fault": "Motor winding insulation breakdown", "hydraulic_failure": "Hydraulic pump wear / valve sticking",
        "calibration_drift": "Axis / ball-screw backlash out of calibration", "overheating": "Cooling loss — blocked heat exchanger",
        "contamination": "Particle ingress through damaged breather", "vibration_issue": "Misalignment and soft foot on the motor base"}
def add_wo(e, d, work_type, cat=None, downtime=None, parts=None, labor=None, source="", style="detailed", repeat=False):
    wo.append(dict(equipment_id=e, _d=float(d), work_type=work_type, failure_mode=MODE_OF_CATEGORY[cat] if cat else None,
                   downtime_hours=round(float(downtime), 1), parts_cost=round(float(parts), 2), labor_hours=round(float(labor), 1),
                   root_cause=ROOT[cat] if cat else None, _category=cat, _source=source, _style=style, _repeat=repeat))
for e in equipment.equipment_id:                             # planned work: preventive every ~90 days, inspections every ~45
    for wt, every, dt, pc, lb in [("Preventive", 90, (2, 8), (150, 1800), (2, 8)), ("Inspection", 45, (0.5, 2), (0, 120), (1, 2.5))]:
        d = -DAYS + float(rng.uniform(0, every))
        while d < -0.5:
            add_wo(e, d, wt, None, rng.uniform(*dt), rng.uniform(*pc), rng.uniform(*lb))
            d += float(rng.normal(every, 6))
for e, F, L, mode, qd in gradual:                            # the 20 past gradual failures
    if F < 0:
        big = 2.0 if etype_of[e] == "Turbine" else 1.0
        add_wo(e, F, "Emergency" if rng.random() < .4 else "Corrective", CATEGORY_OF_MODE[mode], rng.uniform(12, 72) * big,
               rng.uniform(3000, 40000) * big, rng.uniform(8, 40), "failure", str(rng.choice(["detailed", "terse"], p=[.6, .4])))
for e, s, metric in [x for x in spikes if x[1] < -7]:       # the 6 older sudden anomalies -> emergency repair (the 14 recent ones are open alerts)
    add_wo(e, s, "Emergency", SPIKE_CATEGORY[metric], rng.uniform(6, 48), rng.uniform(2000, 25000), rng.uniform(6, 30), "anomaly",
           str(rng.choice(["detailed", "terse"], p=[.5, .5])))
for e, d, cat, warn in background:                           # unplanned breakdowns decided above
    add_wo(e, d, "Corrective" if (cat == "hydraulic_failure" and d > -90) or rng.random() < .75 else "Emergency", cat,
           rng.uniform(10, 36) if cat == "hydraulic_failure" and d > -90 else rng.uniform(2, 24), rng.uniform(300, 9000), rng.uniform(2, 16),
           "background", str(rng.choice(["detailed", "terse"], p=[.4, .6])))
maintenance_logs = pd.DataFrame(wo).sort_values("_d").reset_index(drop=True)
maintenance_logs.insert(0, "work_order_id", [f"WO-{100001 + i}" for i in range(len(maintenance_logs))])
maintenance_logs["opened_date"] = [(TODAY + pd.Timedelta(days=float(d))).date() for d in maintenance_logs._d]
maintenance_logs["closed_date"] = [min(TODAY.date(), o + pd.Timedelta(days=int(np.ceil(h / 24)) + int(rng.integers(0, 2))))
                                   for o, h in zip(maintenance_logs.opened_date, maintenance_logs.downtime_hours)]
fail_wo = maintenance_logs[maintenance_logs._category.notna()]
prev = {}
for i, r in fail_wo.iterrows():                              # repeat breakdowns within 60 days read like it in the notes
    p = prev.get(r.equipment_id)
    maintenance_logs.loc[i, "_repeat"] = bool(p is not None and r._d - p < 60)
    prev[r.equipment_id] = r._d
PM_NOTES = ["PM complete. Greased bearings, changed filters, checked belt tension. No issues found.", "PM done per checklist. All OK.",
            "Quarterly PM: lubrication, torque check on mounts, cleaned cooling fins. Running normal.", "pm ok", "Routine PM — oil and filter change, no findings.",
            "PM completed, replaced worn wiper seals as precaution, function test passed."]
INSP_NOTES = ["Walk-down inspection, readings normal.", "insp ok", "Visual + thermal inspection: no hot spots, no leaks.",
              "Inspection: slight noise at startup, within limits — monitor.", "Route inspection complete, nothing to report."]
maintenance_logs["technician_notes"] = [str(rng.choice(PM_NOTES if wt == "Preventive" else INSP_NOTES)) if c is None else None
                                        for wt, c in zip(maintenance_logs.work_type, maintenance_logs._category)]
note_briefs = maintenance_logs[maintenance_logs._category.notna()][["work_order_id", "equipment_id", "work_type", "_category", "_style", "_repeat"]].rename(columns={"_style": "_note_style"}).rename(
    columns=lambda c: c.strip("_")).merge(equipment[["equipment_id", "equipment_type"]], on="equipment_id")

# ---------------------------------------------------------------- 0.6 ground truth — every planted event
gt = []
day = lambda d: (TODAY + pd.Timedelta(days=float(d))).date()
wo_of = {(e, round(d, 6)): w for e, d, w in zip(maintenance_logs.equipment_id, maintenance_logs._d, maintenance_logs.work_order_id)}
for e, F, L, mode, qd in gradual:
    up = F >= 0
    gt.append(dict(equipment_id=e, event_type="failure", event_date=day(F), severity="High" if L > 35 else "Medium", detail=mode,
                   entity_id=None if up else wo_of.get((e, round(F, 6))),
                   description=f"{'Upcoming' if up else 'Past'} {mode.lower()} failure after {int(L)} days of gradual degradation (rising vibration, temperature drift, oil particles)"
                               + (" — no work order yet" if up else "")))
    if qd:
        gt.append(dict(equipment_id=e, event_type="quality_drift", event_date=day(F - 21), severity="Medium", detail="dimension_1_mm",
                       entity_id=None, description=f"Tool wear: dimensions creep toward the tolerance limit for 21 days before the {mode.lower()} failure"))
for e, s, metric in spikes:
    gt.append(dict(equipment_id=e, event_type="anomaly", event_date=day(s), severity="High", detail=metric, entity_id=wo_of.get((e, round(s, 6))),
                   description=f"{SPIKE_TEXT[metric]} at {(TODAY + pd.Timedelta(days=s)).floor('4h'):%Y-%m-%d %H:00}"))
for e in recent_lot_eq:
    gt.append(dict(equipment_id=e, event_type="scrap_spike", event_date=day(-24), severity="High", detail="material_lot = LOT-2847",
                   entity_id="LOT-2847", description="Raw-material lot LOT-2847: its second heat of steel (from 24 days ago) is below hardness spec — scrap about 8 points higher"))
for e in siteB_night[:5]:
    gt.append(dict(equipment_id=e, event_type="scrap_spike", event_date=day(-30), severity="Medium", detail="operator_id = OP-15 AND shift = Night",
                   entity_id="OP-15", description="Operator OP-15 moved from days to the Site B night shift 30 days ago — scrap about 5 points higher on those runs"))
for lot, extra in list(LOT_BAD.items())[:8]:
    hit = production_runs[production_runs.material_lot == lot]
    gt.append(dict(equipment_id=hit.equipment_id.iloc[0], event_type="scrap_spike", event_date=hit.run_date.min(), severity="Medium",
                   detail=f"material_lot = {lot}", entity_id=lot, description=f"Historical bad lot {lot}: scrap up about {round(extra * 100)} points"))
for r in note_briefs.itertuples():
    gt.append(dict(equipment_id=r.equipment_id, event_type="note_category", event_date=None, severity=None, detail=r.category,
                   entity_id=r.work_order_id, description="True failure category of the corrective / emergency work order (scores ai_classify)"))
ground_truth = pd.DataFrame(gt)
ground_truth["event_date"] = ground_truth.event_date.where(ground_truth.event_date.notna(), maintenance_logs.set_index("work_order_id").opened_date.reindex(ground_truth.entity_id).values)
ground_truth.insert(0, "event_id", [f"GT-{i + 1:04d}" for i in range(len(ground_truth))])

production_runs = production_runs.drop(columns=["_q", "_lot_bad", "_d"])
production_runs[["units_produced", "units_scrapped"]] = production_runs[["units_produced", "units_scrapped"]].astype("Int64")
maintenance_logs = maintenance_logs.drop(columns=["_d", "_category", "_source", "_style", "_repeat"])[
    ["work_order_id", "equipment_id", "opened_date", "closed_date", "work_type", "failure_mode", "downtime_hours", "parts_cost", "labor_hours",
     "technician_notes", "root_cause"]]
print(f"{E} assets · {len(sensor_readings):,} sensor readings · {len(production_runs):,} production runs · {len(inspection_results):,} inspections · "
      f"{len(maintenance_logs):,} work orders · {(ground_truth.event_type != 'note_category').sum()} planted events")

def save(pdf, name):
    spark.createDataFrame(pdf).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq(name))
for pdf, name in [(equipment, "equipment"), (sensor_readings, "sensor_readings"), (production_runs, "production_runs"),
                  (inspection_results, "inspection_results"), (maintenance_logs, "maintenance_logs"), (ground_truth, "ground_truth")]:
    save(pdf, name)
spark.createDataFrame(note_briefs).createOrReplaceTempView("note_briefs")        # hidden inputs for ai_gen in step 0.2
del sensor_readings
displayHTML(f'<div style="{FONT};font-size:14px">✓ 6 source tables written to <b>{CATALOG}.{SCHEMA}</b>.</div>')

# COMMAND ----------

# DBTITLE 1,0.2 ai_gen writes the technician notes for every breakdown work order
# MAGIC %sql
# MAGIC -- One note per corrective / emergency work order, written by ai_gen from its (hidden) true category, equipment type and style
# MAGIC MERGE INTO maintenance_logs m
# MAGIC USING (
# MAGIC   SELECT work_order_id, ai_gen(concat(
# MAGIC     'Write the technician note for a ', lower(work_type), ' maintenance work order on an industrial ', lower(equipment_type), '. ',
# MAGIC     'What was found: ', CASE category
# MAGIC       WHEN 'bearing_wear' THEN 'worn or damaged bearings (noise, heat, play)'
# MAGIC       WHEN 'seal_leak' THEN 'a leaking seal or gasket'
# MAGIC       WHEN 'electrical_fault' THEN 'an electrical fault (motor, wiring, drive or sensor)'
# MAGIC       WHEN 'hydraulic_failure' THEN 'a hydraulic failure (pump, valve, hose or pressure loss)'
# MAGIC       WHEN 'calibration_drift' THEN 'axis or sensor calibration drift causing parts out of tolerance'
# MAGIC       WHEN 'overheating' THEN 'overheating from a cooling problem'
# MAGIC       WHEN 'contamination' THEN 'contaminated oil or coolant (particles, water, debris)'
# MAGIC       ELSE 'excessive vibration from misalignment or looseness' END, '. ',
# MAGIC     CASE WHEN note_style = 'terse' THEN 'Style: very terse, max 10 words, shop-floor abbreviations, no full sentences. '
# MAGIC          ELSE 'Style: 2-3 plain sentences with what was found, what was replaced and one measurement. ' END,
# MAGIC     CASE WHEN repeat THEN 'This is a repeat failure on this machine; the technician is frustrated (e.g. third time this month, temporary fix, needs a full rebuild). '
# MAGIC          ELSE '' END,
# MAGIC     'Plain text only, no greeting, no names, no work order number.')) AS note
# MAGIC   FROM note_briefs
# MAGIC ) s ON m.work_order_id = s.work_order_id
# MAGIC WHEN MATCHED THEN UPDATE SET technician_notes = s.note;
# MAGIC
# MAGIC SELECT work_order_id, equipment_id, work_type, failure_mode, downtime_hours, technician_notes
# MAGIC FROM maintenance_logs WHERE work_type IN ('Corrective', 'Emergency') ORDER BY opened_date DESC LIMIT 8;

# COMMAND ----------

# DBTITLE 1,0.3 Check row counts
# MAGIC %sql
# MAGIC SELECT 'equipment' AS table_name, count(*) AS row_count FROM equipment UNION ALL
# MAGIC SELECT 'sensor_readings', count(*) FROM sensor_readings UNION ALL
# MAGIC SELECT 'production_runs', count(*) FROM production_runs UNION ALL
# MAGIC SELECT 'inspection_results', count(*) FROM inspection_results UNION ALL
# MAGIC SELECT 'maintenance_logs', count(*) FROM maintenance_logs UNION ALL
# MAGIC SELECT 'ground_truth', count(*) FROM ground_truth;

# COMMAND ----------

# DBTITLE 1,0.4 The answer key — what MLflow scores against in steps 1.5, 2.5, 3.5 and 5.5
# MAGIC %sql
# MAGIC SELECT event_type, count(*) AS events, count_if(event_date > current_date()) AS still_to_come,
# MAGIC        count_if(event_date >= date_sub(current_date(), 7) AND event_date <= current_date()) AS in_last_7_days, any_value(description) AS example
# MAGIC FROM ground_truth GROUP BY ALL ORDER BY events DESC;

# COMMAND ----------

# DBTITLE 1,0.5 Add table and column comments
COLUMN_COMMENTS = {
    ("equipment", "rated_hours"): "OEM-rated runtime hours between overhauls", ("equipment", "criticality"): "Critical, Important or Standard",
    ("sensor_readings", "runtime_hours"): "Runtime hours since the last overhaul (resets after a major repair)",
    ("sensor_readings", "oil_particle_count"): "Oil contamination, particles per mL", ("sensor_readings", "vibration_mm_s"): "Vibration velocity, mm/s",
    ("production_runs", "scrap_rate"): "units_scrapped / units_produced; NULL for scheduled runs",
    ("production_runs", "units_produced"): "NULL for scheduled (future) runs",
    ("maintenance_logs", "failure_mode"): "Bearing, Seal, Electrical, Hydraulic or Calibration; NULL for preventive and inspection work",
    ("maintenance_logs", "downtime_hours"): "Hours the equipment was down",
    ("gold_failure_risk", "failure_probability"): "Probability (0-1) that the asset fails in the next 30 days (ai_predict_class); show as a percentage",
    ("gold_failure_risk", "predicted_days_to_failure"): "ai_predict_value: expected days until failure if the asset fails within 30 days",
    ("gold_failure_risk", "life_pct_used"): "Runtime hours since the last overhaul / OEM-rated hours (1.0 = due)",
    ("gold_sensor_anomalies", "metric"): "vibration, temperature or oil_particles",
    ("gold_scrap_risk", "scrap_probability"): "Probability (0-1) that the run's scrap rate exceeds 5% (ai_predict_class)",
    ("gold_scrap_risk", "predicted_scrap_rate"): "ai_predict_value predicted scrap rate (0-1)",
    ("scrap_drivers", "change_pts"): "Scrap-rate change in percentage points: last 30 days vs the 30 days before",
    ("downtime_drivers", "change_hours"): "Unplanned downtime hours: last 90 days minus the 90 days before",
    ("wo_classified", "predicted_failure_category"): "ai_classify category from the technician notes",
    ("wo_sentiment", "note_sentiment"): "ai_analyze_sentiment: positive, negative, neutral or mixed",
}
describe_tables()
print("✓ Comments applied")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.6 Your source data in Unity Catalog
# MAGIC Every table is governed by **Unity Catalog**, so permissions, lineage and audit come for free. Click a card to see the schema, sample data or lineage.

# COMMAND ----------

# DBTITLE 1,0.6 Source tables in Unity Catalog
show_uc_cards(roles={"Bronze · source", "Answer key"})

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.7 Meet your Genie agent
# MAGIC Each section ends with **💬 Ask Genie**: the same insight, asked in plain English instead of SQL. That's how plant managers, maintenance planners and quality engineers will use these results. They need no SQL and don't wait on an analyst, and every answer respects **Unity Catalog** permissions.
# MAGIC
# MAGIC Step 0.7 creates (or reuses) the **Plant reliability Genie** agent through the Genie API. Genie needs every table to exist when the agent is created, so **tables that later steps build start as empty placeholders** and fill in as you go (each step's `CREATE OR REPLACE` keeps the agent's binding). Before every question, `ask()` re-applies the table and column descriptions Genie relies on.

# COMMAND ----------

# DBTITLE 1,0.7 Create (or reuse) the Genie agent — gold tables start as placeholders
GENIE_TITLE = f"Plant reliability Genie — failure, anomalies, scrap & downtime ({SCHEMA})"
GENIE_INSTRUCTIONS = f"""This agent answers predictive maintenance and quality questions for a manufacturing plant (Ironwood Industrial, 5 sites: Site A-E).
- Failure risk: use {fq('gold_failure_risk')}. failure_probability is 0-1; display as %. Sort by failure_probability DESC. "Next 30 days" = this table; remaining useful life = predicted_days_to_failure.
- Anomalies: use {fq('gold_sensor_anomalies')} WHERE is_anomaly. metric is 'vibration', 'temperature' or 'oil_particles'. The table covers the last 7 days ("this week"); group by equipment_id and metric. "Multiple sensors at the same time" = more than one distinct metric for the same equipment_id on the same day.
- Scrap: use {fq('gold_scrap_risk')} for predictions (scheduled runs, next 7 days; tomorrow = current_date() + 1), {fq('scrap_drivers')} for 'why' questions ("this month" = the last 30 days vs the 30 days before). Historic scrap by material lot, operator or shift: {fq('production_runs')} (completed runs; scrap rate = sum(units_scrapped) / sum(units_produced)).
- Downtime: use {fq('downtime_forecast')} for forecasts, {fq('downtime_drivers')} for 'why' questions ("this quarter vs last" = the last 90 days vs the 90 days before). Maintenance cost forecasts by site: {fq('cost_forecast')}. Both forecast tables hold exactly the next 3 months = "next quarter": do NOT filter them by date, sum all their rows (per equipment_type / site) and give the summed 90% interval (_lower / _upper).
- Technician notes: {fq('wo_classified')} (predicted_failure_category), {fq('wo_sentiment')} (note_sentiment). Failure categories and negative sentiment are about breakdowns: filter work_type IN ('Corrective', 'Emergency') (preventive and inspection notes are routine). Recommended actions: {fq('maintenance_recommendations')}. Equipment master: {fq('equipment')}.
- Equipment criticality levels: Critical, Important, Standard.
- Always state the date range and filters used, and round to 1 decimal place."""
GENIE_EXAMPLES = [
    ("Which equipment is most likely to fail in the next 30 days?",
     f"SELECT equipment_id, equipment_type, site, criticality, round(failure_probability * 100, 1) AS failure_probability_pct,\n"
     f"       round(predicted_days_to_failure, 1) AS predicted_days_to_failure\nFROM {fq('gold_failure_risk')}\nORDER BY failure_probability DESC\nLIMIT 10"),
    ("Which equipment has the most anomalies this week?",
     f"SELECT equipment_id, metric, count(*) AS anomalous_readings, max(reading_ts) AS latest\nFROM {fq('gold_sensor_anomalies')}\n"
     f"WHERE is_anomaly\nGROUP BY equipment_id, metric\nORDER BY anomalous_readings DESC\nLIMIT 10"),
    ("How much unplanned downtime should we expect next quarter for turbines?",
     f"SELECT equipment_type, min(month_date) AS from_month, max(month_date) AS to_month, round(sum(total_downtime_hours_forecast), 1) AS downtime_hours,\n"
     f"       round(sum(total_downtime_hours_lower), 1) AS lower_90, round(sum(total_downtime_hours_upper), 1) AS upper_90\n"
     f"FROM {fq('downtime_forecast')}\nWHERE equipment_type = 'Turbine'\nGROUP BY equipment_type"),
]
# Genie needs every table to exist when the agent is created: empty placeholders for the tables later steps build
for t, (_, _, in_genie) in TABLE_INFO.items():
    if in_genie:
        spark.sql(f"CREATE TABLE IF NOT EXISTS {fq(t)} (placeholder STRING) COMMENT 'Populated by a later step of this notebook'")
create_or_sync_genie()
displayHTML(button("Open the Genie agent", GENIE_URL) + button(f"Open {CATALOG}.{SCHEMA} in Unity Catalog", uc_url(CATALOG, SCHEMA), "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.8 Bring your own data
# MAGIC Everything after section 0 starts from these tables, except the MLflow accuracy checks in steps 1.5, 2.5 and 5.5, which score against the synthetic `ground_truth` answer key: skip those three cells, or load your own known failures, anomalies and work-order categories into a `ground_truth` table with the same columns. To run on real data, skip steps 0.1–0.4 and create **views over your real equipment, sensor, production, quality and maintenance tables with the same column names**. Every other downstream cell keeps working. Minimum columns:
# MAGIC
# MAGIC > **Where do the views go?** Create them in the schema set by the **`catalog` / `schema`** widgets (step S.2): every cell reads and writes there by table name. Then run the notebook **one section at a time from section 1**. **Run all** would re-run the generator steps in section 0 and replace your views with synthetic tables.
# MAGIC
# MAGIC | Table | Required columns | Typical source |
# MAGIC |---|---|---|
# MAGIC | `equipment` | `equipment_id, equipment_type, site, line, rated_hours, criticality` | SAP PM / Maximo asset register |
# MAGIC | `sensor_readings` | `equipment_id, reading_ts, vibration_mm_s, temperature_c, oil_particle_count, runtime_hours` (one row per asset per timestamp) | AVEVA PI, Ignition or another historian, through **Lakeflow Connect** or **Zerobus** streaming |
# MAGIC | `production_runs` | `run_id, equipment_id, run_date, shift, operator_id, product_sku, material_lot, units_produced, units_scrapped, scrap_rate, cycle_time_sec, setup_time_min, ambient_temp_c, humidity_pct` | MES (Rockwell, Siemens Opcenter) |
# MAGIC | `inspection_results` | `run_id, dimension_*_mm / _spec / _tol, pass_fail` | QMS / SPC system |
# MAGIC | `maintenance_logs` | `work_order_id, equipment_id, opened_date, closed_date, work_type, failure_mode, downtime_hours, parts_cost, labor_hours, technician_notes` | CMMS (SAP PM, Maximo, Fiix) |
# MAGIC | `ground_truth` *(optional, only for the MLflow checks in steps 1.5, 2.5 and 5.5)* | `event_id, equipment_id, event_type, event_date, severity, detail, entity_id, description`. Rows the checks read, by `event_type`: `failure` (known failures; a future `event_date` = a failure you already expect, e.g. an asset booked for repair), `anomaly` (confirmed sensor events in the last 7 days; `detail` = `vibration`, `temperature` or `oil_particles`), `quality_drift` (start date of a known drift) and `note_category` (`entity_id` = the work order ID, `detail` = its true category, one of step 5.1's labels) | Reliability engineers' failure and RCA records, CMMS failure codes, confirmed condition-monitoring alerts |
# MAGIC
# MAGIC ```sql
# MAGIC -- Example: point the notebook at your historian, resampled to 4-hour averages
# MAGIC CREATE OR REPLACE VIEW sensor_readings AS
# MAGIC SELECT tag_asset AS equipment_id, window(ts, '4 hours').start AS reading_ts,
# MAGIC        avg(vib_velocity) AS vibration_mm_s, avg(bearing_temp) AS temperature_c, avg(oil_iso_count) AS oil_particle_count,
# MAGIC        max(run_hours) AS runtime_hours
# MAGIC FROM my_catalog.historian.tag_values GROUP BY ALL;
# MAGIC ```
# MAGIC
# MAGIC **Your own answer key (optional).** The checks in steps 1.5, 2.5 and 5.5 read a table named `ground_truth`. Create it as a view over the outcomes you already know, with the columns and codes in the last row above. Use the same equipment and work order IDs as your other views:
# MAGIC
# MAGIC ```sql
# MAGIC -- Example: CMMS failure codes as the true category of every breakdown work order (step 5.5)
# MAGIC CREATE OR REPLACE VIEW ground_truth AS
# MAGIC SELECT wo_number AS event_id, asset_id AS equipment_id, 'note_category' AS event_type, opened_on AS event_date,
# MAGIC        CAST(NULL AS STRING) AS severity, failure_code_category AS detail, wo_number AS entity_id, 'CMMS failure code' AS description
# MAGIC FROM my_catalog.cmms.work_orders
# MAGIC WHERE wo_type IN ('CM', 'EM');   -- corrective and emergency work orders
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0.9 💬 Ask Genie: explore the source data
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,0.9 💬 Ask Genie
ask("How many assets of each type do we have at each site, and how many are Critical?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0.10 🛠 Try it yourself
# MAGIC Open the **`maintenance_logs`** card from **step 0.6** → **Sample data** and read a few `technician_notes`. Some are detailed and some are terse (*"repl brg, ran ok"*). Could you sort 260 of these into failure categories by hand every week? Section 5 does it with one SQL function.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Equipment failure prediction: which equipment is most likely to fail in the next 30 days?
# MAGIC
# MAGIC | Step | What happens | Capability |
# MAGIC |---|---|---|
# MAGIC | 1.1 | **Historical snapshots**: for each of the last 12 months (and today), 30-day sensor stats, maintenance history and life used per asset, plus whether it actually failed in the **following** 30 days | SQL → `equipment_features` |
# MAGIC | 1.2 | **Predict FAIL / OK** for today's snapshot (and a hold-out of the two most recent past months) | `ai_predict_class` |
# MAGIC | 1.3 | **Predict remaining useful life**, i.e. days to failure | `ai_predict_value` |
# MAGIC | 1.4 | Write the gold **`gold_failure_risk`** table, one row per asset, ranked | SQL |
# MAGIC | 1.5 | **How good are the predictions?** | **MLflow**: hold-out precision, recall, F1, AUC · RUL error · the 10 planted upcoming failures |

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 Build features from historical snapshots (no leakage)
# MAGIC For each **snapshot date** (today, then 1, 2 … 12 months ago), compute each asset's sensor stats **over the 30 days before the snapshot**, its maintenance history up to the snapshot, and the **label**: did it actually have a corrective or emergency work order in the **30 days after** the snapshot (`FAIL` / `OK`)? Features only use data from *before* the outcome window, so nothing leaks.
# MAGIC
# MAGIC **Today's snapshot has no outcome yet**, so its `will_fail_30d` is `NULL`. Those are the rows `ai_predict_class` scores. The snapshots are anchored on **today** (the spec's month starts, shifted) so the newest snapshot is always "now". A `split` column marks the **hold-out**: the two most recent past snapshots, whose outcomes step 1.2 hides so that step 1.5 can check them.

# COMMAND ----------

# DBTITLE 1,1.1 Engineer failure features — monthly snapshots (silver equipment_features)
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE equipment_features AS
# MAGIC WITH snapshot_dates AS (
# MAGIC   -- Today, plus one snapshot per month for the last 12 months
# MAGIC   SELECT add_months(current_date(), -k) AS snapshot_date FROM (SELECT explode(sequence(0, 12)) AS k)
# MAGIC ),
# MAGIC sensor_stats AS (
# MAGIC   SELECT
# MAGIC     sd.snapshot_date,
# MAGIC     sr.equipment_id,
# MAGIC     AVG(sr.vibration_mm_s) AS avg_vibration_30d,
# MAGIC     STDDEV(sr.vibration_mm_s) AS std_vibration_30d,
# MAGIC     MAX(sr.vibration_mm_s) AS max_vibration_30d,
# MAGIC     AVG(sr.temperature_c) AS avg_temp_30d,
# MAGIC     MAX(sr.temperature_c) AS max_temp_30d,
# MAGIC     AVG(sr.oil_particle_count) AS avg_oil_particles_30d,
# MAGIC     MAX(sr.oil_particle_count) AS max_oil_particles_30d,
# MAGIC     MAX_BY(sr.runtime_hours, sr.reading_ts) AS current_runtime_hours
# MAGIC   FROM sensor_readings sr
# MAGIC   JOIN snapshot_dates sd
# MAGIC     ON sr.reading_ts >= CAST(sd.snapshot_date - INTERVAL 30 DAYS AS TIMESTAMP)
# MAGIC    AND sr.reading_ts < CAST(sd.snapshot_date AS TIMESTAMP)
# MAGIC   GROUP BY sd.snapshot_date, sr.equipment_id
# MAGIC ),
# MAGIC maint_stats AS (
# MAGIC   SELECT
# MAGIC     sd.snapshot_date,
# MAGIC     ml.equipment_id,
# MAGIC     DATEDIFF(sd.snapshot_date, MAX(ml.closed_date)) AS days_since_last_maint,
# MAGIC     COUNT_IF(ml.work_type IN ('Corrective', 'Emergency') AND ml.opened_date >= sd.snapshot_date - INTERVAL 90 DAYS) AS corrective_wo_90d
# MAGIC   FROM maintenance_logs ml
# MAGIC   JOIN snapshot_dates sd ON ml.closed_date < sd.snapshot_date
# MAGIC   GROUP BY sd.snapshot_date, ml.equipment_id
# MAGIC ),
# MAGIC future_failures AS (
# MAGIC   -- Did this equipment actually fail in the 30 days AFTER the snapshot?
# MAGIC   SELECT DISTINCT sd.snapshot_date, ml.equipment_id
# MAGIC   FROM maintenance_logs ml
# MAGIC   JOIN snapshot_dates sd
# MAGIC     ON ml.work_type IN ('Corrective', 'Emergency')
# MAGIC    AND ml.opened_date >= sd.snapshot_date AND ml.opened_date < sd.snapshot_date + INTERVAL 30 DAYS
# MAGIC )
# MAGIC SELECT
# MAGIC   s.*,
# MAGIC   e.equipment_type, e.site, e.line, e.criticality,
# MAGIC   ROUND(s.current_runtime_hours / e.rated_hours, 3) AS life_pct_used,
# MAGIC   COALESCE(m.days_since_last_maint, 9999) AS days_since_last_maint,
# MAGIC   COALESCE(m.corrective_wo_90d, 0) AS corrective_wo_90d,
# MAGIC   -- TARGET: NULL for today's snapshot (no outcome yet), filled for historical snapshots
# MAGIC   CASE
# MAGIC     WHEN s.snapshot_date = current_date() THEN NULL
# MAGIC     WHEN ff.equipment_id IS NOT NULL THEN 'FAIL'
# MAGIC     ELSE 'OK'
# MAGIC   END AS will_fail_30d,
# MAGIC   CASE WHEN s.snapshot_date = current_date() THEN 'scoring'
# MAGIC        WHEN s.snapshot_date >= add_months(current_date(), -2) THEN 'hold-out'
# MAGIC        ELSE 'training' END AS split
# MAGIC FROM sensor_stats s
# MAGIC JOIN equipment e USING (equipment_id)
# MAGIC LEFT JOIN maint_stats m ON s.equipment_id = m.equipment_id AND s.snapshot_date = m.snapshot_date
# MAGIC LEFT JOIN future_failures ff ON s.equipment_id = ff.equipment_id AND s.snapshot_date = ff.snapshot_date;
# MAGIC
# MAGIC SELECT split, count(*) AS snapshots, count(DISTINCT snapshot_date) AS snapshot_dates, count_if(will_fail_30d = 'FAIL') AS failed_within_30d,
# MAGIC        round(avg(CASE WHEN will_fail_30d = 'FAIL' THEN 1.0 WHEN will_fail_30d = 'OK' THEN 0.0 END) * 100, 1) AS failure_rate_pct
# MAGIC FROM equipment_features GROUP BY split ORDER BY split;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.2 Predict failure in the next 30 days — `ai_predict_class`
# MAGIC `ai_predict_class` **trains a classifier on the rows where `will_fail_30d` is filled in and scores the rows where it's `NULL`, in one SQL call.** It needs at least two distinct target values, and the training snapshots have both `FAIL` and `OK`. Two kinds of rows get a prediction: **today's snapshot** (what the plant acts on) and the **hold-out** (the last two months, with the label hidden on purpose so step 1.5 can check it against what actually happened).
# MAGIC
# MAGIC **About confidence:** `will_fail_30d_confidence` is the probability of **whichever class was predicted**, not of failure. To rank assets, convert it: `failure_probability = confidence` when the prediction is `FAIL`, and `1 − confidence` when it's `OK`.
# MAGIC
# MAGIC > ⚠️ **If an AI Function cell fails** (e.g. *function not found* / *not enabled*), a **workspace admin** needs to turn on **Predictive AI Functions** (Beta) on the **Previews** page.

# COMMAND ----------

# DBTITLE 1,1.2 ai_predict_class — will each asset fail in the next 30 days?
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE failure_predictions AS
# MAGIC SELECT * FROM ai_predict_class(
# MAGIC   input => TABLE(
# MAGIC     SELECT * EXCEPT (will_fail_30d), will_fail_30d AS actual_will_fail_30d,
# MAGIC            CASE WHEN split = 'training' THEN will_fail_30d END AS will_fail_30d     -- hide the hold-out labels
# MAGIC     FROM equipment_features
# MAGIC   ),
# MAGIC   target_col => 'will_fail_30d',
# MAGIC   feature_cols => ARRAY(
# MAGIC     'avg_vibration_30d', 'std_vibration_30d', 'max_vibration_30d',
# MAGIC     'avg_temp_30d', 'max_temp_30d',
# MAGIC     'avg_oil_particles_30d', 'max_oil_particles_30d',
# MAGIC     'current_runtime_hours', 'life_pct_used',
# MAGIC     'days_since_last_maint', 'corrective_wo_90d',
# MAGIC     'equipment_type', 'site', 'criticality'
# MAGIC   ),
# MAGIC   seed => 42
# MAGIC );
# MAGIC
# MAGIC SELECT split, count(*) AS assets_scored, count_if(will_fail_30d_prediction = 'FAIL') AS predicted_fail,
# MAGIC        count_if(actual_will_fail_30d = 'FAIL') AS actually_failed, round(avg(will_fail_30d_confidence), 3) AS avg_confidence
# MAGIC FROM failure_predictions GROUP BY split ORDER BY split;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3 Predict remaining useful life — `ai_predict_value`
# MAGIC `ai_predict_value` is the regression twin. It trains on the rows where the numeric target is filled in and predicts where it's `NULL`. The target `days_to_failure` is the number of days from the snapshot to the next corrective or emergency work order, and it only exists for snapshots that **did** fail within 30 days. `OK` rows have no failure to measure the distance to, so they're left out of training. The model therefore answers: *"if this asset fails within the month, how many days does it have?"* Today's snapshot and the hold-out's `FAIL` rows are scored.

# COMMAND ----------

# DBTITLE 1,1.3 ai_predict_value — days to failure (remaining useful life)
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE equipment_features_with_rul AS
# MAGIC WITH next_failure AS (
# MAGIC   SELECT ef.equipment_id, ef.snapshot_date, MIN(ml.opened_date) AS next_failure_date
# MAGIC   FROM equipment_features ef
# MAGIC   JOIN maintenance_logs ml
# MAGIC     ON ml.equipment_id = ef.equipment_id AND ml.work_type IN ('Corrective', 'Emergency') AND ml.opened_date >= ef.snapshot_date
# MAGIC   GROUP BY ALL
# MAGIC )
# MAGIC SELECT ef.*,
# MAGIC   -- For snapshots that failed: days from snapshot to the next failure. For today's rows: NULL (to predict)
# MAGIC   CASE WHEN ef.will_fail_30d = 'FAIL' THEN DATEDIFF(nf.next_failure_date, ef.snapshot_date) END AS days_to_failure
# MAGIC FROM equipment_features ef
# MAGIC LEFT JOIN next_failure nf USING (equipment_id, snapshot_date)
# MAGIC WHERE ef.will_fail_30d = 'FAIL' OR ef.will_fail_30d IS NULL;   -- FAIL rows train (and test), NULL rows are scored
# MAGIC
# MAGIC CREATE OR REPLACE TABLE rul_predictions AS
# MAGIC SELECT * FROM ai_predict_value(
# MAGIC   input => TABLE(
# MAGIC     SELECT * EXCEPT (days_to_failure), days_to_failure AS actual_days_to_failure,
# MAGIC            CASE WHEN split = 'training' THEN days_to_failure END AS days_to_failure
# MAGIC     FROM equipment_features_with_rul
# MAGIC   ),
# MAGIC   target_col => 'days_to_failure',
# MAGIC   feature_cols => ARRAY(
# MAGIC     'avg_vibration_30d', 'std_vibration_30d', 'max_vibration_30d',
# MAGIC     'avg_temp_30d', 'max_temp_30d',
# MAGIC     'avg_oil_particles_30d', 'max_oil_particles_30d',
# MAGIC     'current_runtime_hours', 'life_pct_used',
# MAGIC     'days_since_last_maint', 'corrective_wo_90d',
# MAGIC     'equipment_type', 'criticality'
# MAGIC   ),
# MAGIC   seed => 42
# MAGIC );
# MAGIC
# MAGIC SELECT split, count(*) AS rows_scored, round(avg(days_to_failure_prediction), 1) AS avg_predicted_days,
# MAGIC        round(avg(abs(days_to_failure_prediction - actual_days_to_failure)), 1) AS mean_abs_error_days
# MAGIC FROM rul_predictions GROUP BY split ORDER BY split;

# COMMAND ----------

# DBTITLE 1,1.4 Write gold_failure_risk — every asset, ranked by failure probability
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_failure_risk AS
# MAGIC SELECT
# MAGIC   fp.equipment_id,
# MAGIC   e.equipment_type, e.site, e.line, e.criticality,
# MAGIC   fp.will_fail_30d_prediction AS failure_prediction,
# MAGIC   ROUND(fp.will_fail_30d_confidence, 4) AS prediction_confidence,
# MAGIC   ROUND(CASE WHEN fp.will_fail_30d_prediction = 'FAIL' THEN fp.will_fail_30d_confidence
# MAGIC              ELSE 1 - fp.will_fail_30d_confidence END, 4) AS failure_probability,
# MAGIC   ROUND(LEAST(GREATEST(rul.days_to_failure_prediction, 0), 30), 1) AS predicted_days_to_failure,
# MAGIC   ROUND(fp.avg_vibration_30d, 3) AS avg_vibration_30d, ROUND(fp.max_temp_30d, 1) AS max_temp_30d,
# MAGIC   ROUND(fp.avg_oil_particles_30d) AS avg_oil_particles_30d,
# MAGIC   fp.life_pct_used, fp.days_since_last_maint, fp.corrective_wo_90d
# MAGIC FROM failure_predictions fp
# MAGIC JOIN equipment e USING (equipment_id)
# MAGIC LEFT JOIN rul_predictions rul ON rul.equipment_id = fp.equipment_id AND rul.split = 'scoring'
# MAGIC WHERE fp.split = 'scoring'
# MAGIC ORDER BY failure_probability DESC;
# MAGIC
# MAGIC -- Top 20 assets by 30-day failure probability
# MAGIC SELECT equipment_id, equipment_type, site, criticality, failure_prediction, round(failure_probability * 100, 1) AS failure_probability_pct,
# MAGIC        predicted_days_to_failure, avg_vibration_30d, max_temp_30d, avg_oil_particles_30d, life_pct_used
# MAGIC FROM gold_failure_risk ORDER BY failure_probability DESC LIMIT 20;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Top 20 assets by 30-day failure probability
# MAGIC SELECT equipment_id, equipment_type, site, criticality, failure_prediction, round(failure_probability * 100, 1) AS failure_probability_pct,
# MAGIC        predicted_days_to_failure, avg_vibration_30d, max_temp_30d, avg_oil_particles_30d, life_pct_used
# MAGIC FROM gold_failure_risk ORDER BY failure_probability DESC LIMIT 20) SELECT `equipment_id`,SUM(`failure_probability_pct`) `column_6457685116`,`criticality` FROM q GROUP BY `equipment_id`,`criticality`

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.5 Check accuracy in MLflow — hold-out precision, recall and F1
# MAGIC Two checks, both logged to the notebook's **MLflow experiment**:
# MAGIC 1. **Hold-out:** the last two months' snapshots were scored with their labels hidden. They're compared with what actually happened to compute **precision, recall, F1 and AUC** (with `FAIL` as the positive class), plus the **mean absolute error** of the days-to-failure prediction.
# MAGIC 2. **The planted upcoming failures:** `ground_truth` holds 10 assets that are degrading right now and fail in the next 3–18 days (`event_type = 'failure'`, future `event_date`). How many does today's prediction flag as `FAIL`, and how many are in the top 20?
# MAGIC
# MAGIC The answer key also becomes a **versioned evaluation dataset in Unity Catalog** (`failure_prediction_eval`). `mlflow.genai.evaluate` runs a **traced** `predict_fn` that looks each asset up in `failure_predictions`, so every prediction is a trace you can open. The run's *Artifacts* tab has the ROC curve and the confusion matrix.

# COMMAND ----------

# DBTITLE 1,1.5 MLflow — failure prediction precision / recall / F1 (hold-out + planted upcoming failures)
# Answer key: the hold-out precision / recall / F1 / AUC compare with actual work orders; only the planted-upcoming-failures
# check reads ground_truth (event_type 'failure' with a future event_date).
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.8), or skip this cell.
import mlflow, numpy as np, pandas as pd, matplotlib.pyplot as plt
from mlflow.genai.scorers import scorer
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, f1_score, precision_score, recall_score, roc_auc_score
hold = spark.sql("""SELECT equipment_id, CAST(snapshot_date AS STRING) AS snapshot_date, actual_will_fail_30d = 'FAIL' AS y, will_fail_30d_prediction = 'FAIL' AS yhat,
                           CASE WHEN will_fail_30d_prediction = 'FAIL' THEN will_fail_30d_confidence ELSE 1 - will_fail_30d_confidence END AS p
                    FROM failure_predictions WHERE split = 'hold-out'""").toPandas()
upc = spark.sql("""SELECT g.equipment_id, r.failure_prediction, r.failure_probability, r.rk <= 20 AS in_top_20, datediff(g.event_date, current_date()) AS days_until_failure
                   FROM ground_truth g JOIN (SELECT *, row_number() OVER (ORDER BY failure_probability DESC) AS rk FROM gold_failure_risk) r USING (equipment_id)
                   WHERE g.event_type = 'failure' AND g.event_date > current_date()""").toPandas()
rul = spark.sql("SELECT avg(abs(days_to_failure_prediction - actual_days_to_failure)) AS mae, count(*) AS n FROM rul_predictions WHERE split = 'hold-out' AND actual_days_to_failure IS NOT NULL").first()

# 1) The answer key as a versioned evaluation dataset in Unity Catalog: hold-out outcomes + the planted upcoming failures
records = [{"inputs": {"equipment_id": r.equipment_id, "snapshot": r.snapshot_date}, "expectations": {"will_fail_30d": "FAIL" if r.y else "OK"}} for r in hold.itertuples()]
records += [{"inputs": {"equipment_id": r.equipment_id, "snapshot": "today"}, "expectations": {"will_fail_30d": "FAIL"}} for r in upc.itertuples()]
dataset = eval_dataset("failure_prediction_eval", records)

# 2) A traced predict_fn: what ai_predict_class said for each asset and snapshot (parameter names match the dataset's inputs)
PRED = {(r.equipment_id, r.snapshot_date): ("FAIL" if r.yhat else "OK", float(r.p)) for r in hold.itertuples()}
PRED.update({(r.equipment_id, "today"): (r.failure_prediction, float(r.failure_probability)) for r in upc.itertuples()})
@mlflow.trace(span_type="RETRIEVER")
def predict_fn(equipment_id, snapshot):
    label, p = PRED.get((equipment_id, snapshot), ("OK", 0.0))
    return {"will_fail_30d": label, "failure_probability": round(p, 4)}
@scorer
def correct_label(outputs, expectations):
    return outputs["will_fail_30d"] == expectations["will_fail_30d"]
@scorer
def flagged_fail(outputs):
    """Did ai_predict_class flag this asset as FAIL? (Compare with correct_label to see hits and false alarms.)"""
    return outputs["will_fail_30d"] == "FAIL"

y, yhat = hold.y.astype(int), hold.yhat.astype(int)
metrics = {"holdout_precision": precision_score(y, yhat, zero_division=0), "holdout_recall": recall_score(y, yhat, zero_division=0),
           "holdout_f1": f1_score(y, yhat, zero_division=0), "holdout_auc": roc_auc_score(y, hold.p) if y.nunique() > 1 else float("nan"),
           "holdout_failure_rate_pct": 100 * y.mean(), "rul_mae_days": float(rul.mae or float("nan")),
           "upcoming_planted": len(upc), "upcoming_predicted_fail": int((upc.failure_prediction == "FAIL").sum()), "upcoming_in_top_20": int(upc.in_top_20.sum())}
experiment()
with mlflow.start_run(run_name="1.5 ai_predict_class failure (30 days) — hold-out + planted upcoming failures") as run:
    mlflow.log_params({"function": "ai_predict_class + ai_predict_value", "target": "will_fail_30d / days_to_failure",
                       "holdout": "the 2 most recent monthly snapshots", "positive_class": "FAIL"})
    res = mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[correct_label, flagged_fail])
    mlflow.log_metrics({k: round(float(v), 4) for k, v in metrics.items()})
    if y.nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        RocCurveDisplay.from_predictions(y, hold.p, ax=axes[0], name="ai_predict_class")
        ConfusionMatrixDisplay.from_predictions(y, yhat, ax=axes[1], display_labels=["OK", "FAIL"], colorbar=False)
        axes[0].set_title("ROC curve (hold-out)"); axes[1].set_title("Confusion matrix (hold-out)")
        fig.tight_layout(); mlflow.log_figure(fig, "evaluation/failure_holdout_curves.png"); plt.close(fig)
    mlflow.log_table(upc, "evaluation/planted_upcoming_failures.json")
    show_run(run, "Failure prediction: hold-out + upcoming failures")
display(pd.DataFrame([{k: round(float(v), 3) for k, v in metrics.items()}]))
display(upc.sort_values("failure_probability", ascending=False))
print(f"Hold-out: precision {metrics['holdout_precision']:.2f} · recall {metrics['holdout_recall']:.2f} · F1 {metrics['holdout_f1']:.2f} · AUC {metrics['holdout_auc']:.2f} "
      f"· days-to-failure error ±{metrics['rul_mae_days']:.1f} days")
print(f"Planted upcoming failures: {metrics['upcoming_predicted_fail']} of {len(upc)} predicted FAIL today · {metrics['upcoming_in_top_20']} of {len(upc)} in the top 20 by failure probability")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1.6 💬 Ask Genie: failure risk
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,1.6 💬 Ask Genie
ask("Which equipment is most likely to fail in the next 30 days?", before=("Section 1 (features, two AI Function calls and the gold table)", 135))

# COMMAND ----------

# DBTITLE 1,1.7 💬 Ask Genie
ask("Show me all critical equipment with failure probability above 80%")

# COMMAND ----------

# DBTITLE 1,1.8 💬 Ask Genie
ask("What's the predicted remaining useful life for CNC machines at Site A?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1.9 🛠 Try it yourself
# MAGIC In **step 1.2**, remove `'max_vibration_30d'` and `'max_oil_particles_30d'` from `feature_cols` and re-run **steps 1.2, 1.4 and 1.5**. How many of the 10 planted upcoming failures are still caught? Peaks matter more than averages for a failing bearing, and the experiment keeps both runs side by side.

# COMMAND ----------

# DBTITLE 1,1.10 The tables built so far, in Unity Catalog
show_uc_cards(title="Section 1 done: every table in the schema so far")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Sensor anomaly detection: are any sensors showing abnormal readings right now?
# MAGIC
# MAGIC `ai_detect_anomalies` learns each asset's **own** normal pattern from its history (`group_col => 'equipment_id'`, one series per asset), with trend, daily cycles and noise, and flags readings outside the expected band. It works per asset, so a vibration of 6 mm/s is fine on a press and alarming on a conveyor.
# MAGIC
# MAGIC | Step | Metric | Detail |
# MAGIC |---|---|---|
# MAGIC | 2.1 | Vibration | 12 months of 4-hourly readings as context; **score only the last 7 days** |
# MAGIC | 2.2 | Temperature | The same, with **site ambient (shop-floor) temperature as a covariate**, so a hot summer afternoon isn't an anomaly |
# MAGIC | 2.3 | Oil particle count | Contamination and seal failures |
# MAGIC | 2.4 | Write **`gold_sensor_anomalies`**: every anomalous reading, with expected value and bounds | SQL |
# MAGIC | 2.5 | How many planted anomalies were caught, and how many false alarms? | **MLflow** |
# MAGIC
# MAGIC **Why `only_last_n => 42`:** score only the most recent 7 days of 4-hourly readings (6 per day × 7 = 42) while keeping the full 12 months as context. The first 8 rows of each series are always context only (their bounds and score are `NULL` and `is_anomaly` is `FALSE`). Each series has about 2,200 rows, well under the 8,192-row limit, and only assets with **at least 90 days of readings** are scored.
# MAGIC
# MAGIC These steps run on Databricks SQL, so each cell sends its SQL to your SQL warehouse exactly as written. *Fallback: if the Predictive AI Functions preview isn't enabled, a rolling 30-day baseline runs instead (`method` column).*

# COMMAND ----------

# DBTITLE 1,2.1 ai_detect_anomalies — vibration, per asset (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: each of the last 42 readings vs the same asset's previous 30 days; flag |z| above a cut-off set by anomaly_threshold
    CREATE OR REPLACE TABLE vibration_anomalies AS
    WITH base AS (
      SELECT equipment_id, avg(vibration_mm_s) AS mu, stddev(vibration_mm_s) AS sd FROM sensor_readings
      WHERE reading_ts >= current_date() - INTERVAL 37 DAYS AND reading_ts < current_date() - INTERVAL 7 DAYS GROUP BY ALL
    ), recent AS (
      SELECT * FROM (SELECT equipment_id, reading_ts, vibration_mm_s, row_number() OVER (PARTITION BY equipment_id ORDER BY reading_ts DESC) AS rn
                     FROM sensor_readings WHERE reading_ts >= current_date() - INTERVAL 8 DAYS) WHERE rn <= 42
    )
    SELECT r.equipment_id, r.reading_ts, r.vibration_mm_s, b.mu AS expected, b.mu - (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS lower_bound,
           b.mu + (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS upper_bound, least(1.0, abs(r.vibration_mm_s - b.mu) / (8 * b.sd)) AS anomaly_score,
           abs(r.vibration_mm_s - b.mu) > (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS is_anomaly, 'rolling 30-day baseline (fallback)' AS method
    FROM recent r JOIN base b USING (equipment_id);
  END;

  CREATE OR REPLACE TABLE vibration_anomalies AS
  SELECT a.*, 'ai_detect_anomalies' AS method
  FROM ai_detect_anomalies(
    TABLE(
      SELECT equipment_id, reading_ts, vibration_mm_s
      FROM sensor_readings
      WHERE reading_ts >= current_date() - INTERVAL 12 MONTHS
        AND equipment_id IN (SELECT equipment_id FROM sensor_readings GROUP BY 1 HAVING min(reading_ts) <= current_date() - INTERVAL 90 DAYS)
    ),
    time_col          => 'reading_ts',
    value_col         => 'vibration_mm_s',
    group_col         => 'equipment_id',
    anomaly_threshold => anomaly_threshold,
    only_last_n       => 42      -- last 7 days of 4-hourly readings (6/day × 7 days)
  ) a;
END;
""", anomaly_threshold=("DOUBLE", num("anomaly_threshold", 0.95)))
display(spark.sql("SELECT method, count(*) AS readings_scored, count_if(is_anomaly) AS anomalies, count(DISTINCT CASE WHEN is_anomaly THEN equipment_id END) AS assets FROM vibration_anomalies GROUP BY method"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2 Temperature, with ambient temperature as a covariate
# MAGIC **Duplicate-timestamp guard:** `ai_detect_anomalies` needs **unique timestamps** within each series. Joining readings to `production_runs` by date could repeat a timestamp if a machine had several runs that day, and turbines, pumps or conveyors have no runs at all. So the covariate is **pre-aggregated** to one shop-floor temperature **per site per day** (`AVG(ambient_temp_c)`) and joined by site and date. Every reading gets exactly one value.

# COMMAND ----------

# DBTITLE 1,2.2 ai_detect_anomalies — temperature with site ambient as covariate (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: rolling 30-day baseline on temperature, adjusted for the site's ambient temperature
    CREATE OR REPLACE TABLE temperature_anomalies AS
    WITH amb AS (SELECT e.site, p.run_date, avg(p.ambient_temp_c) AS ambient_temp_c FROM production_runs p JOIN equipment e USING (equipment_id) GROUP BY ALL),
    x AS (SELECT s.equipment_id, s.reading_ts, s.temperature_c, a.ambient_temp_c, s.temperature_c - 0.35 * a.ambient_temp_c AS adj
          FROM sensor_readings s JOIN equipment e USING (equipment_id) JOIN amb a ON a.site = e.site AND a.run_date = CAST(s.reading_ts AS DATE)
          WHERE s.reading_ts >= current_date() - INTERVAL 37 DAYS),
    base AS (SELECT equipment_id, avg(adj) AS mu, stddev(adj) AS sd FROM x WHERE reading_ts < current_date() - INTERVAL 7 DAYS GROUP BY ALL),
    recent AS (SELECT * FROM (SELECT x.*, row_number() OVER (PARTITION BY equipment_id ORDER BY reading_ts DESC) AS rn FROM x) WHERE rn <= 42)
    SELECT r.equipment_id, r.reading_ts, r.temperature_c, r.ambient_temp_c, b.mu + 0.35 * r.ambient_temp_c AS expected,
           b.mu + 0.35 * r.ambient_temp_c - (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS lower_bound,
           b.mu + 0.35 * r.ambient_temp_c + (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS upper_bound,
           least(1.0, abs(r.adj - b.mu) / (8 * b.sd)) AS anomaly_score, abs(r.adj - b.mu) > (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS is_anomaly,
           'rolling 30-day baseline (fallback)' AS method
    FROM recent r JOIN base b USING (equipment_id);
  END;

  CREATE OR REPLACE TABLE temperature_anomalies AS
  SELECT a.*, 'ai_detect_anomalies' AS method
  FROM ai_detect_anomalies(
    TABLE(
      WITH site_ambient AS (   -- one shop-floor temperature per site per day: no duplicate timestamps
        SELECT e.site, p.run_date, AVG(p.ambient_temp_c) AS ambient_temp_c
        FROM production_runs p JOIN equipment e USING (equipment_id)
        GROUP BY e.site, p.run_date
      )
      SELECT s.equipment_id, s.reading_ts, s.temperature_c,
             a.ambient_temp_c   -- covariate: shop-floor temperature explains some of the variation
      FROM sensor_readings s
      JOIN equipment e USING (equipment_id)
      JOIN site_ambient a ON a.site = e.site AND a.run_date = CAST(s.reading_ts AS DATE)
      WHERE s.reading_ts >= current_date() - INTERVAL 12 MONTHS
        AND s.equipment_id IN (SELECT equipment_id FROM sensor_readings GROUP BY 1 HAVING min(reading_ts) <= current_date() - INTERVAL 90 DAYS)
    ),
    time_col          => 'reading_ts',
    value_col         => 'temperature_c',
    group_col         => 'equipment_id',
    covariate_col     => 'ambient_temp_c',
    anomaly_threshold => anomaly_threshold,
    only_last_n       => 42
  ) a;
END;
""", anomaly_threshold=("DOUBLE", num("anomaly_threshold", 0.95)))
display(spark.sql("SELECT method, count(*) AS readings_scored, count_if(is_anomaly) AS anomalies, count(DISTINCT CASE WHEN is_anomaly THEN equipment_id END) AS assets FROM temperature_anomalies GROUP BY method"))

# COMMAND ----------

# DBTITLE 1,2.3 ai_detect_anomalies — oil particle count (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: rolling 30-day baseline on oil particles
    CREATE OR REPLACE TABLE oil_anomalies AS
    WITH base AS (
      SELECT equipment_id, avg(oil_particle_count) AS mu, stddev(oil_particle_count) AS sd FROM sensor_readings
      WHERE reading_ts >= current_date() - INTERVAL 37 DAYS AND reading_ts < current_date() - INTERVAL 7 DAYS GROUP BY ALL
    ), recent AS (
      SELECT * FROM (SELECT equipment_id, reading_ts, CAST(oil_particle_count AS DOUBLE) AS oil_particle_count,
                            row_number() OVER (PARTITION BY equipment_id ORDER BY reading_ts DESC) AS rn
                     FROM sensor_readings WHERE reading_ts >= current_date() - INTERVAL 8 DAYS) WHERE rn <= 42
    )
    SELECT r.equipment_id, r.reading_ts, r.oil_particle_count, b.mu AS expected, b.mu - (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS lower_bound,
           b.mu + (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS upper_bound, least(1.0, abs(r.oil_particle_count - b.mu) / (8 * b.sd)) AS anomaly_score,
           abs(r.oil_particle_count - b.mu) > (3 + 10 * (anomaly_threshold - 0.9)) * b.sd AS is_anomaly, 'rolling 30-day baseline (fallback)' AS method
    FROM recent r JOIN base b USING (equipment_id);
  END;

  CREATE OR REPLACE TABLE oil_anomalies AS
  SELECT a.*, 'ai_detect_anomalies' AS method
  FROM ai_detect_anomalies(
    TABLE(
      SELECT equipment_id, reading_ts,
             CAST(oil_particle_count AS DOUBLE) AS oil_particle_count
      FROM sensor_readings
      WHERE reading_ts >= current_date() - INTERVAL 12 MONTHS
        AND equipment_id IN (SELECT equipment_id FROM sensor_readings GROUP BY 1 HAVING min(reading_ts) <= current_date() - INTERVAL 90 DAYS)
    ),
    time_col          => 'reading_ts',
    value_col         => 'oil_particle_count',
    group_col         => 'equipment_id',
    anomaly_threshold => anomaly_threshold,
    only_last_n       => 42
  ) a;
END;
""", anomaly_threshold=("DOUBLE", num("anomaly_threshold", 0.95)))
display(spark.sql("SELECT method, count(*) AS readings_scored, count_if(is_anomaly) AS anomalies, count(DISTINCT CASE WHEN is_anomaly THEN equipment_id END) AS assets FROM oil_anomalies GROUP BY method"))

# COMMAND ----------

# DBTITLE 1,2.4 Write gold_sensor_anomalies — every anomalous reading in the last 7 days
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_sensor_anomalies AS
# MAGIC SELECT a.*, e.equipment_type, e.site, e.criticality FROM (
# MAGIC   SELECT equipment_id, reading_ts, 'vibration' AS metric, vibration_mm_s AS observed_value, expected AS expected_value,
# MAGIC          lower_bound, upper_bound, anomaly_score, is_anomaly, method
# MAGIC   FROM vibration_anomalies WHERE is_anomaly = TRUE
# MAGIC   UNION ALL
# MAGIC   SELECT equipment_id, reading_ts, 'temperature' AS metric, temperature_c AS observed_value, expected,
# MAGIC          lower_bound, upper_bound, anomaly_score, is_anomaly, method
# MAGIC   FROM temperature_anomalies WHERE is_anomaly = TRUE
# MAGIC   UNION ALL
# MAGIC   SELECT equipment_id, reading_ts, 'oil_particles' AS metric, oil_particle_count AS observed_value, expected,
# MAGIC          lower_bound, upper_bound, anomaly_score, is_anomaly, method
# MAGIC   FROM oil_anomalies WHERE is_anomaly = TRUE
# MAGIC ) a JOIN equipment e USING (equipment_id);
# MAGIC
# MAGIC -- Anomalous readings in the last 7 days, by site and metric
# MAGIC SELECT site, metric, count(*) AS anomalous_readings, count(DISTINCT equipment_id) AS assets
# MAGIC FROM gold_sensor_anomalies GROUP BY site, metric ORDER BY site, metric;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Anomalous readings in the last 7 days, by site and metric
# MAGIC SELECT site, metric, count(*) AS anomalous_readings, count(DISTINCT equipment_id) AS assets
# MAGIC FROM gold_sensor_anomalies GROUP BY site, metric ORDER BY site, metric) SELECT `site`,SUM(`anomalous_readings`) `column_7853368578`,`metric` FROM q GROUP BY `site`,`metric`

# COMMAND ----------

# DBTITLE 1,2.4b The assets with the most anomalies this week
# MAGIC %sql
# MAGIC SELECT equipment_id, equipment_type, site, criticality, concat_ws(', ', sort_array(collect_set(metric))) AS metrics,
# MAGIC        count(*) AS anomalous_readings, round(max(observed_value / nullif(expected_value, 0)), 1) AS worst_vs_expected_x,
# MAGIC        max(reading_ts) AS latest, any_value(method) AS method
# MAGIC FROM gold_sensor_anomalies GROUP BY ALL ORDER BY anomalous_readings DESC, worst_vs_expected_x DESC LIMIT 15;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.5 Check accuracy in MLflow — detection rate and false alarms
# MAGIC `ground_truth` holds **14 sudden anomalies in the last 7 days** (`event_type = 'anomaly'`). A planted anomaly is **detected** if `gold_sensor_anomalies` flags that asset within a day of it (and on the **right metric** for the stricter count). A flagged asset-day is a **false alarm** if nothing explains it: no planted sudden anomaly, no failure or quality drift under way on that asset, and no breakdown work order in the 7 days after the alert. The run logs the **detection rate**, the **false-alarm share** of flagged asset-days and the **false-positive rate** across all scored readings. The evaluation dataset `anomaly_detection_eval` holds one record per planted anomaly.

# COMMAND ----------

# DBTITLE 1,2.5 MLflow — anomaly detection rate and false-positive rate
# Answer key: reads ground_truth (event_type 'anomaly' = confirmed sensor events in the last 7 days; 'failure' and 'quality_drift'
# rule out false alarms).
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.8), or skip this cell.
gt_anom = spark.sql("""
SELECT g.equipment_id, CAST(g.event_date AS STRING) AS event_date, g.detail AS metric,
       EXISTS (SELECT 1 FROM gold_sensor_anomalies a WHERE a.equipment_id = g.equipment_id AND abs(datediff(CAST(a.reading_ts AS DATE), g.event_date)) <= 1) AS detected,
       EXISTS (SELECT 1 FROM gold_sensor_anomalies a WHERE a.equipment_id = g.equipment_id AND a.metric = g.detail
               AND abs(datediff(CAST(a.reading_ts AS DATE), g.event_date)) <= 1) AS detected_right_metric
FROM ground_truth g WHERE g.event_type = 'anomaly' AND g.event_date >= date_sub(current_date(), 7)""").toPandas()
flagged = spark.sql("""
SELECT a.equipment_id, CAST(a.reading_ts AS DATE) AS d,
       EXISTS (SELECT 1 FROM ground_truth g WHERE g.equipment_id = a.equipment_id AND (
           (g.event_type = 'anomaly' AND abs(datediff(CAST(a.reading_ts AS DATE), g.event_date)) <= 1)
        OR (g.event_type = 'failure' AND g.event_date > current_date())          -- degrading now: an early warning, not a false alarm
        OR (g.event_type = 'quality_drift' AND g.event_date <= CAST(a.reading_ts AS DATE) AND date_add(g.event_date, 21) >= CAST(a.reading_ts AS DATE))))
       OR EXISTS (SELECT 1 FROM maintenance_logs m WHERE m.equipment_id = a.equipment_id AND m.work_type IN ('Corrective', 'Emergency')   -- a breakdown followed
                  AND m.opened_date BETWEEN CAST(a.reading_ts AS DATE) AND date_add(CAST(a.reading_ts AS DATE), 7)) AS explained
FROM gold_sensor_anomalies a""").toPandas()
flags = flagged.groupby(["equipment_id", "d"], as_index=False).explained.max()          # one row per flagged asset-day
scored = spark.sql("""SELECT (SELECT count(*) FROM vibration_anomalies WHERE lower_bound IS NOT NULL) + (SELECT count(*) FROM temperature_anomalies WHERE lower_bound IS NOT NULL)
                             + (SELECT count(*) FROM oil_anomalies WHERE lower_bound IS NOT NULL) AS n""").first().n
fp_readings = int((~flagged.explained).sum())                                           # flagged readings no planted event explains

dataset = eval_dataset("anomaly_detection_eval", [
    {"inputs": {"equipment_id": r.equipment_id, "event_date": r.event_date}, "expectations": {"metric": r.metric, "is_anomaly": True}} for r in gt_anom.itertuples()])
FOUND = {(r.equipment_id, r.event_date): (bool(r.detected), bool(r.detected_right_metric)) for r in gt_anom.itertuples()}
@mlflow.trace(span_type="RETRIEVER")
def predict_fn(equipment_id, event_date):
    hit, right = FOUND.get((equipment_id, event_date), (False, False))
    return {"is_anomaly": hit, "right_metric": right}
@scorer
def detected(outputs, expectations):
    return outputs["is_anomaly"] == expectations["is_anomaly"]
@scorer
def detected_on_right_metric(outputs):
    return outputs["right_metric"]

m = {"planted_anomalies_last_7d": len(gt_anom), "detection_rate_pct": 100 * gt_anom.detected.mean() if len(gt_anom) else float("nan"),
     "detection_rate_right_metric_pct": 100 * gt_anom.detected_right_metric.mean() if len(gt_anom) else float("nan"),
     "flagged_asset_days": len(flags), "false_alarm_share_pct": 100 * (1 - flags.explained.mean()) if len(flags) else 0.0,
     "false_positive_rate_pct": 100 * fp_readings / max(scored, 1)}
experiment()
with mlflow.start_run(run_name="2.5 ai_detect_anomalies — detection rate vs planted anomalies (last 7 days)") as run:
    mlflow.log_params({"function": "ai_detect_anomalies", "metrics": "vibration, temperature (ambient covariate), oil_particles",
                       "anomaly_threshold": num("anomaly_threshold", 0.95), "only_last_n": 42,
                       "method": spark.sql("SELECT concat_ws(', ', collect_set(method)) FROM gold_sensor_anomalies").first()[0]})
    mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[detected, detected_on_right_metric])
    mlflow.log_metrics({k: round(float(v), 3) for k, v in m.items()})
    mlflow.log_table(gt_anom, "evaluation/planted_anomalies.json")
    show_run(run, "Anomaly detection vs planted anomalies")
display(pd.DataFrame([{k: round(float(v), 1) for k, v in m.items()}]))
print(f"Caught {int(gt_anom.detected.sum())} of {len(gt_anom)} planted anomalies in the last 7 days ({int(gt_anom.detected_right_metric.sum())} on the right sensor) · "
      f"{100 - m['false_alarm_share_pct']:.0f}% of flagged asset-days are explained by a planted event · false-positive rate {m['false_positive_rate_pct']:.2f}% of scored readings")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.6 💬 Ask Genie: sensor anomalies
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,2.6 💬 Ask Genie
ask("Which equipment has the most anomalies this week?", before=("Section 2 (three anomaly runs and the gold table)", 20))

# COMMAND ----------

# DBTITLE 1,2.7 💬 Ask Genie
ask("Show me the vibration anomaly history for equipment TURB-042")

# COMMAND ----------

# DBTITLE 1,2.8 💬 Ask Genie
ask("Are there any equipment with anomalies in multiple sensors at the same time?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.9 🛠 Try it yourself
# MAGIC Set **`anomaly_threshold`** to `0.99`, re-run **S.2**, then **steps 2.1–2.5**. Do you still catch every planted spike? How many false alarms disappear? That trade-off is the dial a reliability engineer tunes per plant.

# COMMAND ----------

# DBTITLE 1,2.10 The tables built so far, in Unity Catalog
show_uc_cards(title="Section 2 done: every table in the schema so far")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Scrap rate prediction and quality drivers: which upcoming runs are at risk, and what's driving scrap?
# MAGIC
# MAGIC | Step | What happens | Capability |
# MAGIC |---|---|---|
# MAGIC | 3.1 | **Features per production run**: machine, SKU, raw-material lot, operator, shift, conditions, plus the machine's trailing 7-day vibration, temperature, life used, scrap rate, **inspection pass rate** and **dimensional deviation**, and days since last maintenance | SQL → `production_features` |
# MAGIC | 3.2 | **Predict high scrap** (scrap > 5%) and the **scrap rate** for the scheduled runs (next 7 days) and a hold-out (the last 14 days) | `ai_predict_class` · `ai_predict_value` |
# MAGIC | 3.3 | **Explain the scrap-rate change**: last 30 days vs the 30 days before | `ai_top_drivers` |
# MAGIC | 3.4 | Write the gold **`gold_scrap_risk`** | SQL |
# MAGIC | 3.5 | How good are the predictions, and did `ai_top_drivers` find the planted causes? | **MLflow** |

# COMMAND ----------

# DBTITLE 1,3.1 Engineer run features — trailing sensor, scrap and inspection stats (silver production_features)
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE production_features AS
# MAGIC WITH daily_sensor AS (   -- one row per machine per day
# MAGIC   SELECT equipment_id, CAST(reading_ts AS DATE) AS d, avg(vibration_mm_s) AS vib, avg(temperature_c) AS temp, max(runtime_hours) AS runtime
# MAGIC   FROM sensor_readings GROUP BY ALL
# MAGIC ), sensor_7d AS (        -- 7-day trailing sensor stats per machine, as of each date
# MAGIC   SELECT s.equipment_id, s.d AS as_of_date,
# MAGIC          avg(s.vib) OVER w AS avg_vibration_7d, avg(s.temp) OVER w AS avg_temp_7d, s.runtime / e.rated_hours AS life_pct_used
# MAGIC   FROM daily_sensor s JOIN equipment e USING (equipment_id)
# MAGIC   WINDOW w AS (PARTITION BY s.equipment_id ORDER BY unix_date(s.d) RANGE BETWEEN 6 PRECEDING AND CURRENT ROW)
# MAGIC ), runs AS (
# MAGIC   SELECT p.*, i.pass_fail,
# MAGIC          greatest(abs(i.dimension_1_mm - i.dimension_1_spec) / i.dimension_1_tol, abs(i.dimension_2_mm - i.dimension_2_spec) / i.dimension_2_tol) AS dim_deviation
# MAGIC   FROM production_runs p LEFT JOIN inspection_results i USING (run_id)
# MAGIC ), trailing AS (         -- the machine's previous 7 days of runs: scrap rate, inspection pass rate, dimensional deviation (share of tolerance)
# MAGIC   SELECT run_id,
# MAGIC          avg(scrap_rate) OVER w AS recent_scrap_rate_7d,
# MAGIC          avg(CASE pass_fail WHEN 'PASS' THEN 1.0 WHEN 'FAIL' THEN 0.0 END) OVER w AS inspection_pass_rate_7d,
# MAGIC          avg(dim_deviation) OVER w AS dimensional_deviation_7d
# MAGIC   FROM runs
# MAGIC   WINDOW w AS (PARTITION BY equipment_id ORDER BY unix_date(run_date) RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING)
# MAGIC ), last_maint AS (
# MAGIC   SELECT p.run_id, datediff(p.run_date, max(m.closed_date)) AS days_since_last_maint
# MAGIC   FROM production_runs p LEFT JOIN maintenance_logs m ON m.equipment_id = p.equipment_id AND m.closed_date < p.run_date
# MAGIC   GROUP BY p.run_id, p.run_date
# MAGIC )
# MAGIC SELECT
# MAGIC   pr.run_id, pr.equipment_id, pr.run_date, pr.shift, pr.operator_id,
# MAGIC   pr.product_sku, pr.material_lot,
# MAGIC   pr.cycle_time_sec, pr.setup_time_min, pr.ambient_temp_c, pr.humidity_pct,
# MAGIC   e.equipment_type, e.site, e.line,
# MAGIC   round(ss.avg_vibration_7d, 3) AS avg_vibration_7d, round(ss.avg_temp_7d, 2) AS avg_temp_7d,
# MAGIC   round(ss.life_pct_used, 3) AS life_pct_used, coalesce(lm.days_since_last_maint, 9999) AS days_since_last_maint,
# MAGIC   round(t.recent_scrap_rate_7d, 4) AS recent_scrap_rate_7d,
# MAGIC   round(t.inspection_pass_rate_7d, 3) AS inspection_pass_rate_7d, round(t.dimensional_deviation_7d, 3) AS dimensional_deviation_7d,
# MAGIC   pr.scrap_rate,
# MAGIC   -- TARGET: NULL for runs still to come, filled for completed runs
# MAGIC   CASE WHEN pr.scrap_rate IS NOT NULL THEN CASE WHEN pr.scrap_rate > 0.05 THEN 'TRUE' ELSE 'FALSE' END END AS high_scrap,
# MAGIC   CASE WHEN pr.run_date >= current_date() THEN 'scheduled'
# MAGIC        WHEN pr.run_date >= date_sub(current_date(), 14) THEN 'hold-out' ELSE 'training' END AS split
# MAGIC FROM production_runs pr
# MAGIC JOIN equipment e USING (equipment_id)
# MAGIC -- sensor stats as of the day before the run (yesterday, for scheduled runs): nothing from the run itself leaks in
# MAGIC LEFT JOIN sensor_7d ss ON ss.equipment_id = pr.equipment_id AND ss.as_of_date = least(date_sub(pr.run_date, 1), date_sub(current_date(), 1))
# MAGIC LEFT JOIN trailing t USING (run_id)
# MAGIC LEFT JOIN last_maint lm USING (run_id)
# MAGIC WHERE pr.run_date >= add_months(current_date(), -12);
# MAGIC
# MAGIC SELECT split, count(*) AS runs, count_if(high_scrap = 'TRUE') AS high_scrap_runs, round(avg(scrap_rate) * 100, 2) AS avg_scrap_rate_pct,
# MAGIC        round(avg(inspection_pass_rate_7d) * 100, 1) AS inspection_pass_rate_pct
# MAGIC FROM production_features GROUP BY split ORDER BY split;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.2 Predict scrap risk and scrap rate — `ai_predict_class` and `ai_predict_value`
# MAGIC Both calls use the same features. Runs from the **last 14 days** are the **hold-out**: their outcome is hidden, so step 3.5 can check the predictions against what really happened. **Scheduled runs** (today and the next 6 days) are what the planners act on. `ai_predict_class` predicts the label (`high_scrap` = `'TRUE'` / `'FALSE'`), and `ai_predict_value` predicts the scrap rate itself (`production_features_for_value` in the spec, done here as the same table with `scrap_rate` as the target). High-cardinality IDs such as `material_lot` and `operator_id` are passed as **strings**, so a bad lot or a struggling operator is learned by exact value.

# COMMAND ----------

# DBTITLE 1,3.2 ai_predict_class (high scrap) and ai_predict_value (scrap rate)
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE scrap_predictions AS
# MAGIC SELECT * FROM ai_predict_class(
# MAGIC   input => TABLE(
# MAGIC     SELECT * EXCEPT (high_scrap, scrap_rate), high_scrap AS actual_high_scrap,
# MAGIC            CASE WHEN split = 'training' THEN high_scrap END AS high_scrap
# MAGIC     FROM production_features
# MAGIC   ),
# MAGIC   target_col => 'high_scrap',
# MAGIC   feature_cols => ARRAY(
# MAGIC     'equipment_type', 'product_sku', 'material_lot', 'shift', 'operator_id',
# MAGIC     'avg_vibration_7d', 'cycle_time_sec', 'setup_time_min',
# MAGIC     'ambient_temp_c', 'humidity_pct', 'life_pct_used',
# MAGIC     'days_since_last_maint', 'recent_scrap_rate_7d',
# MAGIC     'inspection_pass_rate_7d', 'dimensional_deviation_7d'
# MAGIC   ),
# MAGIC   seed => 42
# MAGIC );
# MAGIC
# MAGIC CREATE OR REPLACE TABLE scrap_rate_predictions AS
# MAGIC SELECT * FROM ai_predict_value(
# MAGIC   input => TABLE(
# MAGIC     SELECT * EXCEPT (high_scrap, scrap_rate), scrap_rate AS actual_scrap_rate,
# MAGIC            CASE WHEN split = 'training' THEN scrap_rate END AS scrap_rate
# MAGIC     FROM production_features
# MAGIC   ),
# MAGIC   target_col => 'scrap_rate',
# MAGIC   feature_cols => ARRAY(
# MAGIC     'equipment_type', 'product_sku', 'material_lot', 'shift',
# MAGIC     'avg_vibration_7d', 'avg_temp_7d', 'cycle_time_sec',
# MAGIC     'setup_time_min', 'ambient_temp_c', 'humidity_pct',
# MAGIC     'life_pct_used', 'days_since_last_maint',
# MAGIC     'recent_scrap_rate_7d', 'inspection_pass_rate_7d', 'dimensional_deviation_7d'
# MAGIC   ),
# MAGIC   seed => 42
# MAGIC );
# MAGIC
# MAGIC SELECT p.split, count(*) AS runs, count_if(p.high_scrap_prediction = 'TRUE') AS predicted_high_scrap,
# MAGIC        count_if(p.actual_high_scrap = 'TRUE') AS actual_high_scrap, round(avg(v.scrap_rate_prediction) * 100, 2) AS avg_predicted_scrap_pct
# MAGIC FROM scrap_predictions p JOIN scrap_rate_predictions v USING (run_id) GROUP BY p.split ORDER BY p.split;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.3 Explain the scrap-rate change — `ai_top_drivers`
# MAGIC Is scrap up because of one machine, one lot, one operator, or everything at once? `ai_top_drivers` compares a **test** group with a **control** group across every combination of the dimensions and returns the segments that explain the change in the metric (`aggregation => 'avg'` of `scrap_rate`). Here the test group is the **last 30 days** and the control group is **the 30 days before** (rolling windows, so the comparison never lands on a half-empty calendar month). `is_test` must be a boolean column; rows where it's `NULL` are dropped. The function runs on Databricks SQL, so the cell sends it to your SQL warehouse. Its raw output lands in `scrap_drivers_raw` and is then shaped into `scrap_drivers`.

# COMMAND ----------

# DBTITLE 1,3.3 ai_top_drivers — what drives the scrap-rate change? (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
CREATE OR REPLACE TABLE scrap_drivers_raw AS
SELECT * FROM ai_top_drivers(
  input => TABLE(
    SELECT e.equipment_type, p.product_sku, p.material_lot, p.shift, p.operator_id, e.site, e.line, p.scrap_rate,
           CASE WHEN p.run_date >= date_sub(current_date(), 30) THEN TRUE
                WHEN p.run_date >= date_sub(current_date(), 60) THEN FALSE END AS is_test
    FROM production_runs p JOIN equipment e USING (equipment_id)
    WHERE p.run_date >= date_sub(current_date(), 60) AND p.run_date < current_date() AND p.scrap_rate IS NOT NULL
  ),
  metric      => 'scrap_rate',
  is_test     => 'is_test',
  dimensions  => array('equipment_type', 'product_sku', 'material_lot', 'shift', 'operator_id', 'site', 'line'),
  aggregation => 'avg'
);

CREATE OR REPLACE TABLE scrap_drivers AS
SELECT array_join(contributor, ' AND ') AS contributor, round(metric_control * 100, 2) AS scrap_rate_before_pct,
       round(metric_test * 100, 2) AS scrap_rate_now_pct, round(change * 100, 2) AS change_pts,
       round(relative_change * 100, 1) AS change_pct, round(support * 100, 1) AS share_of_runs_pct
FROM scrap_drivers_raw;
END;
""")

# COMMAND ----------

# DBTITLE 1,3.3b What drives the scrap-rate change (last 30 days vs the 30 days before)
# MAGIC %sql
# MAGIC SELECT * FROM scrap_drivers WHERE contributor <> 'all' ORDER BY abs(change_pts) DESC LIMIT 10;

# COMMAND ----------

# MAGIC %sql WITH q AS (SELECT * FROM scrap_drivers WHERE contributor <> 'all' ORDER BY abs(change_pts) DESC LIMIT 10) SELECT `contributor`,SUM(`change_pts`) `column_9440289640` FROM q GROUP BY `contributor`

# COMMAND ----------

# DBTITLE 1,3.4 Write gold_scrap_risk — scheduled runs with their scrap risk
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_scrap_risk AS
# MAGIC SELECT
# MAGIC   sp.run_id, sp.run_date, sp.equipment_id, sp.product_sku, sp.material_lot,
# MAGIC   sp.shift, sp.operator_id,
# MAGIC   e.site, e.line,
# MAGIC   sp.high_scrap_prediction AS scrap_risk,
# MAGIC   ROUND(sp.high_scrap_confidence, 4) AS risk_confidence,
# MAGIC   ROUND(CASE WHEN sp.high_scrap_prediction = 'TRUE' THEN sp.high_scrap_confidence ELSE 1 - sp.high_scrap_confidence END, 4) AS scrap_probability,
# MAGIC   ROUND(GREATEST(srv.scrap_rate_prediction, 0), 4) AS predicted_scrap_rate
# MAGIC FROM scrap_predictions sp
# MAGIC JOIN equipment e USING (equipment_id)
# MAGIC LEFT JOIN scrap_rate_predictions srv USING (run_id)
# MAGIC WHERE sp.split = 'scheduled'
# MAGIC ORDER BY scrap_probability DESC;
# MAGIC
# MAGIC -- Scheduled runs by line: how many are at high scrap risk
# MAGIC SELECT line, count(*) AS scheduled_runs, count_if(scrap_risk = 'TRUE') AS high_risk_runs, round(avg(predicted_scrap_rate) * 100, 2) AS avg_predicted_scrap_pct
# MAGIC FROM gold_scrap_risk GROUP BY line ORDER BY line;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Scheduled runs by line: how many are at high scrap risk
# MAGIC SELECT line, count(*) AS scheduled_runs, count_if(scrap_risk = 'TRUE') AS high_risk_runs, round(avg(predicted_scrap_rate) * 100, 2) AS avg_predicted_scrap_pct
# MAGIC FROM gold_scrap_risk GROUP BY line ORDER BY line) SELECT `line`,SUM(`scheduled_runs`) `column_7447773101`,SUM(`high_risk_runs`) `column_9563810570` FROM q GROUP BY `line`

# COMMAND ----------

# DBTITLE 1,3.4b Tomorrow's runs with the highest scrap risk
# MAGIC %sql
# MAGIC SELECT run_id, equipment_id, site, line, shift, operator_id, product_sku, material_lot, scrap_risk,
# MAGIC        round(scrap_probability * 100, 1) AS scrap_probability_pct, round(predicted_scrap_rate * 100, 2) AS predicted_scrap_pct
# MAGIC FROM gold_scrap_risk WHERE run_date = date_add(current_date(), 1) ORDER BY scrap_probability DESC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.5 Check accuracy in MLflow — hold-out scrap risk, and the planted causes
# MAGIC * **Hold-out (the last 14 days of completed runs):** precision, recall and AUC of `high_scrap`, and the mean absolute error of the predicted scrap rate. The evaluation dataset `scrap_risk_eval` holds one record per hold-out run, and `mlflow.genai.evaluate` scores a traced lookup of each prediction.
# MAGIC * **The planted causes:** `ground_truth` (`event_type = 'scrap_spike'`) says last month's spike came from **material lot LOT-2847** and **operator OP-15 on the Night shift**. Are both in `ai_top_drivers`' top 10? OP-15 works about 80% of the Site B night runs, so the driver can surface as the operator or as **his shift** (`site=Site B AND shift=Night`). Genie's drill-down in step 3.8 then names the operator.

# COMMAND ----------

# DBTITLE 1,3.5 MLflow — scrap hold-out precision / recall / AUC, and did ai_top_drivers find the planted causes?
hold = spark.sql("""SELECT p.run_id, p.actual_high_scrap = 'TRUE' AS y, p.high_scrap_prediction = 'TRUE' AS yhat,
                           CASE WHEN p.high_scrap_prediction = 'TRUE' THEN p.high_scrap_confidence ELSE 1 - p.high_scrap_confidence END AS p,
                           v.scrap_rate_prediction AS rate_hat, v.actual_scrap_rate AS rate
                    FROM scrap_predictions p JOIN scrap_rate_predictions v USING (run_id) WHERE p.split = 'hold-out'""").toPandas()
top = [r.contributor for r in spark.sql("SELECT contributor FROM scrap_drivers WHERE contributor <> 'all' AND change_pts > 0 ORDER BY change_pts DESC LIMIT 10").collect()]
# OP-15 works ~80% of the Site B night runs, so ai_top_drivers may name the operator or his shift (site=Site B AND shift=Night)
planted = {"LOT-2847": any("LOT-2847" in c for c in top),
           "OP-15 (Site B night shift)": any("OP-15" in c or ("Site B" in c and "shift=Night" in c) for c in top)}

dataset = eval_dataset("scrap_risk_eval", [{"inputs": {"run_id": r.run_id}, "expectations": {"high_scrap": "TRUE" if r.y else "FALSE"}} for r in hold.itertuples()])
SCRAP = {r.run_id: ("TRUE" if r.yhat else "FALSE", float(r.p)) for r in hold.itertuples()}
@mlflow.trace(span_type="RETRIEVER")
def predict_fn(run_id):
    label, p = SCRAP.get(run_id, ("FALSE", 0.0))
    return {"high_scrap": label, "scrap_probability": round(p, 4)}
@scorer
def correct_label(outputs, expectations):
    return outputs["high_scrap"] == expectations["high_scrap"]
@scorer
def flagged_high_scrap(outputs):
    return outputs["high_scrap"] == "TRUE"

y, yhat = hold.y.astype(int), hold.yhat.astype(int)
m = {"holdout_runs": len(hold), "holdout_high_scrap_rate_pct": 100 * y.mean(), "holdout_precision": precision_score(y, yhat, zero_division=0),
     "holdout_recall": recall_score(y, yhat, zero_division=0), "holdout_f1": f1_score(y, yhat, zero_division=0),
     "holdout_auc": roc_auc_score(y, hold.p) if y.nunique() > 1 else float("nan"),
     "scrap_rate_mae_pts": 100 * float((hold.rate_hat - hold.rate).abs().mean()),
     "planted_drivers_found": sum(planted.values()), "planted_drivers": len(planted)}
experiment()
with mlflow.start_run(run_name="3.5 ai_predict_class high scrap — hold-out (last 14 days) + ai_top_drivers planted causes") as run:
    mlflow.log_params({"function": "ai_predict_class + ai_predict_value + ai_top_drivers", "target": "high_scrap (scrap_rate > 5%) / scrap_rate",
                       "holdout": "completed runs in the last 14 days", "top_drivers_window": "last 30 days vs the 30 days before"})
    mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[correct_label, flagged_high_scrap])
    mlflow.log_metrics({k: round(float(v), 4) for k, v in m.items()})
    if y.nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        RocCurveDisplay.from_predictions(y, hold.p, ax=axes[0], name="ai_predict_class")
        ConfusionMatrixDisplay.from_predictions(y, yhat, ax=axes[1], display_labels=["normal", "high scrap"], colorbar=False)
        axes[0].set_title("ROC curve (hold-out)"); axes[1].set_title("Confusion matrix (hold-out)")
        fig.tight_layout(); mlflow.log_figure(fig, "evaluation/scrap_holdout_curves.png"); plt.close(fig)
    mlflow.log_dict({"top_10_drivers": top, "planted_found": planted}, "evaluation/scrap_drivers_vs_planted.json")
    show_run(run, "Scrap risk: hold-out + planted causes")
display(pd.DataFrame([{k: round(float(v), 3) for k, v in m.items()}]))
print(f"Hold-out: precision {m['holdout_precision']:.2f} · recall {m['holdout_recall']:.2f} · AUC {m['holdout_auc']:.2f} · scrap-rate error ±{m['scrap_rate_mae_pts']:.2f} pts")
print("Planted causes in ai_top_drivers' top 10: " + ", ".join(f"{k} {'✓' if v else '✗'}" for k, v in planted.items()))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3.6 💬 Ask Genie: scrap and quality
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,3.6 💬 Ask Genie
ask("What's driving the increase in scrap rate this month?", before=("Section 3 (run features, two predictions, top drivers and the gold table)", 101))

# COMMAND ----------

# DBTITLE 1,3.7 💬 Ask Genie
ask("Which production runs tomorrow have the highest scrap risk?")

# COMMAND ----------

# DBTITLE 1,3.8 💬 Ask Genie
ask("Show me scrap rate by material lot and operator for the Night shift")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3.9 🛠 Try it yourself
# MAGIC In **step 3.2**, remove `'material_lot'` and `'operator_id'` from the `ai_predict_class` `feature_cols` and re-run **steps 3.2, 3.4 and 3.5**. Do tomorrow's LOT-2847 and OP-15 runs drop down the risk list? A model that can't see the lot can't warn you about it.

# COMMAND ----------

# DBTITLE 1,3.10 The tables built so far, in Unity Catalog
show_uc_cards(title="Section 3 done: every table in the schema so far")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Failure and downtime forecasting: how much unplanned downtime next quarter, and what's driving it?
# MAGIC
# MAGIC | Step | What happens | Capability |
# MAGIC |---|---|---|
# MAGIC | 4.1 | Forecast **unplanned downtime hours** (corrective + emergency) by equipment type for the next 3 months, with 90% intervals | `ai_forecast` v2, `positive_only => true` |
# MAGIC | 4.2 | Forecast **maintenance cost** (parts + labor at $85/hour) by site | `ai_forecast` v2 |
# MAGIC | 4.3 | Explain the **downtime change**: last 90 days vs the 90 days before | `ai_top_drivers` |
# MAGIC
# MAGIC Each monthly series is completed with **0 for months with no breakdowns**, so the forecast sees the quiet months too. The current, partial month is left out. `positive_only => true` keeps hours and dollars from going negative. *`ai_forecast` v2 is generally available (GA). If your workspace can't run it yet (some workspaces, such as those with the compliance security profile, need a workspace admin to turn on **AI Forecast V2** on the **Previews** page), the cell falls back to version 1 so the rest of the notebook still runs. Check the `model_version` column.*

# COMMAND ----------

# DBTITLE 1,4.1 ai_forecast — unplanned downtime hours by equipment type (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: ai_forecast version 1
    CREATE OR REPLACE TABLE downtime_forecast AS
    SELECT f.*, 'ai_forecast v1 (fallback)' AS model_version
    FROM ai_forecast(
      TABLE(
        WITH months AS (SELECT explode(sequence(add_months(last_full_month, -16), last_full_month, INTERVAL 1 MONTH)) AS month_date),
        actual AS (SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.equipment_type, SUM(ml.downtime_hours) AS hours
                   FROM maintenance_logs ml JOIN equipment e USING (equipment_id) WHERE ml.work_type IN ('Corrective', 'Emergency') GROUP BY 1, 2)
        SELECT m.month_date, t.equipment_type, coalesce(a.hours, 0) AS total_downtime_hours
        FROM months m CROSS JOIN (SELECT DISTINCT equipment_type FROM equipment) t LEFT JOIN actual a USING (month_date, equipment_type)
      ),
      horizon   => add_months(last_full_month, 4),
      time_col  => 'month_date',
      value_col => 'total_downtime_hours',
      group_col => 'equipment_type'
    ) f;
  END;

  CREATE OR REPLACE TABLE downtime_forecast AS
  SELECT f.*, 'ai_forecast v2' AS model_version
  FROM ai_forecast(
    TABLE(
      WITH months AS (SELECT explode(sequence(add_months(last_full_month, -16), last_full_month, INTERVAL 1 MONTH)) AS month_date),
      monthly_downtime AS (
        SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.equipment_type, SUM(ml.downtime_hours) AS total_downtime_hours
        FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
        WHERE ml.work_type IN ('Corrective', 'Emergency')
        GROUP BY 1, 2
      )
      SELECT m.month_date, t.equipment_type, coalesce(d.total_downtime_hours, 0) AS total_downtime_hours   -- 0 for months with no breakdowns
      FROM months m CROSS JOIN (SELECT DISTINCT equipment_type FROM equipment) t
      LEFT JOIN monthly_downtime d USING (month_date, equipment_type)
    ),
    horizon       => add_months(last_full_month, 4),
    time_col      => 'month_date',
    value_col     => 'total_downtime_hours',
    group_col     => 'equipment_type',
    version       => '2',
    positive_only => TRUE
  ) f;
END;
""", last_full_month=("DATE", "add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -1)"))

# COMMAND ----------

# DBTITLE 1,4.1b Unplanned downtime by equipment type — history and next quarter's forecast
# MAGIC %sql
# MAGIC -- Downtime hours by month: actuals, then the forecast
# MAGIC SELECT * FROM (
# MAGIC   SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.equipment_type, round(SUM(ml.downtime_hours), 1) AS downtime_hours, 'actual' AS series
# MAGIC   FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
# MAGIC   WHERE ml.work_type IN ('Corrective', 'Emergency') AND ml.opened_date >= add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -12)
# MAGIC     AND ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE)
# MAGIC   GROUP BY 1, 2
# MAGIC   UNION ALL
# MAGIC   SELECT CAST(month_date AS DATE), equipment_type, round(total_downtime_hours_forecast, 1), 'forecast' FROM downtime_forecast
# MAGIC ) ORDER BY month_date, equipment_type;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Downtime hours by month: actuals, then the forecast
# MAGIC SELECT * FROM (
# MAGIC   SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.equipment_type, round(SUM(ml.downtime_hours), 1) AS downtime_hours, 'actual' AS series
# MAGIC   FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
# MAGIC   WHERE ml.work_type IN ('Corrective', 'Emergency') AND ml.opened_date >= add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -12)
# MAGIC     AND ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE)
# MAGIC   GROUP BY 1, 2
# MAGIC   UNION ALL
# MAGIC   SELECT CAST(month_date AS DATE), equipment_type, round(total_downtime_hours_forecast, 1), 'forecast' FROM downtime_forecast
# MAGIC ) ORDER BY month_date, equipment_type) SELECT `month_date`,SUM(`downtime_hours`) `column_8870571814`,`equipment_type` FROM q GROUP BY `month_date`,`equipment_type`

# COMMAND ----------

# DBTITLE 1,4.2 ai_forecast — maintenance cost by site (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: ai_forecast version 1
    CREATE OR REPLACE TABLE cost_forecast AS
    SELECT f.*, 'ai_forecast v1 (fallback)' AS model_version
    FROM ai_forecast(
      TABLE(SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.site, SUM(ml.parts_cost + ml.labor_hours * 85) AS total_maint_cost
            FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
            WHERE ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE) GROUP BY 1, 2),
      horizon   => add_months(last_full_month, 4),
      time_col  => 'month_date',
      value_col => 'total_maint_cost',
      group_col => 'site'
    ) f;
  END;

  CREATE OR REPLACE TABLE cost_forecast AS
  SELECT f.*, 'ai_forecast v2' AS model_version
  FROM ai_forecast(
    TABLE(
      SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date,
             e.site,
             SUM(ml.parts_cost + (ml.labor_hours * 85)) AS total_maint_cost   -- $85/hr labor rate
      FROM maintenance_logs ml
      JOIN equipment e USING (equipment_id)
      WHERE ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE)          -- full months only
      GROUP BY 1, 2
    ),
    horizon       => add_months(last_full_month, 4),
    time_col      => 'month_date',
    value_col     => 'total_maint_cost',
    group_col     => 'site',
    version       => '2',
    positive_only => TRUE
  ) f;
END;
""", last_full_month=("DATE", "add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -1)"))

# COMMAND ----------

# DBTITLE 1,4.2b Maintenance cost by site — history and next quarter's forecast
# MAGIC %sql
# MAGIC -- Maintenance cost by month and site: actuals, then the forecast
# MAGIC SELECT * FROM (
# MAGIC   SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.site, round(SUM(ml.parts_cost + ml.labor_hours * 85)) AS cost_usd, 'actual' AS series
# MAGIC   FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
# MAGIC   WHERE ml.opened_date >= add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -12) AND ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE)
# MAGIC   GROUP BY 1, 2
# MAGIC   UNION ALL
# MAGIC   SELECT CAST(month_date AS DATE), site, round(total_maint_cost_forecast), 'forecast' FROM cost_forecast
# MAGIC ) ORDER BY month_date, site;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Maintenance cost by month and site: actuals, then the forecast
# MAGIC SELECT * FROM (
# MAGIC   SELECT CAST(DATE_TRUNC('MONTH', ml.opened_date) AS DATE) AS month_date, e.site, round(SUM(ml.parts_cost + ml.labor_hours * 85)) AS cost_usd, 'actual' AS series
# MAGIC   FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
# MAGIC   WHERE ml.opened_date >= add_months(CAST(date_trunc('MONTH', current_date()) AS DATE), -12) AND ml.opened_date < CAST(date_trunc('MONTH', current_date()) AS DATE)
# MAGIC   GROUP BY 1, 2
# MAGIC   UNION ALL
# MAGIC   SELECT CAST(month_date AS DATE), site, round(total_maint_cost_forecast), 'forecast' FROM cost_forecast
# MAGIC ) ORDER BY month_date, site) SELECT `month_date`,SUM(`cost_usd`) `column_8029112723`,`site` FROM q GROUP BY `month_date`,`site`

# COMMAND ----------

# DBTITLE 1,4.2c Next quarter — downtime and cost forecast with 90% intervals
# MAGIC %sql
# MAGIC SELECT 'Unplanned downtime (hours)' AS forecast, equipment_type AS segment, round(sum(total_downtime_hours_forecast), 1) AS next_quarter,
# MAGIC        round(sum(total_downtime_hours_lower), 1) AS lower_90, round(sum(total_downtime_hours_upper), 1) AS upper_90, any_value(model_version) AS model_version
# MAGIC FROM downtime_forecast GROUP BY equipment_type
# MAGIC UNION ALL
# MAGIC SELECT 'Maintenance cost (USD)', site, round(sum(total_maint_cost_forecast)), round(sum(total_maint_cost_lower)), round(sum(total_maint_cost_upper)), any_value(model_version)
# MAGIC FROM cost_forecast GROUP BY site
# MAGIC ORDER BY forecast, next_quarter DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.3 Explain the downtime change — `ai_top_drivers`
# MAGIC The spec compares calendar quarters. Here the windows are **rolling**, **the last 90 days (test) vs the 90 days before (control)**, so the comparison is always complete whatever day you run it. `aggregation => 'sum'` of `downtime_hours` over every unplanned work order, with the asset's type, site, line and criticality and the work order's failure mode and type as dimensions.

# COMMAND ----------

# DBTITLE 1,4.3 ai_top_drivers — why did unplanned downtime change? (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
CREATE OR REPLACE TABLE downtime_drivers_raw AS
SELECT * FROM ai_top_drivers(
  input => TABLE(
    SELECT e.equipment_type, e.site, e.line, e.criticality, ml.failure_mode, ml.work_type, ml.downtime_hours,
           CASE WHEN ml.opened_date >= date_sub(current_date(), 90) THEN TRUE      -- last 90 days = test
                WHEN ml.opened_date >= date_sub(current_date(), 180) THEN FALSE    -- the 90 days before = control
           END AS is_test
    FROM maintenance_logs ml JOIN equipment e USING (equipment_id)
    WHERE ml.work_type IN ('Corrective', 'Emergency') AND ml.opened_date >= date_sub(current_date(), 180)
  ),
  metric      => 'downtime_hours',
  is_test     => 'is_test',
  dimensions  => array('equipment_type', 'site', 'line', 'criticality', 'failure_mode', 'work_type'),
  aggregation => 'sum'
);

CREATE OR REPLACE TABLE downtime_drivers AS
SELECT array_join(contributor, ' AND ') AS contributor, round(metric_control, 1) AS downtime_hours_before, round(metric_test, 1) AS downtime_hours_now,
       round(change, 1) AS change_hours, round(relative_change * 100, 1) AS change_pct, round(support * 100, 1) AS share_pct
FROM downtime_drivers_raw;
END;
""")

# COMMAND ----------

# DBTITLE 1,4.3b What drives the downtime change (last 90 days vs the 90 days before)
# MAGIC %sql
# MAGIC SELECT * FROM downtime_drivers WHERE contributor <> 'all' ORDER BY abs(change_hours) DESC LIMIT 10;

# COMMAND ----------

# MAGIC %sql WITH q AS (SELECT * FROM downtime_drivers WHERE contributor <> 'all' ORDER BY abs(change_hours) DESC LIMIT 10) SELECT `contributor`,SUM(`change_hours`) `column_1633342441` FROM q GROUP BY `contributor`

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.4 💬 Ask Genie: downtime and cost
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,4.4 💬 Ask Genie
ask("How much unplanned downtime should we expect next quarter for turbines?", before=("Section 4 (two forecasts and the drivers)", 104))

# COMMAND ----------

# DBTITLE 1,4.5 💬 Ask Genie
ask("Why did downtime go up this quarter compared to last?")

# COMMAND ----------

# DBTITLE 1,4.6 💬 Ask Genie
ask("What's the forecasted maintenance cost for Site B next quarter?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.7 🛠 Try it yourself
# MAGIC In **step 4.2**, change the labor rate from `85` to `120` (both places) and re-run **steps 4.2 and 4.2c**. How much does next quarter's maintenance budget move by site? `ai_forecast` re-forecasts every series in one SQL call.

# COMMAND ----------

# DBTITLE 1,4.8 The tables built so far, in Unity Catalog
show_uc_cards(title="Section 4 done: every table in the schema so far")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Maintenance intelligence from text: what patterns are hiding in technician notes?
# MAGIC
# MAGIC | Step | What happens | Capability |
# MAGIC |---|---|---|
# MAGIC | 5.1 | **Classify every work order** into a failure category from its technician notes | `ai_classify` |
# MAGIC | 5.2 | **Sentiment** of every note. Negative notes often mean a recurring or worsening problem (*"third time this month"*, *"temporary fix, needs full rebuild"*) | `ai_analyze_sentiment` |
# MAGIC | 5.3 | A **shift-end health brief** for every machine that ran yesterday | `ai_summarize` |
# MAGIC | 5.4 | **Recommended maintenance actions** for the highest-risk assets, from failure risk, anomalies and history | `ai_gen` |
# MAGIC | 5.5 | How accurate is the classification? | **MLflow** `mlflow.genai.evaluate` on a UC evaluation dataset |

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.1 Classify work orders by failure category — `ai_classify`
# MAGIC **A direct SQL call** is the right tool here: this is a one-time classification of the existing work orders during the walkthrough, not a recurring pipeline, and it's simpler to present.
# MAGIC
# MAGIC > 🏭 **Production pattern:** to classify **new work orders as they arrive** on a schedule, use the **`ai_classify` job task** (*Classification* in the Jobs UI, a native **AI Function task** in a Lakeflow Job) instead of the SQL call. The job task processes **only new or changed rows** on each run, so incremental processing is handled for you. It needs the **Lakeflow AI Function Task** preview. Use the job task for a recurring, incremental pipeline, and the direct SQL call for one-time or ad-hoc work.

# COMMAND ----------

# DBTITLE 1,5.1 ai_classify — failure category from the technician notes
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE wo_classified AS
# MAGIC SELECT
# MAGIC   work_order_id,
# MAGIC   equipment_id,
# MAGIC   work_type,
# MAGIC   opened_date,
# MAGIC   technician_notes,
# MAGIC   ai_classify(
# MAGIC     technician_notes,
# MAGIC     ARRAY('bearing_wear', 'seal_leak', 'electrical_fault', 'hydraulic_failure',
# MAGIC           'calibration_drift', 'overheating', 'contamination', 'vibration_issue', 'other')
# MAGIC   ) AS predicted_failure_category
# MAGIC FROM maintenance_logs
# MAGIC WHERE technician_notes IS NOT NULL;
# MAGIC
# MAGIC -- Breakdown work orders by failure category
# MAGIC SELECT predicted_failure_category, count(*) AS work_orders
# MAGIC FROM wo_classified WHERE work_type IN ('Corrective', 'Emergency')
# MAGIC GROUP BY ALL ORDER BY work_orders DESC;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Breakdown work orders by failure category
# MAGIC SELECT predicted_failure_category, count(*) AS work_orders
# MAGIC FROM wo_classified WHERE work_type IN ('Corrective', 'Emergency')
# MAGIC GROUP BY ALL ORDER BY work_orders DESC) SELECT `predicted_failure_category`,SUM(`work_orders`) `column_8049921265` FROM q GROUP BY `predicted_failure_category`

# COMMAND ----------

# DBTITLE 1,5.2 ai_analyze_sentiment — technician-note sentiment
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE wo_sentiment AS
# MAGIC SELECT
# MAGIC   work_order_id,
# MAGIC   equipment_id,
# MAGIC   work_type,
# MAGIC   opened_date,
# MAGIC   technician_notes,
# MAGIC   ai_analyze_sentiment(technician_notes) AS note_sentiment
# MAGIC FROM maintenance_logs
# MAGIC WHERE technician_notes IS NOT NULL;
# MAGIC
# MAGIC SELECT note_sentiment, count(*) AS work_orders, count_if(work_type IN ('Corrective', 'Emergency')) AS breakdowns,
# MAGIC        any_value(CASE WHEN work_type IN ('Corrective', 'Emergency') THEN technician_notes END) AS example
# MAGIC FROM wo_sentiment GROUP BY ALL ORDER BY work_orders DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.3 Summarize equipment health per shift — `ai_summarize`
# MAGIC First a summary table for **every machine that ran yesterday**: its sensor averages for that day, the run's scrap rate and its most recent technician note. Then `ai_summarize` turns each row into a **50-word shift-end brief** the next shift reads at handover. Limiting it to yesterday keeps it to one brief per machine (the brief is regenerated daily in production).

# COMMAND ----------

# DBTITLE 1,5.3 ai_summarize — shift-end equipment health brief (yesterday's runs)
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE shift_equipment_summary AS
# MAGIC WITH latest_note AS (   -- each machine's most recent technician note up to yesterday
# MAGIC   SELECT equipment_id, MAX_BY(technician_notes, opened_date) AS latest_tech_notes
# MAGIC   FROM maintenance_logs WHERE opened_date <= date_sub(current_date(), 1) GROUP BY equipment_id
# MAGIC )
# MAGIC SELECT
# MAGIC   pr.equipment_id, pr.run_date, pr.shift,
# MAGIC   AVG(sr.vibration_mm_s) AS avg_vibration,
# MAGIC   MAX(sr.temperature_c) AS max_temp,
# MAGIC   AVG(sr.oil_particle_count) AS avg_oil_particles,
# MAGIC   pr.scrap_rate,
# MAGIC   ln.latest_tech_notes
# MAGIC FROM production_runs pr
# MAGIC LEFT JOIN sensor_readings sr
# MAGIC   ON pr.equipment_id = sr.equipment_id AND CAST(sr.reading_ts AS DATE) = pr.run_date
# MAGIC LEFT JOIN latest_note ln ON ln.equipment_id = pr.equipment_id
# MAGIC WHERE pr.run_date = date_sub(current_date(), 1)
# MAGIC GROUP BY pr.equipment_id, pr.run_date, pr.shift, pr.scrap_rate, ln.latest_tech_notes;
# MAGIC
# MAGIC CREATE OR REPLACE TABLE shift_health_briefs AS
# MAGIC SELECT
# MAGIC   equipment_id,
# MAGIC   run_date,
# MAGIC   shift,
# MAGIC   ai_summarize(
# MAGIC     CONCAT(
# MAGIC       'Equipment: ', equipment_id, '. ',
# MAGIC       'Vibration avg: ', ROUND(avg_vibration, 2), ' mm/s. ',
# MAGIC       'Max temp: ', ROUND(max_temp, 1), '°C. ',
# MAGIC       'Oil particles: ', ROUND(avg_oil_particles), '/mL. ',
# MAGIC       'Scrap rate: ', ROUND(scrap_rate * 100, 1), '%. ',
# MAGIC       'Recent maintenance notes: ', COALESCE(latest_tech_notes, 'None')
# MAGIC     ),
# MAGIC     50  -- max words
# MAGIC   ) AS health_brief
# MAGIC FROM shift_equipment_summary;
# MAGIC
# MAGIC SELECT b.equipment_id, b.shift, round(s.scrap_rate * 100, 1) AS scrap_pct, b.health_brief
# MAGIC FROM shift_health_briefs b JOIN shift_equipment_summary s USING (equipment_id, run_date) ORDER BY s.scrap_rate DESC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.4 Generate recommended maintenance actions — `ai_gen`
# MAGIC For every asset whose 30-day failure probability is **above 50%** (and always at least the **top 10**, so the planner never gets an empty list), the prompt combines its failure risk, predicted days to failure, anomalies in the last 7 days, most recent failure mode and days since its last maintenance. `ai_gen` then writes 2–3 specific actions for the planner.

# COMMAND ----------

# DBTITLE 1,5.4 ai_gen — recommended maintenance actions for the highest-risk assets
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE maintenance_recommendations AS
# MAGIC WITH ranked AS (
# MAGIC   SELECT *, row_number() OVER (ORDER BY failure_probability DESC) AS risk_rank FROM gold_failure_risk
# MAGIC ), enriched AS (
# MAGIC   SELECT
# MAGIC     gfr.*,
# MAGIC     -- Count of anomalies in the last 7 days for this equipment
# MAGIC     (SELECT COUNT(*) FROM gold_sensor_anomalies gsa
# MAGIC      WHERE gsa.equipment_id = gfr.equipment_id AND gsa.reading_ts >= current_date() - INTERVAL 7 DAYS) AS anomaly_count_7d,
# MAGIC     -- Which sensors were anomalous
# MAGIC     (SELECT CONCAT_WS(', ', COLLECT_SET(gsa.metric)) FROM gold_sensor_anomalies gsa
# MAGIC      WHERE gsa.equipment_id = gfr.equipment_id AND gsa.reading_ts >= current_date() - INTERVAL 7 DAYS) AS anomaly_metrics,
# MAGIC     -- Most recent failure mode from maintenance logs
# MAGIC     (SELECT MAX_BY(ml.failure_mode, ml.opened_date) FROM maintenance_logs ml
# MAGIC      WHERE ml.equipment_id = gfr.equipment_id AND ml.failure_mode IS NOT NULL) AS last_failure_mode
# MAGIC   FROM ranked gfr
# MAGIC   WHERE gfr.failure_probability > 0.5 OR gfr.risk_rank <= 10
# MAGIC )
# MAGIC SELECT
# MAGIC   equipment_id, equipment_type, site, criticality, failure_probability, predicted_days_to_failure, anomaly_count_7d, anomaly_metrics, last_failure_mode,
# MAGIC   ai_gen(
# MAGIC     CONCAT(
# MAGIC       'You are a reliability engineer. Based on the following equipment data, recommend specific maintenance actions:\n',
# MAGIC       '- Equipment type: ', equipment_type, ' (', criticality, ' criticality)\n',
# MAGIC       '- Failure probability (30d): ', ROUND(failure_probability * 100, 1), '%\n',
# MAGIC       '- Predicted days to failure: ', COALESCE(CAST(ROUND(predicted_days_to_failure) AS STRING), 'N/A'), '\n',
# MAGIC       '- 30-day averages: vibration ', avg_vibration_30d, ' mm/s, max temperature ', max_temp_30d, ' C, oil particles ', avg_oil_particles_30d, '/mL\n',
# MAGIC       '- Anomalies in last 7 days: ', anomaly_count_7d, ' (', COALESCE(NULLIF(anomaly_metrics, ''), 'none'), ')\n',
# MAGIC       '- Recent failure mode: ', COALESCE(last_failure_mode, 'None'), '\n',
# MAGIC       '- Days since last maintenance: ', days_since_last_maint, '\n',
# MAGIC       'Provide 2-3 specific, actionable maintenance recommendations as a numbered list, one line each. Plain text, no preamble.'
# MAGIC     )
# MAGIC   ) AS recommended_actions
# MAGIC FROM enriched;
# MAGIC
# MAGIC SELECT equipment_id, equipment_type, site, round(failure_probability * 100, 1) AS failure_probability_pct, anomaly_count_7d, recommended_actions
# MAGIC FROM maintenance_recommendations ORDER BY failure_probability DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.5 Check accuracy in MLflow — `ai_classify` vs the true failure category
# MAGIC Every breakdown note was written in step 0.2 from a known category, recorded in `ground_truth` (`event_type = 'note_category'`). That answer key becomes the **UC evaluation dataset** `wo_category_eval` (inputs: the note, expectation: the true category). `mlflow.genai.evaluate` runs a **traced** `predict_fn` (the `wo_classified` lookup) with an exact-match scorer, and the run also logs **accuracy for detailed vs terse notes** and the **share of negative sentiment for repeat failures vs first-time failures**.

# COMMAND ----------

# DBTITLE 1,5.5 MLflow — ai_classify accuracy (UC evaluation dataset + mlflow.genai.evaluate)
# Answer key: reads ground_truth (event_type 'note_category': entity_id = work_order_id, detail = the true category).
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.8), or skip this cell.
cls = spark.sql("""
SELECT c.work_order_id, c.technician_notes, c.predicted_failure_category AS predicted, g.detail AS truth,
       length(c.technician_notes) < 80 AS terse, s.note_sentiment
FROM wo_classified c JOIN ground_truth g ON g.event_type = 'note_category' AND g.entity_id = c.work_order_id
JOIN wo_sentiment s USING (work_order_id)""").toPandas()
dataset = eval_dataset("wo_category_eval", [{"inputs": {"work_order_id": r.work_order_id, "technician_notes": r.technician_notes},
                                             "expectations": {"failure_category": r.truth}} for r in cls.itertuples()])
CAT = dict(zip(cls.work_order_id, cls.predicted))
@mlflow.trace(span_type="RETRIEVER")
def predict_fn(work_order_id, technician_notes):
    return {"failure_category": CAT.get(work_order_id)}
@scorer
def correct_category(outputs, expectations):
    return outputs["failure_category"] == expectations["failure_category"]

cls["correct"] = cls.predicted == cls.truth
repeat_ids = {r.work_order_id for r in spark.sql("""SELECT m.work_order_id FROM maintenance_logs m JOIN maintenance_logs p ON p.equipment_id = m.equipment_id
    AND p.work_type IN ('Corrective', 'Emergency') AND p.opened_date < m.opened_date AND p.opened_date >= date_sub(m.opened_date, 60)
    WHERE m.work_type IN ('Corrective', 'Emergency')""").collect()}
cls["repeat"] = cls.work_order_id.isin(repeat_ids)
neg = lambda d: 100 * (d.note_sentiment == "negative").mean() if len(d) else float("nan")
m = {"classified_breakdowns": len(cls), "accuracy_pct": 100 * cls.correct.mean(), "accuracy_detailed_notes_pct": 100 * cls[~cls.terse].correct.mean(),
     "accuracy_terse_notes_pct": 100 * cls[cls.terse].correct.mean(), "negative_share_repeat_failures_pct": neg(cls[cls.repeat]),
     "negative_share_first_failures_pct": neg(cls[~cls.repeat])}
experiment()
with mlflow.start_run(run_name="5.5 ai_classify work-order category vs ground truth") as run:
    mlflow.log_params({"function": "ai_classify + ai_analyze_sentiment", "labels": 9, "dataset": fq("wo_category_eval")})
    res = mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[correct_category])
    mlflow.log_metrics({k: round(float(v), 2) for k, v in m.items()})
    confusion = pd.crosstab(cls.truth, cls.predicted).reset_index()
    mlflow.log_table(confusion, "evaluation/category_confusion.json")
    show_run(run, "Work-order classification accuracy")
display(pd.DataFrame([{k: round(float(v), 1) for k, v in m.items()}]))
display(confusion)
print(f"ai_classify matched the true category on {m['accuracy_pct']:.0f}% of breakdown notes ({m['accuracy_detailed_notes_pct']:.0f}% detailed, {m['accuracy_terse_notes_pct']:.0f}% terse). "
      f"Negative sentiment: {m['negative_share_repeat_failures_pct']:.0f}% of repeat-failure notes vs {m['negative_share_first_failures_pct']:.0f}% of first-time failures.")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5.6 💬 Ask Genie: maintenance text
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,5.6 💬 Ask Genie
ask("What are the most common failure categories from technician notes?", before=("Section 5 (classification, sentiment and recommendations)", 63))

# COMMAND ----------

# DBTITLE 1,5.7 💬 Ask Genie
ask("Show me equipment where technicians have negative sentiment in their notes")

# COMMAND ----------

# DBTITLE 1,5.8 💬 Ask Genie
ask("What maintenance actions are recommended for high-risk equipment?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5.9 🛠 Try it yourself
# MAGIC In **step 5.1**, add `'lubrication'` to the label list and re-run **steps 5.1 and 5.5**. Which category do the notes move out of, and does accuracy against the answer key change? `ai_classify` needs no training, so you can add or change a label and re-run straight away.

# COMMAND ----------

# DBTITLE 1,5.10 The tables built so far, in Unity Catalog
show_uc_cards(title="Section 5 done: every table in the schema so far")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Wrap-up: put it in front of the plant

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.1 The plant reliability Genie agent
# MAGIC The agent you've been asking since step 0.9 now covers the gold tables (**`gold_failure_risk`**, **`gold_sensor_anomalies`**, **`gold_scrap_risk`**, **`scrap_drivers`**, **`downtime_forecast`**, **`cost_forecast`**, **`downtime_drivers`**, **`wo_classified`**, **`maintenance_recommendations`**, plus `equipment`, `production_runs` and `wo_sentiment`). Its instructions follow the spec: sort failure risk by `failure_probability DESC`, answer "why" from the drivers tables, group anomalies by asset and metric, show probabilities as percentages. All AI results were written to tables **once**, so Genie reads them and never re-runs a forecast or an AI Function per question.

# COMMAND ----------

# DBTITLE 1,6.1 💬 Ask Genie
ask("Which Critical assets have both a high failure probability and sensor anomalies this week, and what should we do about each?")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.2 The plant dashboard — one page
# MAGIC Step 6.2 builds (or updates) a one-page **AI/BI dashboard** with the Genie agent attached (*Ask Genie* button), with the seven views from the spec:
# MAGIC 1. **Equipment risk heatmap**: equipment × failure probability, colored by criticality
# MAGIC 2. **Anomaly timeline**: anomalous readings over the last 7 days by asset, with expected values
# MAGIC 3. **Scrap risk by line**: upcoming runs by line, colored by scrap risk
# MAGIC 4. **Top scrap drivers**: what drives the scrap-rate change
# MAGIC 5. **Downtime forecast**: by equipment type, with the 90% interval
# MAGIC 6. **Maintenance cost forecast**: by site, with the 90% interval
# MAGIC 7. **Work order categories**: failure categories from technician notes

# COMMAND ----------

# DBTITLE 1,6.2 Build the one-page plant dashboard
DATASETS = {
    "risk": f"""SELECT equipment_id, equipment_type, site, criticality, round(failure_probability * 100, 1) AS failure_probability_pct
                FROM {fq('gold_failure_risk')} ORDER BY failure_probability DESC LIMIT 40""",
    "anomalies": f"""SELECT reading_ts, equipment_id, metric, observed_value, expected_value, round(observed_value / nullif(expected_value, 0), 2) AS observed_vs_expected
                     FROM {fq('gold_sensor_anomalies')}""",
    "scrap_line": f"""SELECT line, CASE WHEN scrap_risk = 'TRUE' THEN 'high scrap risk' ELSE 'normal' END AS scrap_risk, count(*) AS runs
                      FROM {fq('gold_scrap_risk')} GROUP BY ALL""",
    "scrap_drivers": f"""SELECT contributor, change_pts FROM {fq('scrap_drivers')} WHERE contributor <> 'all' ORDER BY abs(change_pts) DESC LIMIT 10""",
    "downtime": f"""SELECT CAST(month_date AS DATE) AS month_date, equipment_type, 'forecast' AS series, total_downtime_hours_forecast AS hours FROM {fq('downtime_forecast')}
                    UNION ALL SELECT CAST(month_date AS DATE), equipment_type, '90% lower', total_downtime_hours_lower FROM {fq('downtime_forecast')}
                    UNION ALL SELECT CAST(month_date AS DATE), equipment_type, '90% upper', total_downtime_hours_upper FROM {fq('downtime_forecast')}""",
    "cost": f"""SELECT CAST(month_date AS DATE) AS month_date, concat(site, ' · forecast') AS series, total_maint_cost_forecast AS cost_usd FROM {fq('cost_forecast')}
                UNION ALL SELECT CAST(month_date AS DATE), concat(site, ' · 90% upper'), total_maint_cost_upper FROM {fq('cost_forecast')}""",
    "categories": f"""SELECT predicted_failure_category, count(*) AS work_orders FROM {fq('wo_classified')} WHERE work_type IN ('Corrective', 'Emergency') GROUP BY ALL""",
    "kpis": f"""SELECT (SELECT count_if(failure_prediction = 'FAIL') FROM {fq('gold_failure_risk')}) AS predicted_failures_30d,
                       (SELECT count(DISTINCT equipment_id) FROM {fq('gold_sensor_anomalies')}) AS assets_with_anomalies,
                       (SELECT count_if(scrap_risk = 'TRUE') FROM {fq('gold_scrap_risk')}) AS high_scrap_risk_runs,
                       (SELECT round(sum(total_downtime_hours_forecast)) FROM {fq('downtime_forecast')}) AS downtime_hours_next_qtr""",
}
WIDGETS = [
    text_widget("# Plant reliability & quality\nToday's 30-day failure risk for 200 assets, sensor anomalies in the last 7 days, scrap risk for the next 7 days of runs, "
                "and next quarter's unplanned downtime and maintenance cost. Built with Databricks AI Functions. Use **Ask Genie** for anything else.", 0, 0, 12, 2),
    counter_widget("kpis", "predicted_failures_30d", "Assets predicted to fail (30 days)", 0, 2, 3),
    counter_widget("kpis", "assets_with_anomalies", "Assets with anomalies (7 days)", 3, 2, 3),
    counter_widget("kpis", "high_scrap_risk_runs", "High-scrap-risk runs (next 7 days)", 6, 2, 3),
    counter_widget("kpis", "downtime_hours_next_qtr", "Unplanned downtime next quarter (h)", 9, 2, 3),
    bar_widget("risk", "equipment_id", "failure_probability_pct", "criticality", "1 · Equipment risk: 30-day failure probability (%), by criticality", 0, 5, 6, 8, horizontal=True),
    line_widget("anomalies", "reading_ts", "observed_vs_expected", "equipment_id", "2 · Anomaly timeline: observed ÷ expected, last 7 days", 6, 5, 6, 8),
    bar_widget("scrap_line", "line", "runs", "scrap_risk", "3 · Scrap risk by line: scheduled runs (next 7 days)", 0, 13, 6, 7),
    bar_widget("scrap_drivers", "contributor", "change_pts", None, "4 · Top scrap drivers: change in scrap rate (pts)", 6, 13, 6, 7, horizontal=True),
    line_widget("downtime", "month_date", "hours", "series", "5 · Downtime forecast (hours, all types) with 90% interval", 0, 20, 6, 7),
    line_widget("cost", "month_date", "cost_usd", "series", "6 · Maintenance cost forecast by site ($) with 90% upper bound", 6, 20, 6, 7),
    bar_widget("categories", "predicted_failure_category", "work_orders", None, "7 · Work order categories (ai_classify on technician notes)", 0, 27, 12, 6),
]
DASHBOARD_URL = publish_dashboard(DASHBOARD_NAME, DATASETS, WIDGETS)
displayHTML(button("Open the plant dashboard", DASHBOARD_URL) + button("Open the Genie agent", GENIE_URL, "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.3 Lineage and the MLflow trust layer
# MAGIC Every table-to-table hop is recorded in **Unity Catalog**. Open a card → **Lineage** to follow, for example, *`sensor_readings` + `maintenance_logs` → `equipment_features` → `failure_predictions` (`ai_predict_class`) → `gold_failure_risk` → `maintenance_recommendations` (`ai_gen`)*. The **MLflow experiment** (traces stored in Unity Catalog) holds the proof for every AI Function: failure **precision / recall / F1** and the planted upcoming failures, anomaly **detection rate and false positives**, scrap **hold-out accuracy** and the planted causes, and **classification accuracy**, each with its versioned evaluation dataset.
# MAGIC
# MAGIC > **When would you add an MLflow model?** Everything here uses AI Functions: `ai_predict_class` and `ai_predict_value` train on every call, and nothing needs registering or serving. Add a **registered, versioned MLflow model** only where you need an audit trail of the exact model or **real-time scoring** (e.g. scoring every sensor reading at sub-second latency with Model Serving). Keep `ai_predict_class` as the quick baseline it's compared against.

# COMMAND ----------

# DBTITLE 1,6.3 Everything you built, in Unity Catalog
show_uc_cards(roles={"Silver", "Gold", "ai_predict_class", "ai_predict_value", "ai_detect_anomalies", "ai_top_drivers", "ai_forecast", "ai_classify",
                     "ai_analyze_sentiment", "ai_summarize", "ai_gen"}, title="Silver, gold and AI Function tables")

# COMMAND ----------

# DBTITLE 1,6.4 The trust layer — every MLflow run in this notebook
runs = mlflow.search_runs(experiment_ids=[experiment().experiment_id], order_by=["start_time DESC"])
cols = [c for c in runs.columns if c in ("metrics.holdout_precision", "metrics.holdout_recall", "metrics.holdout_f1", "metrics.holdout_auc",
                                         "metrics.upcoming_in_top_20", "metrics.rul_mae_days", "metrics.detection_rate_pct", "metrics.false_positive_rate_pct",
                                         "metrics.scrap_rate_mae_pts", "metrics.planted_drivers_found", "metrics.accuracy_pct")]
display(runs[["tags.mlflow.runName"] + cols].rename(columns=lambda c: c.replace("metrics.", "").replace("tags.mlflow.runName", "run")))
displayHTML(button("Open the MLflow experiment", f"{HOST}/ml/experiments/{experiment().experiment_id}{ORG}"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Executive summary

# COMMAND ----------

# DBTITLE 1,7.1 Executive summary — what the plant should act on today
# MAGIC %sql
# MAGIC SELECT 'Failure prediction' AS area, 'Assets predicted to fail in the next 30 days' AS metric, CAST(count_if(failure_prediction = 'FAIL') AS STRING) AS value FROM gold_failure_risk
# MAGIC UNION ALL SELECT 'Failure prediction', 'Critical assets with failure probability ≥ 50%', CAST(count_if(criticality = 'Critical' AND failure_probability >= 0.5) AS STRING) FROM gold_failure_risk
# MAGIC UNION ALL SELECT 'Failure prediction', 'Highest-risk asset', max_by(concat(equipment_id, ' (', equipment_type, ', ', site, ') — ', round(failure_probability * 100), '%'), failure_probability) FROM gold_failure_risk
# MAGIC UNION ALL SELECT 'Sensor anomalies', 'Assets with anomalous readings this week', CAST(count(DISTINCT equipment_id) AS STRING) FROM gold_sensor_anomalies
# MAGIC UNION ALL SELECT 'Sensor anomalies', 'Assets with anomalies on 2+ sensors', CAST(count(*) AS STRING) FROM (SELECT equipment_id FROM gold_sensor_anomalies GROUP BY 1 HAVING count(DISTINCT metric) > 1)
# MAGIC UNION ALL SELECT 'Scrap & quality', 'Scheduled runs at high scrap risk (next 7 days)', CAST(count_if(scrap_risk = 'TRUE') AS STRING) FROM gold_scrap_risk
# MAGIC UNION ALL SELECT 'Scrap & quality', 'Top scrap driver (ai_top_drivers)', max_by(concat(contributor, ' (+', change_pts, ' pts)'), change_pts) FROM scrap_drivers WHERE contributor <> 'all'
# MAGIC UNION ALL SELECT 'Downtime & cost', 'Unplanned downtime forecast, next quarter (hours)', format_number(sum(total_downtime_hours_forecast), 0) FROM downtime_forecast
# MAGIC UNION ALL SELECT 'Downtime & cost', 'Maintenance cost forecast, next quarter ($)', format_number(sum(total_maint_cost_forecast), 0) FROM cost_forecast
# MAGIC UNION ALL SELECT 'Downtime & cost', 'Top downtime driver (ai_top_drivers)', max_by(concat(contributor, ' (+', change_hours, ' h)'), change_hours) FROM downtime_drivers WHERE contributor <> 'all'
# MAGIC UNION ALL SELECT 'Maintenance text', 'Most common breakdown category (ai_classify)', max_by(predicted_failure_category, n) FROM (SELECT predicted_failure_category, count(*) AS n FROM wo_classified WHERE work_type IN ('Corrective', 'Emergency') GROUP BY 1)
# MAGIC UNION ALL SELECT 'Maintenance text', 'Assets with maintenance recommendations (ai_gen)', CAST(count(*) AS STRING) FROM maintenance_recommendations;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Your turn — ask anything, then build more
# MAGIC **Ask your own question:** pick one in the **`question`** widget, or type anything in **`custom_question`**, and re-run **step 8.1**. Click **Continue this conversation in Genie** to drill down with follow-ups and charts.

# COMMAND ----------

# DBTITLE 1,8.1 💬 Ask Genie your own question
question = dbutils.widgets.get("custom_question").strip() or dbutils.widgets.get("question")
ask(question)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8.2 🚀 Build more — ideas to take this further
# MAGIC | Idea | How | Effort |
# MAGIC |---|---|---|
# MAGIC | **Live historian data** | Stream tags with **Zerobus** or **Lakeflow Connect** into `sensor_readings`; run section 2 every hour as a Lakeflow Job | 1 hr |
# MAGIC | **Schedule the whole notebook** | Run sections 1–5 nightly as a **Lakeflow Job** on serverless; Genie and the dashboard pick up the new tables automatically | 15 min |
# MAGIC | **Classify new work orders as they arrive** | Swap step 5.1 for the **`ai_classify` AI Function task** in a Lakeflow Job (only new / changed rows each run) | 30 min |
# MAGIC | **Real-time scoring** | Train a failure model in MLflow on `equipment_features`, register it in Unity Catalog and serve it with **Model Serving**, keeping `ai_predict_class` as the baseline | 1 hr |
# MAGIC | **Push to the CMMS** | Write `maintenance_recommendations` back to SAP PM / Maximo as draft work orders (a Lakeflow Job calling the CMMS API) | 1 hr |
# MAGIC | **Give Genie tools** | Register UC SQL functions (e.g. `equipment_health(equipment_id)`) and add them to the agent, or expose them to other agents over **MCP** | 30 min |
# MAGIC | **Share Genie** with the plant | Open the Genie agent → **Share** → add your plant managers, reliability and quality groups | 2 min |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. What you just saw — and where to take it next
# MAGIC
# MAGIC * **Failure risk for every asset, from one SQL call.** `ai_predict_class` trained on 12 months of snapshots and ranked today's 200 assets, and `ai_predict_value` estimated the days left. MLflow scored both against a hold-out and the planted failures.
# MAGIC * **Anomalies caught per asset, as they happen.** `ai_detect_anomalies` learned each asset's own normal, using ambient temperature as a covariate, and flagged the last 7 days of vibration, temperature and oil readings.
# MAGIC * **Scrap risk before the run starts, and the reason it went up.** `ai_predict_class` and `ai_predict_value` scored tomorrow's runs, and `ai_top_drivers` named the bad lot and the night-shift operator.
# MAGIC * **Next quarter, planned.** `ai_forecast` projected unplanned downtime and maintenance cost with intervals, and `ai_top_drivers` explained the change.
# MAGIC * **Technician notes became signals.** `ai_classify`, `ai_analyze_sentiment`, `ai_summarize` and `ai_gen` turned free text into categories, warning signs, shift briefs and next actions.
# MAGIC * **Genie and a dashboard put it in front of the plant.** Plant managers ask in plain English, and Genie reads the precomputed tables. It never re-runs a model per question.
# MAGIC
# MAGIC **Production path**
# MAGIC 1. **Connect the real systems**: the historian, MES, QMS and CMMS. Swap the views in *Bring your own data* (step 0.8).
# MAGIC 2. **Schedule it**: anomalies hourly, predictions and briefs nightly, and forecasts weekly, as Lakeflow Jobs on serverless.
# MAGIC 3. **Share the Genie agent and the dashboard** with plant managers, reliability engineers and quality.
# MAGIC 4. **Graduate where needed**: real-time scoring with an MLflow model on Model Serving.
# MAGIC
# MAGIC **Docs:** [ai_predict_class](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_predict_class) · [ai_predict_value](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_predict_value) · [ai_detect_anomalies](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_detect_anomalies) · [ai_top_drivers](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_top_drivers) · [ai_forecast](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast) · [ai_classify](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) · [AI Function tasks](https://docs.databricks.com/aws/en/jobs/ai-function-task) · [MLflow](https://docs.databricks.com/aws/en/mlflow/) · [Genie](https://docs.databricks.com/aws/en/genie/)
