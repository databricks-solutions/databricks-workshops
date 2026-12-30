# Databricks notebook source

# MAGIC %md
# MAGIC # Demand Forecasting & Replenishment for Manufacturing
# MAGIC **For supply chain planners and demand managers:** one governed demand foundation that answers the weekly planning questions — *how much of each SKU will we need, is any demand abnormal, why did demand change, and what do we need to reorder?* AI Functions do the heavy lifting in SQL, MLflow shows you can trust the numbers, and Genie and an AI/BI dashboard put the answers in front of the business.
# MAGIC
# MAGIC **Industry:** Manufacturing, distribution & CPG — anyone who stocks parts, materials or finished goods
# MAGIC
# MAGIC Every supply chain team runs the same weekly fire drill: *How much of each SKU will we need? Are any demand patterns abnormal? Why did demand change? What do we need to reorder?* The answers live in the ERP's order history, the warehouse system's inventory, open purchase orders, the promotion calendar and a spreadsheet of commodity and freight indices.
# MAGIC This notebook connects all of them in **Unity Catalog** and answers each question **in SQL, in minutes, with no ML pipelines, feature stores or model endpoints to manage** — then proves the answers with **MLflow** and hands them to the business through **Genie**, so anyone can ask in plain English instead of writing SQL.
# MAGIC
# MAGIC | Section | Question | Databricks capability |
# MAGIC |---|---|---|
# MAGIC | **1 · Forecast** | What will demand be for each **SKU × location** over the next 90 days? | `ai_forecast` v2 with **future covariates** (promotions, commodity and freight indices) · **MLflow** backtest |
# MAGIC | **2 · Anomalies** | Which recent demand patterns were **abnormal** — spikes, drops, data errors? | `ai_detect_anomalies` (units, and revenue with promotion as a covariate) · **MLflow** detection rate vs the answer key |
# MAGIC | **3 · Drivers** | **Why** did demand change last quarter vs the quarter before? | `ai_top_drivers` (units and revenue) |
# MAGIC | **4 · Replenishment** | Which SKUs need to be **reordered** now, and how much? | forecast + inventory + open POs in SQL, `ai_gen` reorder narratives · **MLflow** |
# MAGIC | **5 · Orders & commentary** | Can we **classify orders** and write the weekly demand summary? | `ai_classify`, `ai_query` · **MLflow** classification accuracy |
# MAGIC | **6 · Wrap-up** | How does the business use this every day? | **Genie** agent, one-page **AI/BI dashboard**, **lineage**, the **MLflow** trust layer |
# MAGIC | 💬 | After sections 0–5: **ask Genie** the same question in plain English — no SQL | **Genie** agent on Unity Catalog |
# MAGIC | 🛠 | After sections 0–5: a **Try it yourself** exercise, and a *Build more* list at the end | |
# MAGIC
# MAGIC ---
# MAGIC ### How to run
# MAGIC 1. Keep the default **Serverless** compute. Steps that use `ai_forecast`, `ai_detect_anomalies` or `ai_top_drivers` (which run on Databricks SQL) automatically send their SQL to a **Serverless or Pro SQL warehouse** in your workspace (the notebook finds one for you).
# MAGIC 2. A **workspace admin** enables these on the **Previews** page (profile menu → *Previews*): **Predictive AI Functions** (Beta — `ai_detect_anomalies`) and the **AI Functions** previews (for `ai_gen`). `ai_forecast` v2 and `ai_top_drivers` are generally available (GA); some workspaces, such as those with the compliance security profile, also need **AI Forecast V2** turned on. **If any AI Function cell fails, this is the first thing to check.**
# MAGIC 3. Run **S.0–S.3** and set the widgets (`catalog`, `schema`, …) to a location where you can create tables. Then either **Run all** (about 15–20 minutes), or — better for learning — run section by section: each section ends with a **💬 Ask Genie** cell and a **🛠 Try it yourself** exercise.
# MAGIC 4. **Every section and cell is numbered** (S.1, 0.1, 1.1 …) — look for the number in each cell's title.
# MAGIC 5. **New to some of the code?** Ask **Genie Code** to explain any cell: click into it, open Genie Code and type `/explain` (or ask *"what does this cell do?"*).
# MAGIC
# MAGIC > ⚠️ **If an AI Function cell fails** (e.g. *function not found* / *not enabled*), a **workspace admin** needs to turn on the previews listed in step 2 above. Then re-run the failed cell. The `ai_forecast` and `ai_detect_anomalies` steps also fall back automatically (to `ai_forecast` v1 and a rolling-baseline detector) so the rest of the notebook keeps running — check the `model_version` / `method` column.
# MAGIC
# MAGIC > **No data? No problem.** Section 0 generates two years of a fictitious distributor's demand, inventory, purchase orders, promotions and external factors — with problems planted for the AI to find and an answer key (`ground_truth`) so MLflow can score the results. **Have your own data?** It can stay in whatever catalog and schema it lives in today — see *"Bring your own data"* (step 0.12).
# MAGIC
# MAGIC **Terms used in this notebook:** **SKU** = stock-keeping unit (one item) · **DC** = distribution center · **lead time** = days from placing a purchase order (PO) to receiving it · **safety stock** = extra days of cover held against surprises · **reorder point** = the stock level that triggers a new order · **days of supply** = available stock ÷ forecast daily demand · **MOQ** = minimum order quantity · **covariate** = an extra input the forecast can learn from (e.g. "is there a promotion that day?") · **MAPE / WAPE** = mean / weighted absolute percentage error.
# MAGIC
# MAGIC *All companies, products, locations and figures in this notebook are fictitious.*

# COMMAND ----------

# MAGIC %md
# MAGIC ## S. Setup — choose where to write the demo tables
# MAGIC Four short setup steps. The **widgets** (the notebook's parameters) drive everything below.
# MAGIC
# MAGIC | Step | What it does |
# MAGIC |---|---|
# MAGIC | **S.0** | Installs the Python libraries for the MLflow steps (`mlflow[databricks]>=3.9`, `scikit-learn`, `faker`, `databricks-sdk>=0.70`) and restarts Python |
# MAGIC | **S.1** | Creates the widgets |
# MAGIC | **S.2** | Selects the catalog and the `v2v_mfg_demand` schema (the bundle creates the schema), and turns the widget values into SQL session variables |
# MAGIC | **S.3** | Loads the Python helper functions used later (Unity Catalog links, SQL warehouse runner, Genie, MLflow, dashboard) |
# MAGIC
# MAGIC | Widget | Meaning | Default |
# MAGIC |---|---|---|
# MAGIC | `catalog` / `schema` | Where this notebook **writes** its tables in **Unity Catalog** (the demo data, every AI Function output, and — if you bring your own data — the views over it). Your source data can stay in any other catalog / schema (step 0.12). The deployed bundle creates the schema in the `workspace` catalog. Change both widgets only to use a schema that you created, never the one that holds your source tables | `workspace` / `v2v_mfg_demand` |
# MAGIC | `forecast_days` | Forecast horizon in days | `90` |
# MAGIC | `anomaly_threshold` | 0–1. Lower = more sensitive anomaly flagging | `0.95` |
# MAGIC | `llm_endpoint` | Pay-per-token Foundation Model endpoint `ai_query` uses for the weekly demand commentary | `databricks-claude-sonnet-4-5` |
# MAGIC | `question` / `custom_question` | What to ask Genie in step 8.1 | starter questions |
# MAGIC
# MAGIC > 🧭 **Where are the widgets?** They show up once you run **S.1**, in one of two places depending on your layout:
# MAGIC > * **A bar across the top** of the notebook (the classic layout), or
# MAGIC > * **A panel on the left-hand side** — click the **Parameters** icon (the parameters symbol in the left sidebar) to open it.
# MAGIC >
# MAGIC > Same widgets either way — use whichever you prefer.
# MAGIC
# MAGIC > 🔁 **Changed a widget?** Re-run **S.2 and S.3**, then the cells you want to refresh (or just **Run all**).

# COMMAND ----------

# DBTITLE 1,S.0 Install the libraries for the MLflow steps
# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.9" "scikit-learn>=1.5" faker "databricks-sdk>=0.70"

# COMMAND ----------

# DBTITLE 1,S.0b Restart Python so the new libraries load
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,S.1 Create the widgets (parameters)
# Widgets — they appear in the bar at the top of the notebook, or in the left-hand Parameters panel
GENIE_QUESTIONS = [
    "What's the forecasted demand for Fasteners at the Midwest DC next month?",
    "Which SKUs had demand anomalies in the last 30 days?",
    "What drove the change in demand last quarter?",
    "Which SKUs need to be reordered right now?",
    "What's the total estimated cost of all pending reorders?",
    "Which supplier has the most SKUs needing reorder?",
    "How much of last month's demand was promotion-driven?",
]
dbutils.widgets.text("catalog", "workspace", "1. Catalog")
dbutils.widgets.text("schema", "v2v_mfg_demand", "2. Schema")
dbutils.widgets.dropdown("forecast_days", "90", ["30", "60", "90"], "3. Forecast horizon (days)")
dbutils.widgets.dropdown("anomaly_threshold", "0.95", ["0.90", "0.95", "0.99"], "4. Anomaly sensitivity (lower = more alerts)")
dbutils.widgets.dropdown("llm_endpoint", "databricks-claude-sonnet-4-5",
                         ["databricks-claude-sonnet-4-5", "databricks-claude-sonnet-4-6", "databricks-meta-llama-3-3-70b-instruct"],
                         "5. LLM for ai_query")
dbutils.widgets.dropdown("question", GENIE_QUESTIONS[0], GENIE_QUESTIONS, "6. Ask Genie (any time)")
dbutils.widgets.text("custom_question", "", "7. ...or type your own Genie question")

# COMMAND ----------

# DBTITLE 1,S.2 Create the catalog & schema → session variables
# Changed a widget? Re-run this cell (S.2) and the helpers (S.3), then the cells you want to refresh.
cat = dbutils.widgets.get("catalog").strip() or "workspace"
sch = dbutils.widgets.get("schema").strip() or "v2v_mfg_demand"
if spark.sql(f"SHOW CATALOGS LIKE '{cat}'").count() == 0:   # an existing catalog is used as-is; only a missing one is created
    try:
        spark.sql(f"CREATE CATALOG `{cat}` COMMENT 'V2V workshop demos (synthetic data)'")
    except Exception as e:
        fallback = spark.sql("SELECT current_catalog()").first()[0]
        print(f"⚠️ Catalog '{cat}' doesn't exist and you can't create it — using the current catalog '{fallback}' instead.")
        cat = fallback
spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{cat}`.`{sch}` COMMENT 'Demand forecasting & replenishment for manufacturing (synthetic data)'")
spark.sql(f"USE `{cat}`.`{sch}`")

num = lambda name, default: float(dbutils.widgets.get(name) or default)
FORECAST_DAYS = int(num("forecast_days", 90))
spark.sql(f"DECLARE OR REPLACE VARIABLE forecast_days INT DEFAULT {FORECAST_DAYS}")
spark.sql(f"DECLARE OR REPLACE VARIABLE anomaly_threshold DOUBLE DEFAULT {num('anomaly_threshold', 0.95)}")
spark.sql(f"DECLARE OR REPLACE VARIABLE llm_endpoint STRING DEFAULT '{dbutils.widgets.get('llm_endpoint')}'")
# Quarter boundaries for ai_top_drivers: last full quarter (test) vs the quarter before it (control)
spark.sql("DECLARE OR REPLACE VARIABLE lfq_end DATE DEFAULT date_sub(date_trunc('QUARTER', current_date()), 1)")
spark.sql("DECLARE OR REPLACE VARIABLE lfq_start DATE DEFAULT CAST(date_trunc('QUARTER', lfq_end) AS DATE)")
spark.sql("DECLARE OR REPLACE VARIABLE pq_start DATE DEFAULT add_months(lfq_start, -3)")
display(spark.sql("""SELECT current_catalog() AS catalog, current_schema() AS schema, forecast_days, anomaly_threshold, llm_endpoint,
       concat('Q', quarter(lfq_end), ' ', year(lfq_end)) AS last_full_quarter, lfq_start, lfq_end, pq_start AS previous_quarter_start"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ### S.3 Load the helper functions
# MAGIC Step S.3 **doesn't create any tables or change any data** — it only defines Python helpers the rest of the notebook calls, so later cells stay short and readable:
# MAGIC
# MAGIC | Helper | Used in | What it does |
# MAGIC |---|---|---|
# MAGIC | `WorkspaceClient()`, `CATALOG`, `SCHEMA` | everywhere | Connects to this workspace with **your** identity and remembers where the demo tables live (from S.2) |
# MAGIC | `pick_warehouse()` / `run_on_sql_warehouse()` | steps 1.1, 1.3, 2.1, 2.2, 3.1, 3.2 | Finds a **Serverless or Pro SQL warehouse** and sends `ai_forecast` / `ai_detect_anomalies` / `ai_top_drivers` SQL to it *exactly as written* (these functions run on Databricks SQL), passing in your widget values as SQL variables (`forecast_days`, `anomaly_threshold`, `lfq_start`, `lfq_end`, `pq_start`, …) |
# MAGIC | `uc_url()`, `button()`, `show_uc_cards()` | step 0.9 and later | Builds clickable **Unity Catalog** links and the table cards (layer · rows · sample · lineage) |
# MAGIC | `ask_genie()`, `show_genie_answer()` — and `ask()`, defined with the agent in step 0.10 | every 💬 Ask Genie step | Asks the **Genie agent** a question through the Genie API and renders the answer, the SQL Genie wrote and a *Continue in Genie* link |
# MAGIC | `experiment()`, `show_run()`, `eval_dataset()` | steps 1.4, 2.3, 4.3, 5.3 | Opens the notebook's **MLflow experiment** — created with **Unity Catalog trace storage** (traces land in UC tables), reused only if it's active — shows a link to each run, and registers versioned **evaluation datasets in Unity Catalog** |
# MAGIC | `answer_key()` | steps 0.12b, 2.3, 4.3, 5.3 | Counts the rows of `ground_truth` — the demo's answer key, **or your own labeled outcomes** (step 0.12) — for an event type, so each MLflow accuracy check runs when its labels exist and skips cleanly when they don't |
# MAGIC | `publish_dashboard()` | step 6.2 | Creates / updates the one-page **AI/BI dashboard** with the Genie agent attached |
# MAGIC
# MAGIC When it finishes it prints the catalog / schema and the SQL warehouse it will use. **Re-run this cell whenever you change the `catalog` or `schema` widget** (after S.2).
# MAGIC
# MAGIC > 💡 **Don't fully understand a cell?** Ask **Genie Code** to explain it: click into the cell, open Genie Code and type `/explain` — or just ask *"what does this cell do?"* in plain English.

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

# ---------------------------------------------------------------- SQL warehouse (ai_forecast / ai_detect_anomalies / ai_top_drivers / Genie)
def pick_warehouse():
    # Serverless or Pro SQL warehouses only (skip Classic and real-time / special-purpose warehouses)
    whs = [x for x in w.warehouses.list() if str(x.warehouse_type).endswith("PRO")]
    if not whs:
        raise Exception("Create a Serverless or Pro SQL warehouse — ai_forecast, ai_detect_anomalies, ai_top_drivers and Genie run on Databricks SQL.")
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
        try:
            spark.sql(f"COMMENT ON TABLE {fq(t)} IS '{_q(desc)}'")
        except Exception:
            try:
                spark.sql(f"COMMENT ON VIEW {fq(t)} IS '{_q(desc)}'")   # your own data may be a view (step 0.12)
            except Exception:
                pass
        cols = None
        for (tt, col), cc in globals().get("COLUMN_COMMENTS", {}).items():
            if tt != t:
                continue
            cols = cols or [r.col_name for r in spark.sql(f"SHOW COLUMNS IN {fq(t)}").collect()]   # SQL, so VARIANT columns are fine
            if col in cols:
                try:
                    spark.sql(f"ALTER TABLE {fq(t)} ALTER COLUMN `{col}` COMMENT '{_q(cc)}'")
                except Exception:
                    try:   # your own data may be a view (step 0.12)
                        spark.sql(f"COMMENT ON COLUMN {fq(t)}.`{col}` IS '{_q(cc)}'")
                    except Exception:
                        pass   # no permission to comment — Genie still works, just with less context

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

def scatter_widget(ds, xcol, ycol, color, size, title, x, y, wd, h):
    fields = [{"name": c, "expression": f"`{c}`"} for c in [xcol, ycol, color, size] if c]
    enc = {"x": {"fieldName": xcol, "scale": {"type": "temporal"}, "displayName": xcol.replace("_", " ")},
           "y": {"fieldName": ycol, "scale": {"type": "quantitative"}, "displayName": ycol.replace("_", " ")}}
    if color: enc["color"] = {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color.replace("_", " ")}
    if size: enc["size"] = {"fieldName": size, "scale": {"type": "quantitative"}, "displayName": size.replace("_", " ")}
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": True, "fields": fields}}],
            "spec": {"version": 3, "widgetType": "scatter", "encodings": enc, "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def heatmap_widget(ds, xcol, ycol, val, title, x, y, wd, h):
    fields = [{"name": xcol, "expression": f"`{xcol}`"}, {"name": ycol, "expression": f"`{ycol}`"}, {"name": f"avg({val})", "expression": f"AVG(`{val}`)"}]
    enc = {"x": {"fieldName": xcol, "scale": {"type": "categorical"}, "axis": {"hideTitle": True}},
           "y": {"fieldName": ycol, "scale": {"type": "categorical"}, "axis": {"hideTitle": True}},
           "color": {"fieldName": f"avg({val})", "scale": {"type": "quantitative"}, "displayName": val.replace("_", " ")},
           "label": {"show": True}}
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": False, "fields": fields}}],
            "spec": {"version": 3, "widgetType": "heatmap", "encodings": enc, "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def pie_widget(ds, color, val, title, x, y, wd, h):
    fields = [{"name": color, "expression": f"`{color}`"}, {"name": f"sum({val})", "expression": f"SUM(`{val}`)"}]
    enc = {"angle": {"fieldName": f"sum({val})", "scale": {"type": "quantitative"}, "displayName": val.replace("_", " ")},
           "color": {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color.replace("_", " ")}, "label": {"show": True}}
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": False, "fields": fields}}],
            "spec": {"version": 3, "widgetType": "pie", "encodings": enc, "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}
def combo_widget(ds, xcol, bar, line, title, x, y, wd, h):
    fields = [{"name": xcol, "expression": f"`{xcol}`"}, {"name": f"sum({bar})", "expression": f"SUM(`{bar}`)"},
              {"name": f"avg({line})", "expression": f"AVG(`{line}`)"}]
    enc = {"x": {"fieldName": xcol, "scale": {"type": "temporal"}, "displayName": xcol.replace("_", " ")},
           "y": {"scale": {"type": "quantitative"},
                 "primary": {"fields": [{"fieldName": f"sum({bar})", "displayName": bar.replace("_", " ")}]},
                 "secondary": {"fields": [{"fieldName": f"avg({line})", "displayName": line.replace("_", " ")}]}},
           "label": {"show": False}}
    return {"widget": {"name": _wid(), "queries": [{"name": "main_query", "query": {"datasetName": ds, "disaggregated": False, "fields": fields}}],
            "spec": {"version": 1, "widgetType": "combo", "encodings": enc, "frame": {"title": title, "showTitle": True}}}, "position": _pos(x, y, wd, h)}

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
DASHBOARD_NAME = f"Demand forecasting & replenishment ({SCHEMA})"
EXPERIMENT_NAME = f"{NB_FOLDER}/Demand forecasting — AI Functions trust layer ({SCHEMA})"

# table -> (layer shown on the card, description, include in the Genie agent?)
TABLE_INFO = {
    # Source tables
    "products": ("Source", "Product/SKU master: 500 SKUs across 4 categories, 15 subcategories, 8 suppliers", True),
    "locations": ("Source", "Warehouse/plant locations: 8 sites across 5 regions", True),
    "demand_history": ("Source", "Daily demand by SKU × location: 2 years of orders, shipments, backorders, revenue", True),
    "inventory_snapshots": ("Source", "Daily inventory position: on-hand, in-transit, allocated, available", True),
    "purchase_orders": ("Source", "Replenishment POs placed with suppliers", True),
    "promotion_calendar": ("Source", "Planned and past promotions by subcategory (covers the forecast window)", True),
    "external_factors": ("Source", "Daily covariates: commodity price index, freight cost index, weather severity (incl. 90 days of projections)", False),
    "customer_orders": ("Source", "Large customer orders from the last 60 days with the buyer's free-text note", False),
    "ground_truth": ("Answer key", "Known outcomes MLflow scores against: the planted events in the demo, or your own labeled outcomes (step 0.12)", False),
    # AI Function outputs
    "demand_forecast": ("ai_forecast", "SKU × location daily forecast for the horizon, with 90% prediction interval", True),
    "forecast_backtest": ("MLflow", "Backtest: the same forecast with history cut 90 days early, vs actuals", False),
    "demand_anomalies": ("ai_detect_anomalies", "Demand anomalies (last 90 days): expected value, bounds, anomaly score per day", True),
    "revenue_anomalies": ("ai_detect_anomalies", "Revenue anomalies (last 90 days) with promotion as covariate", False),
    "demand_drivers": ("ai_top_drivers", "What explains last quarter's demand change vs the quarter before", True),
    "revenue_drivers": ("ai_top_drivers", "What explains last quarter's revenue change vs the quarter before", True),
    "order_classifications": ("ai_classify", "Recent large orders classified by type (Regular, Promotional, Seasonal, …)", True),
    # Gold / insight tables
    "reorder_signals": ("Insight", "Reorder point, suggested qty, urgency per SKU × location", True),
    "reorder_narratives": ("ai_gen", "AI-generated reorder recommendation per SKU needing reorder", True),
    "demand_commentary": ("ai_query", "Weekly demand summary commentary", True),
}
ROLE_COLOR.update({"Source": "#5A6F77", "Insight": "#00A972", "Answer key": "#98102A", "MLflow": "#0B2026"})

def answer_key(*event_types):
    """How many ground_truth rows exist for these event types. ground_truth is the demo's answer key — or YOUR labeled
    outcomes (confirmed anomalies, late POs, true order types; see step 0.12). The MLflow checks run only when their rows exist."""
    if "ground_truth" not in existing_tables():
        return 0
    return spark.sql("SELECT count(*) FROM ground_truth WHERE event_type IN (" + ", ".join(f"'{e}'" for e in event_types) + ")").first()[0]
print(f"Writing to {CATALOG}.{SCHEMA} · SQL warehouse for ai_forecast / ai_detect_anomalies / ai_top_drivers / Genie: '{WAREHOUSE.name}'")
displayHTML(button(f"Open {CATALOG}.{SCHEMA} in Unity Catalog", uc_url(CATALOG, SCHEMA), "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Generate synthetic data *(bringing your own data? skip 0.1–0.8 — see step 0.12)*
# MAGIC
# MAGIC **Ironridge Supply Co.** (fictitious) is a mid-market manufacturer and distributor that stocks **500 SKUs** — raw materials, components, finished goods and packaging — at **8 warehouses and plants in 5 US regions**. Its **~210 fast-moving SKU × location series** carry the demand; the rest of the catalog is slow movers. All core tables are generated **in SQL** with seeded `xxhash64` draws (no Python random libraries), and every date is relative to today, so the data always looks current:
# MAGIC
# MAGIC | Step | Table | What's in it |
# MAGIC |---|---|---|
# MAGIC | 0.1 | `products` | 500 SKUs: category, subcategory, supplier, unit cost / price, lead time, MOQ, safety stock days, shelf life (food items) |
# MAGIC | 0.2 | `locations` | 8 sites: plants, distribution centers, regional warehouses |
# MAGIC | 0.3 | `external_factors`, `promotion_calendar` | Daily commodity / freight / weather indices (**2 years + 90 days of projections**) and ~45 promotions (**including upcoming ones**) |
# MAGIC | 0.4 | `demand_history` | **Exactly one row per day × SKU × location**, 2 years: units ordered, shipped and backordered, revenue, orders, promotion and holiday flags |
# MAGIC | 0.5 | `inventory_snapshots`, `purchase_orders` | A day-by-day replenishment simulation: weekly reviews, POs to suppliers, receipts, stock on hand |
# MAGIC | 0.6 | `customer_orders` | ~250 large orders from the last 60 days with the buyer's free-text note — about a third deliberately ambiguous (e.g. a routine order that mentions the season) |
# MAGIC
# MAGIC …and **planted patterns** for the AI Functions to find, every one recorded in **`ground_truth`**:
# MAGIC
# MAGIC | Section | Planted pattern |
# MAGIC |---|---|
# MAGIC | 1 · Forecast | **Seasonality** (food peaks in Q4, construction in Q2–Q3), **trends** (~25 SKUs up, ~15 down), **promotion lifts** of 2–5× — and promotions on the calendar *inside* the forecast window |
# MAGIC | 2 · Anomalies | **30 demand anomalies** in the last 90 days: panic-buying spikes, data-entry errors (an extra zero) and customer supply disruptions |
# MAGIC | 3 · Drivers | **Packaging demand up 40%** from the start of last quarter (a new e-commerce customer) |
# MAGIC | 4 · Replenishment | **One supplier ships 2–3 weeks late** on recent POs, so its SKUs run short |
# MAGIC | 5 · Orders | The **true type of every large order** (regular, promotional, seasonal, new customer, safety stock, forward buy) |
# MAGIC
# MAGIC > ⚠️ **Section 0 starts fresh:** it replaces the demo tables in the schema from S.2. **Don't run it against a schema that holds your own data** — skip to step 0.12 instead.

# COMMAND ----------

# DBTITLE 1,0.1 Generate products — 500 SKUs, 4 categories, 15 subcategories, 8 suppliers
# MAGIC %sql
# MAGIC -- 0.1 products: 500 SKUs in 4 categories, 15 subcategories and 8 suppliers
# MAGIC CREATE OR REPLACE TABLE products AS
# MAGIC WITH profile AS (   -- one row per subcategory: prefix, number of SKUs, supplier, lead time, safety stock days, MOQ, typical unit cost, shelf life
# MAGIC SELECT * FROM VALUES
# MAGIC   ('Raw Materials',  'Resins',                'RES', 33, 'Keystone Polymers',          21, 10,  40,   38.0,  NULL),
# MAGIC   ('Raw Materials',  'Steel Bar',             'STL', 33, 'Great Lakes Steel',          28, 12,  20,  112.0,  NULL),
# MAGIC   ('Raw Materials',  'Flour',                 'FLR', 34, 'Prairie Mills',               7,  5, 100,   14.5,  180),
# MAGIC   ('Raw Materials',  'Cheese',                'CHS', 33, 'Dairyland Cooperative',       5,  4,  60,   42.0,   90),
# MAGIC   ('Components',     'Fasteners',             'FAS', 34, 'Midwest Fastener Supply',    14,  7, 500,    0.42, NULL),
# MAGIC   ('Components',     'Bearings',              'BRG', 33, 'Precision Bearing Co.',      35, 14,  50,    9.80, NULL),
# MAGIC   ('Components',     'Electrical Connectors', 'ELC', 33, 'Precision Bearing Co.',      30, 12, 200,    1.65, NULL),
# MAGIC   ('Components',     'Hydraulic Fittings',    'HYD', 34, 'Midwest Fastener Supply',    21, 10, 100,    6.40, NULL),
# MAGIC   ('Finished Goods', 'Power Tools',           'PWT', 33, 'Summit Tool Works',          45, 14,  12,   86.0,  NULL),
# MAGIC   ('Finished Goods', 'Sealants & Adhesives',  'SEA', 33, 'Summit Tool Works',          14,  7,  48,    5.90, NULL),
# MAGIC   ('Finished Goods', 'Baking Mixes',          'BAK', 34, 'Prairie Mills',              10,  6, 120,    3.20,  270),
# MAGIC   ('Finished Goods', 'Snack Bars',            'SNK', 33, 'Prairie Mills',              10,  6, 240,    1.10,  240),
# MAGIC   ('Packaging',      'Corrugated Boxes',      'BOX', 34, 'Cascade Packaging',           7,  5, 500,    0.85, NULL),
# MAGIC   ('Packaging',      'Stretch Film',          'FLM', 33, 'Keystone Polymers',          14,  7,  36,   24.0,  NULL),
# MAGIC   ('Packaging',      'Pallets',               'PAL', 33, 'Cascade Packaging',           5,  4,  60,   11.5,  NULL)
# MAGIC AS t(category, subcategory, prefix, n_skus, supplier, lead_time_days, safety_stock_days, min_order_qty, unit_cost, shelf_life_days)
# MAGIC ), name_parts AS (   -- stem x variant gives every SKU a distinct, realistic name
# MAGIC SELECT * FROM VALUES
# MAGIC   ('Resins',                array('HDPE Pellets', 'PP Copolymer', 'ABS Resin', 'PET Flake', 'Nylon 6 Pellets', 'PVC Compound'), array('25 kg bag', '50 kg bag', 'Natural', 'Black', 'UV-stabilized', 'Food grade')),
# MAGIC   ('Steel Bar',             array('Cold-Rolled Bar', 'Hot-Rolled Flat Bar', 'Rebar #4', 'Round Bar 1018', 'Square Bar A36', 'Hex Bar 12L14'), array('10 ft', '12 ft', '20 ft', '1/2 in', '3/4 in', '1 in')),
# MAGIC   ('Flour',                 array('All-Purpose Flour', 'Bread Flour', 'Whole Wheat Flour', 'Pastry Flour', 'High-Gluten Flour', 'Rye Flour'), array('50 lb bag', '25 lb bag', 'Bleached', 'Unbleached', 'Organic', 'Enriched')),
# MAGIC   ('Cheese',                array('Cheddar Block', 'Mozzarella Shred', 'Parmesan Grated', 'Provolone Slice', 'Monterey Jack', 'Swiss Block'), array('5 lb', '10 lb', '20 lb case', 'Mild', 'Sharp', 'Low-moisture')),
# MAGIC   ('Fasteners',             array('Hex Bolt', 'Lag Screw', 'Carriage Bolt', 'Wood Screw', 'Machine Screw', 'Anchor Bolt'), array('1/4 x 2 in', '3/8 x 3 in', '1/2 x 4 in', '#8 x 1-1/4 in', 'M10 x 50', '5/16 x 2-1/2 in')),
# MAGIC   ('Bearings',              array('Deep Groove Ball Bearing', 'Tapered Roller Bearing', 'Pillow Block Bearing', 'Needle Bearing', 'Thrust Bearing', 'Flange Bearing'), array('6205-2RS', '6304-ZZ', '30206', 'UCP205', '51105', 'UCF208')),
# MAGIC   ('Electrical Connectors', array('Butt Splice', 'Ring Terminal', 'Spade Connector', 'Wire Nut', 'Heat-Shrink Connector', 'Terminal Block'), array('22-18 AWG', '16-14 AWG', '12-10 AWG', '100 pk', '500 pk', '12-pole')),
# MAGIC   ('Hydraulic Fittings',    array('JIC Swivel', 'NPT Elbow', 'ORB Adapter', 'Quick Coupler', 'Hose Barb', 'Tee Fitting'), array('1/4 in', '3/8 in', '1/2 in', '3/4 in', 'Steel', 'Brass')),
# MAGIC   ('Power Tools',           array('Cordless Drill', 'Impact Driver', 'Circular Saw', 'Angle Grinder', 'Reciprocating Saw', 'Rotary Hammer'), array('18V', '20V', '12V kit', 'Brushless', 'Bare tool', '2-battery kit')),
# MAGIC   ('Sealants & Adhesives',  array('Silicone Sealant', 'Construction Adhesive', 'Polyurethane Caulk', 'Epoxy Kit', 'Thread Locker', 'Acrylic Caulk'), array('10 oz tube', '28 oz tube', 'Clear', 'White', 'Gray', '12 pk')),
# MAGIC   ('Baking Mixes',          array('Pancake Mix', 'Brownie Mix', 'Muffin Mix', 'Cornbread Mix', 'Pizza Dough Mix', 'Cookie Mix'), array('5 lb', '25 lb', 'Buttermilk', 'Gluten-free', 'Chocolate', 'Classic')),
# MAGIC   ('Snack Bars',            array('Granola Bar', 'Protein Bar', 'Fruit & Nut Bar', 'Oat Bar', 'Rice Crisp Bar', 'Energy Bar'), array('12 ct', '24 ct', 'Honey Oat', 'Peanut Butter', 'Chocolate Chip', 'Berry')),
# MAGIC   ('Corrugated Boxes',      array('RSC Shipping Box', 'Die-Cut Mailer', 'Double-Wall Box', 'Pizza Box', 'Gaylord Box', 'Bookfold Mailer'), array('12x12x12', '16x12x8', '18x18x24', '9x6x4', '48x40x36', '24x18x6')),
# MAGIC   ('Stretch Film',          array('Hand Stretch Film', 'Machine Stretch Film', 'Pre-Stretched Film', 'Blown Film', 'Cast Film', 'UVI Film'), array('18 in x 1500 ft', '20 in x 5000 ft', '80 ga', '63 ga', '47 ga', 'Black')),
# MAGIC   ('Pallets',               array('GMA Wood Pallet', 'Heat-Treated Pallet', 'Plastic Pallet', 'Half Pallet', 'Block Pallet', 'Export Pallet'), array('48x40', '48x48', '42x42', '40x24', 'Grade A', 'Grade B'))
# MAGIC AS t(subcategory, stems, variants)
# MAGIC ), s AS (
# MAGIC   SELECT p.*, n.stems, n.variants, k AS n
# MAGIC   FROM profile p JOIN name_parts n USING (subcategory)
# MAGIC   LATERAL VIEW explode(sequence(1, p.n_skus)) e AS k
# MAGIC )
# MAGIC SELECT concat(prefix, '-', lpad(CAST(n AS STRING), 4, '0')) AS sku,
# MAGIC        concat(element_at(stems, 1 + pmod(n - 1, 6)), ' ', element_at(variants, 1 + pmod(CAST((n - 1) / 6 AS INT), 6)),
# MAGIC               CASE WHEN n > 36 THEN concat(' (', CAST(n AS STRING), ')') ELSE '' END) AS product_name,
# MAGIC        category, subcategory,
# MAGIC        round(unit_cost * (0.7 + 0.6 * pmod(xxhash64(prefix, n, 'cost'), 1000) / 1000.0), 2) AS unit_cost,
# MAGIC        round(unit_cost * (0.7 + 0.6 * pmod(xxhash64(prefix, n, 'cost'), 1000) / 1000.0) * (1.35 + 0.35 * pmod(xxhash64(prefix, n, 'margin'), 1000) / 1000.0), 2) AS unit_price,
# MAGIC        greatest(3, CAST(round(lead_time_days * (0.8 + 0.4 * pmod(xxhash64(prefix, n, 'lt'), 1000) / 1000.0)) AS INT)) AS lead_time_days,
# MAGIC        min_order_qty, safety_stock_days, supplier, shelf_life_days
# MAGIC FROM s;
# MAGIC
# MAGIC SELECT category, subcategory, supplier, count(*) AS skus, round(avg(unit_cost), 2) AS avg_unit_cost, round(avg(lead_time_days)) AS avg_lead_time_days, any_value(shelf_life_days) AS shelf_life_days
# MAGIC FROM products GROUP BY ALL ORDER BY category, subcategory;

# COMMAND ----------

# DBTITLE 1,0.2 Generate locations — 8 sites in 5 regions
# MAGIC %sql
# MAGIC -- 0.2 locations: 8 sites in 5 regions
# MAGIC CREATE OR REPLACE TABLE locations AS
# MAGIC SELECT * FROM VALUES
# MAGIC   ('L01', 'Midwest DC',                  'Distribution Center', 'Midwest',   'IL'),
# MAGIC   ('L02', 'Northeast DC',                'Distribution Center', 'Northeast', 'NJ'),
# MAGIC   ('L03', 'Southeast DC',                'Distribution Center', 'Southeast', 'GA'),
# MAGIC   ('L04', 'West DC',                     'Distribution Center', 'West',      'CA'),
# MAGIC   ('L05', 'Dallas Regional Warehouse',   'Regional Warehouse',  'Central',   'TX'),
# MAGIC   ('L06', 'Toledo Plant',                'Plant',               'Midwest',   'OH'),
# MAGIC   ('L07', 'Charlotte Plant',             'Plant',               'Southeast', 'NC'),
# MAGIC   ('L08', 'Portland Regional Warehouse', 'Regional Warehouse',  'West',      'OR')
# MAGIC AS t(location_id, location_name, location_type, region, state);
# MAGIC
# MAGIC SELECT * FROM locations ORDER BY location_id;

# COMMAND ----------

# DBTITLE 1,0.3 Generate external factors and the promotion calendar (incl. the forecast window)
# MAGIC %sql
# MAGIC -- 0.3a external_factors: 2 years of history + 90 days of projections (commodity futures, freight-rate outlook, weather outlook)
# MAGIC CREATE OR REPLACE TABLE external_factors AS
# MAGIC WITH d AS (
# MAGIC   SELECT explode(sequence(date_sub(current_date(), 730), date_add(current_date(), 90))) AS factor_date
# MAGIC ), z AS (
# MAGIC   SELECT factor_date, datediff(factor_date, date_sub(current_date(), 730)) AS t,
# MAGIC          pmod(xxhash64(factor_date, 'cpi'), 1000) / 1000.0 - 0.5 AS e_cpi,
# MAGIC          pmod(xxhash64(factor_date, 'frt'), 1000) / 1000.0 - 0.5 AS e_frt,
# MAGIC          pmod(xxhash64(factor_date, 'wx'), 1000) / 1000.0 AS u_wx
# MAGIC   FROM d
# MAGIC )
# MAGIC SELECT factor_date,
# MAGIC        -- commodity price index: random walk around 100 with a slow cycle
# MAGIC        round(100 + 8 * sin(2 * pi() * t / 540.0) + 1.6 * sum(e_cpi) OVER (ORDER BY factor_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW), 2) AS commodity_price_index,
# MAGIC        -- freight cost index: drifts up ~4% a year and peaks every Q4
# MAGIC        round(100 + 0.011 * t + 6 * cos(2 * pi() * (dayofyear(factor_date) - 320) / 365.25) + 1.2 * sum(e_frt) OVER (ORDER BY factor_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW), 2) AS freight_cost_index,
# MAGIC        -- weather severity 0-10: worse in winter, with occasional storms
# MAGIC        round(least(10, greatest(0, 3 + 2.5 * cos(2 * pi() * (dayofyear(factor_date) - 15) / 365.25) + CASE WHEN u_wx > 0.96 THEN 5 ELSE 2 * u_wx END)), 1) AS weather_severity,
# MAGIC        factor_date >= current_date() AS is_projection
# MAGIC FROM z;
# MAGIC
# MAGIC -- 0.3b promotion_calendar: ~45 national promotions on 5 promoted subcategories, every ~12 weeks each — including the next few weeks
# MAGIC CREATE OR REPLACE TABLE promotion_calendar AS
# MAGIC WITH c AS (
# MAGIC   SELECT s.subcategory, s.i, j,
# MAGIC          date_add(date_sub(current_date(), 730), 40 + j * 84 + s.i * 15 + CAST(pmod(xxhash64(s.subcategory, j, 'start'), 9) AS INT)) AS start_date,
# MAGIC          7 + CAST(pmod(xxhash64(s.subcategory, j, 'len'), 8) AS INT) AS days,
# MAGIC          round(2.0 + 3.0 * pmod(xxhash64(s.subcategory, j, 'lift'), 1000) / 1000.0, 2) AS planned_lift,
# MAGIC          10 + 5 * CAST(pmod(xxhash64(s.subcategory, j, 'disc'), 4) AS INT) AS discount_pct
# MAGIC   FROM VALUES ('Cheese', 0), ('Power Tools', 1), ('Sealants & Adhesives', 2), ('Baking Mixes', 3), ('Snack Bars', 4) AS s(subcategory, i)
# MAGIC   LATERAL VIEW explode(sequence(0, 8)) e AS j
# MAGIC )
# MAGIC SELECT concat('PRM-', lpad(CAST(row_number() OVER (ORDER BY start_date, subcategory) AS STRING), 3, '0')) AS promo_id,
# MAGIC        subcategory, start_date, date_add(start_date, days - 1) AS end_date, discount_pct, planned_lift,
# MAGIC        concat(CASE pmod(j, 3) WHEN 0 THEN 'National feature: ' WHEN 1 THEN 'Distributor rebate: ' ELSE 'Seasonal flyer: ' END, subcategory, ' ', discount_pct, '% off') AS description
# MAGIC FROM c
# MAGIC WHERE start_date <= date_add(current_date(), 80);
# MAGIC
# MAGIC SELECT p.promo_id, p.subcategory, p.start_date, p.end_date, p.discount_pct, p.description,
# MAGIC        CASE WHEN p.start_date > current_date() THEN 'upcoming' WHEN p.end_date >= current_date() THEN 'running now' ELSE 'past' END AS status
# MAGIC FROM promotion_calendar p WHERE p.end_date >= date_sub(current_date(), 60) ORDER BY p.start_date;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.4 Daily demand — the core table
# MAGIC `demand_history` is a **grid**: every active SKU × location × day gets exactly one row, so there is **never a duplicate timestamp in a series** — `ai_detect_anomalies` requires unique timestamps per series (and at most 8,192 rows per series; 730 daily rows is well under). Demand = base volume × weekday pattern × seasonality × trend × promotion lift × weather (construction items) × commodity price effect (raw materials) × holiday effect × noise, plus the planted anomalies and the Packaging shift.

# COMMAND ----------

# DBTITLE 1,0.4 Generate 2 years of daily demand + the answer key
# MAGIC %sql
# MAGIC -- 0.4 demand_history: exactly one row per (demand_date, sku, location_id) — the grid below is the table, no GROUP BY needed
# MAGIC CREATE OR REPLACE TABLE demand_history AS
# MAGIC WITH profile AS (   -- demand shape per subcategory: base units / day at a typical site, seasonality, does it get promoted?
# MAGIC   SELECT * FROM VALUES
# MAGIC     ('Resins', 55, 'none', 0.0), ('Steel Bar', 30, 'construction', 0.30), ('Flour', 160, 'food', 0.30), ('Cheese', 70, 'food', 0.30),
# MAGIC     ('Fasteners', 900, 'construction', 0.35), ('Bearings', 80, 'none', 0.0), ('Electrical Connectors', 300, 'none', 0.0),
# MAGIC     ('Hydraulic Fittings', 120, 'construction', 0.25), ('Power Tools', 18, 'construction', 0.25), ('Sealants & Adhesives', 140, 'construction', 0.35),
# MAGIC     ('Baking Mixes', 220, 'food', 0.40), ('Snack Bars', 420, 'food', 0.20), ('Corrugated Boxes', 1100, 'none', 0.0), ('Stretch Film', 45, 'none', 0.0),
# MAGIC     ('Pallets', 160, 'none', 0.0)
# MAGIC   AS t(subcategory, base_units, season, season_amp)
# MAGIC ), loc_factor AS (
# MAGIC   SELECT * FROM VALUES ('L01', 1.30), ('L02', 1.20), ('L03', 1.10), ('L04', 1.25), ('L05', 0.90), ('L06', 0.75), ('L07', 0.70), ('L08', 0.80) AS t(location_id, f)
# MAGIC ), series AS (      -- ~210 active series: the 7 fast movers of each subcategory, each stocked at 2 of the 8 sites
# MAGIC   SELECT p.sku, p.category, p.subcategory, p.unit_price, l.location_id, l.f AS loc_f, pr.base_units, pr.season, pr.season_amp,
# MAGIC          0.4 + 1.2 * pmod(xxhash64(p.sku, 'size'), 1000) / 1000.0 AS sku_f,
# MAGIC          CASE WHEN pmod(xxhash64(p.sku, 'trend'), 7) IN (0, 1) THEN 0.15 + 0.20 * pmod(xxhash64(p.sku, 'g'), 1000) / 1000.0
# MAGIC               WHEN pmod(xxhash64(p.sku, 'trend'), 7) = 2 THEN -0.10 - 0.15 * pmod(xxhash64(p.sku, 'g'), 1000) / 1000.0 ELSE 0.0 END AS growth
# MAGIC   FROM products p
# MAGIC   JOIN profile pr USING (subcategory)
# MAGIC   CROSS JOIN loc_factor l
# MAGIC   WHERE CAST(substr(p.sku, 5) AS INT) <= 7
# MAGIC     AND (l.location_id = concat('L0', 1 + pmod(CAST(substr(p.sku, 5) AS INT) + pmod(xxhash64(p.subcategory), 8), 8))
# MAGIC       OR l.location_id = concat('L0', 1 + pmod(CAST(substr(p.sku, 5) AS INT) + pmod(xxhash64(p.subcategory), 8) + 4, 8)))
# MAGIC ), days AS (
# MAGIC   SELECT d AS demand_date, datediff(d, date_sub(current_date(), 730)) AS t, dayofweek(d) AS dow, dayofyear(d) AS doy
# MAGIC   FROM (SELECT explode(sequence(date_sub(current_date(), 730), date_sub(current_date(), 1))) AS d)
# MAGIC ), holidays AS (    -- US holidays (New Year, Memorial Day, July 4, Labor Day, Thanksgiving, Christmas)
# MAGIC   SELECT explode(array(make_date(y, 1, 1), date_sub(next_day(make_date(y, 6, 1), 'MON'), 7), make_date(y, 7, 4),
# MAGIC                        next_day(make_date(y, 8, 31), 'MON'), date_add(next_day(make_date(y, 10, 31), 'THU'), 21), make_date(y, 12, 25))) AS h
# MAGIC   FROM (SELECT explode(sequence(year(current_date()) - 2, year(current_date()) + 1)) AS y)
# MAGIC ), promo AS (
# MAGIC   SELECT DISTINCT subcategory, explode(sequence(start_date, end_date)) AS demand_date, planned_lift, discount_pct FROM promotion_calendar
# MAGIC ), grid AS (
# MAGIC   SELECT s.*, d.*, ef.commodity_price_index, ef.weather_severity,
# MAGIC          pm.planned_lift, pm.discount_pct,
# MAGIC          EXISTS (SELECT 1 FROM holidays WHERE h = d.demand_date) AS is_holiday,
# MAGIC          EXISTS (SELECT 1 FROM holidays WHERE abs(datediff(h, d.demand_date)) BETWEEN 1 AND 3) AS near_holiday,
# MAGIC          pmod(xxhash64(s.sku, s.location_id, d.demand_date, 'n1'), 1000) / 1000.0 + pmod(xxhash64(s.sku, s.location_id, d.demand_date, 'n2'), 1000) / 1000.0 AS noise
# MAGIC   FROM series s CROSS JOIN days d
# MAGIC   LEFT JOIN external_factors ef ON ef.factor_date = d.demand_date
# MAGIC   LEFT JOIN promo pm ON pm.subcategory = s.subcategory AND pm.demand_date = d.demand_date
# MAGIC ), shaped AS (
# MAGIC   SELECT *,
# MAGIC     base_units * sku_f * loc_f
# MAGIC     * CASE dow WHEN 1 THEN 0.15 WHEN 7 THEN 0.35 WHEN 2 THEN 1.10 WHEN 3 THEN 1.15 WHEN 4 THEN 1.10 WHEN 5 THEN 1.05 ELSE 1.00 END
# MAGIC     * CASE season WHEN 'construction' THEN 1 + season_amp * cos(2 * pi() * (doy - 182) / 365.25)
# MAGIC                   WHEN 'food' THEN 1 + season_amp * cos(2 * pi() * (doy - 335) / 365.25) ELSE 1 END
# MAGIC     * pow(1 + growth, t / 365.0)
# MAGIC     * CASE WHEN category = 'Packaging' AND demand_date >= lfq_start THEN 1.40 ELSE 1 END         -- planted demand shift
# MAGIC     * CASE WHEN season = 'construction' THEN 1 - 0.03 * weather_severity ELSE 1 END
# MAGIC     * CASE WHEN category = 'Raw Materials' THEN 1 + 0.004 * (100 - commodity_price_index) ELSE 1 END
# MAGIC     * coalesce(planned_lift * (0.85 + 0.3 * pmod(xxhash64(sku, location_id, demand_date, 'pl'), 1000) / 1000.0), 1)  -- promotions
# MAGIC     * CASE WHEN is_holiday THEN 0.25 WHEN near_holiday AND season = 'food' THEN 1.25 WHEN near_holiday THEN 0.9 ELSE 1 END
# MAGIC     * (0.75 + 0.25 * noise) AS expected_units
# MAGIC   FROM grid
# MAGIC ), planted AS (     -- 30 planted demand anomalies in the last 90 days, on weekdays outside any promotion
# MAGIC   SELECT sku, location_id, demand_date AS start_date, kind,
# MAGIC          row_number() OVER (ORDER BY xxhash64(sku, location_id, 'anomaly')) AS k
# MAGIC   FROM (
# MAGIC     SELECT sku, location_id, demand_date,
# MAGIC            element_at(array('panic_buying_spike', 'data_entry_error', 'supply_disruption_drop'), 1 + CAST(pmod(xxhash64(sku, location_id, 'kind'), 3) AS INT)) AS kind
# MAGIC     FROM shaped
# MAGIC     WHERE demand_date BETWEEN date_sub(current_date(), 85) AND date_sub(current_date(), 6) AND dow BETWEEN 2 AND 4
# MAGIC       AND planned_lift IS NULL AND NOT is_holiday AND NOT near_holiday
# MAGIC     QUALIFY row_number() OVER (PARTITION BY sku, location_id ORDER BY xxhash64(sku, location_id, demand_date, 'when')) = 1
# MAGIC   )
# MAGIC   QUALIFY k <= 30
# MAGIC ), anomaly_days AS (
# MAGIC   SELECT p.sku, p.location_id, p.kind, p.k, date_add(p.start_date, o) AS demand_date
# MAGIC   FROM planted p LATERAL VIEW explode(sequence(0, CASE p.kind WHEN 'data_entry_error' THEN 0 WHEN 'panic_buying_spike' THEN 1 ELSE 2 END)) e AS o
# MAGIC )
# MAGIC SELECT s.demand_date, s.sku, s.location_id,
# MAGIC        CAST(round(s.expected_units * CASE a.kind WHEN 'data_entry_error' THEN 10.0 WHEN 'panic_buying_spike' THEN 4.0 + 2.0 * s.noise / 2
# MAGIC                                                  WHEN 'supply_disruption_drop' THEN 0.08 ELSE 1 END) AS INT) AS units_ordered,
# MAGIC        CAST(NULL AS INT) AS units_shipped, CAST(NULL AS INT) AS units_backordered,       -- filled in by the inventory simulation (step 0.5)
# MAGIC        CAST(NULL AS DOUBLE) AS revenue,
# MAGIC        CAST(NULL AS INT) AS order_count,
# MAGIC        s.planned_lift IS NOT NULL AS is_promotion,
# MAGIC        s.near_holiday OR s.is_holiday AS is_holiday_adjacent,
# MAGIC        -- working columns for step 0.5 (dropped there): net unit price after promotion discount, and the planted anomaly
# MAGIC        s.unit_price * (1 - coalesce(s.discount_pct, 0) / 100.0) AS _net_price,
# MAGIC        a.kind AS _planted_anomaly, a.k AS _anomaly_no
# MAGIC FROM shaped s
# MAGIC LEFT JOIN anomaly_days a USING (sku, location_id, demand_date);
# MAGIC
# MAGIC -- ground_truth: every planted event — what the AI Functions should find and MLflow scores against
# MAGIC CREATE OR REPLACE TABLE ground_truth AS
# MAGIC SELECT concat('GT-A', lpad(CAST(_anomaly_no AS STRING), 3, '0')) AS event_id, 'demand_anomaly' AS event_type, sku, location_id, demand_date AS event_date,
# MAGIC        CAST(NULL AS STRING) AS entity_id,
# MAGIC        CASE _planted_anomaly WHEN 'panic_buying_spike' THEN 'Panic buying: 4-6x normal demand for 2 days'
# MAGIC                              WHEN 'data_entry_error' THEN 'Data entry error: an extra zero on the order quantity (10x)'
# MAGIC                              ELSE 'Supply disruption at the customer: demand drops ~90% for 3 days' END AS description,
# MAGIC        CAST(units_ordered AS DOUBLE) AS actual_value
# MAGIC FROM demand_history WHERE _planted_anomaly IS NOT NULL
# MAGIC UNION ALL
# MAGIC SELECT promo_id, 'promotion', NULL, NULL, start_date, subcategory,
# MAGIC        concat(description, ' (', start_date, ' to ', end_date, ', planned lift ', planned_lift, 'x)'), planned_lift
# MAGIC FROM promotion_calendar
# MAGIC UNION ALL
# MAGIC SELECT 'GT-SHIFT', 'demand_shift', NULL, NULL, lfq_start, 'Packaging',
# MAGIC        'Packaging demand up 40% from the start of last quarter (a new e-commerce fulfillment customer) — what ai_top_drivers should find', 1.40;
# MAGIC
# MAGIC SELECT d.demand_date, d.sku, p.product_name, d.location_id, d.units_ordered, d.is_promotion, d.is_holiday_adjacent
# MAGIC FROM demand_history d JOIN products p USING (sku)
# MAGIC WHERE p.subcategory = 'Fasteners' AND d.location_id = 'L01' AND d.demand_date >= date_sub(current_date(), 14)
# MAGIC ORDER BY d.sku, d.demand_date;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.5 Inventory and purchase orders — a day-by-day replenishment simulation
# MAGIC Inventory is a **running balance** — today's stock depends on yesterday's — so this one step is a short Python simulation (plain pandas, seeded) rather than SQL. For every SKU × location it replays two years the way most planning teams run today:
# MAGIC
# MAGIC * each day, ship what's on hand (anything short is **backordered**);
# MAGIC * once a week, **review** the item and, if stock on hand + on order is below *trailing 28-day demand × (lead time + 7-day review + safety stock days)*, place a **PO** rounded up to the MOQ;
# MAGIC * POs arrive after the supplier's lead time, give or take a few days — about 12% arrive in **two partial shipments**, and **Keystone Polymers'** POs from the last 40 days are **2–3 weeks late** (planted).
# MAGIC
# MAGIC It writes `inventory_snapshots` and `purchase_orders`, fills `units_shipped`, `units_backordered` and `revenue` in `demand_history`, and adds the late POs and the stockouts they cause to `ground_truth`. Note that the *current* policy only looks **backwards** (trailing demand) — section 4 replaces it with the **forecast**.

# COMMAND ----------

# DBTITLE 1,0.5 Simulate inventory and purchase orders, then fill shipments and revenue
import datetime as dt, numpy as np, pandas as pd

def simulate_inventory(dh, prod, today, late_supplier="Keystone Polymers", late_window_days=40, seed=7):
    """Day-by-day (R, S) replenishment for every SKU x location: ship what's on hand, review weekly, order up to
    planner's trailing-28-day demand x (lead time + review + safety stock), rounded up to the MOQ.
    Returns (inventory_snapshots, purchase_orders, shipments)."""
    rng = np.random.default_rng(seed)
    prod = prod.set_index("sku")
    snaps, pos, ships = [], [], []
    for (sku, loc), g in dh.sort_values("demand_date").groupby(["sku", "location_id"], sort=True):
        p = prod.loc[sku]
        L, SS, MOQ = int(p.lead_time_days), int(p.safety_stock_days), int(p.min_order_qty)
        dates = pd.to_datetime(g.demand_date).dt.date.to_numpy()
        demand = g.units_ordered.to_numpy().astype(float)
        error_day = (g._planted_anomaly == "data_entry_error").to_numpy()
        T = len(dates)
        review_dow = int(rng.integers(0, 5))
        dhat0 = demand[:28].mean()
        on_hand = round(dhat0 * (L + SS + 3.5))
        arrivals = {}            # day index -> list of (po index, qty)
        open_po = []             # indices into pos
        for t in range(T):
            for (k, q) in arrivals.pop(t, []):
                on_hand += q
                pos[k]["qty_received"] += q
                pos[k]["last_receipt"] = dates[t]
            d_real = demand[t] / 10.0 if error_day[t] else demand[t]   # an extra zero on the order isn't real demand
            shipped = min(d_real, on_hand)
            back = 0 if error_day[t] else demand[t] - shipped
            on_hand -= shipped
            ships.append((dates[t], sku, loc, int(round(shipped)), int(round(back))))
            dhat = max(demand[max(0, t - 28):t].mean() if t >= 7 else dhat0, 0.1)
            open_po = [k for k in open_po if pos[k]["qty_received"] < pos[k]["qty_ordered"]]
            in_transit = sum(pos[k]["qty_ordered"] - pos[k]["qty_received"] for k in open_po)
            if t % 7 == review_dow:
                S = dhat * (L + 7 + SS)
                if on_hand + in_transit < S:
                    q = int(np.ceil((S - on_hand - in_transit) / MOQ) * MOQ)
                    jitter = int(rng.choice([-1, 0, 0, 0, 1, 1, 2, 3]))
                    late = p.supplier == late_supplier and (today - dates[t]).days <= late_window_days
                    delay = jitter + (int(rng.integers(12, 21)) if late else 0)
                    k = len(pos)
                    pos.append(dict(sku=sku, location_id=loc, order_date=dates[t], expected_delivery=dates[t] + dt.timedelta(days=L),
                                    qty_ordered=q, qty_received=0, last_receipt=None, unit_cost=float(p.unit_cost), supplier=p.supplier,
                                    days_late=delay, planted_delay=late))
                    arrive = t + L + delay
                    if rng.random() < 0.12:     # partial shipment: 70% now, the rest 10-20 days later
                        first = int(round(q * 0.7))
                        arrivals.setdefault(arrive, []).append((k, first))
                        arrivals.setdefault(arrive + int(rng.integers(10, 21)), []).append((k, q - first))
                    else:
                        arrivals.setdefault(arrive, []).append((k, q))
                    open_po.append(k)
                    in_transit += q
            allocated = min(on_hand, round(dhat * (0.3 + 0.7 * rng.random())))
            available = on_hand - allocated
            snaps.append((dates[t], sku, loc, int(round(on_hand)), int(round(in_transit)), int(allocated), int(round(available)),
                          int(round(dhat * (L + SS))), round(available / dhat, 1)))
    inv = pd.DataFrame(snaps, columns=["snapshot_date", "sku", "location_id", "on_hand_qty", "in_transit_qty", "allocated_qty",
                                       "available_qty", "reorder_point", "days_of_supply"])
    po = pd.DataFrame(pos).sort_values(["order_date", "sku", "location_id"]).reset_index(drop=True)
    po.insert(0, "po_id", [f"PO-{i + 100001}" for i in range(len(po))])
    po["actual_delivery"] = np.where(po.qty_received >= po.qty_ordered, po.last_receipt, None)
    po["po_status"] = np.where(po.qty_received >= po.qty_ordered, "Received", np.where(po.qty_received > 0, "Partial", "Open"))
    po = po[["po_id", "sku", "location_id", "order_date", "expected_delivery", "actual_delivery", "qty_ordered", "qty_received",
             "unit_cost", "supplier", "po_status", "planted_delay"]]
    shp = pd.DataFrame(ships, columns=["demand_date", "sku", "location_id", "units_shipped", "units_backordered"])
    return inv, po, shp

assert "_planted_anomaly" in spark.table("demand_history").columns, "Re-run step 0.4 first — step 0.5 finalizes demand_history and can only run once after it."
dh = spark.sql("SELECT demand_date, sku, location_id, units_ordered, _planted_anomaly FROM demand_history").toPandas()
prod = spark.table("products").toPandas()
today = spark.sql("SELECT current_date()").first()[0]
inv, po, shp = simulate_inventory(dh, prod, today)

def save(pdf, name, date_cols=()):
    df = spark.createDataFrame(pdf.assign(**{c: pd.to_datetime(pdf[c]) for c in date_cols}))
    df = df.selectExpr(*[f"CAST(`{c}` AS DATE) AS `{c}`" if c in date_cols else f"`{c}`" for c in pdf.columns])
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq(name))
save(inv, "inventory_snapshots", ["snapshot_date"])
save(po.drop(columns="planted_delay"), "purchase_orders", ["order_date", "expected_delivery", "actual_delivery"])
spark.createDataFrame(shp.assign(demand_date=pd.to_datetime(shp.demand_date))).selectExpr(
    "CAST(demand_date AS DATE) AS demand_date", "sku", "location_id", "units_shipped", "units_backordered").createOrReplaceTempView("simulated_shipments")
spark.createDataFrame(po[po.planted_delay][["po_id"]], "po_id string").createOrReplaceTempView("planted_late_pos")

# Shipments, backorders and revenue (net of promotion discounts) go back into demand_history; the working columns are dropped
spark.sql("""
CREATE OR REPLACE TABLE demand_history AS
SELECT d.demand_date, d.sku, d.location_id, d.units_ordered, s.units_shipped, s.units_backordered,
       round(s.units_shipped * d._net_price, 2) AS revenue,
       greatest(CASE WHEN d.units_ordered > 0 THEN 1 ELSE 0 END, CAST(round(d.units_ordered / (5 + pmod(xxhash64(d.sku), 40))) AS INT)) AS order_count,
       d.is_promotion, d.is_holiday_adjacent
FROM demand_history d JOIN simulated_shipments s USING (demand_date, sku, location_id)""")

# Answer key: the planted late POs, and the stockouts they caused
spark.sql("""
INSERT INTO ground_truth
SELECT concat('GT-', p.po_id), 'supplier_delay', p.sku, p.location_id, p.expected_delivery, p.po_id,
       concat(p.supplier, ' PO ', p.po_id, CASE WHEN p.po_status = 'Received' THEN ' arrived late' ELSE ' is overdue' END), CAST(p.qty_ordered AS DOUBLE)
FROM purchase_orders p JOIN planted_late_pos USING (po_id)
UNION ALL
SELECT concat('GT-SO-', d.sku, '-', d.location_id), 'stockout', d.sku, d.location_id, min(d.demand_date), NULL,
       concat('Stockout after late ', any_value(pr.supplier), ' deliveries: ', sum(d.units_backordered), ' units backordered'), CAST(sum(d.units_backordered) AS DOUBLE)
FROM demand_history d JOIN products pr USING (sku)
WHERE pr.supplier = 'Keystone Polymers' AND d.demand_date >= date_sub(current_date(), 40) AND d.units_backordered > 0
GROUP BY d.sku, d.location_id""")

display(spark.sql("""
SELECT p.supplier, count(DISTINCT i.sku, i.location_id) AS series, round(avg(i.days_of_supply), 1) AS avg_days_on_hand_today,
       sum(o.open_pos) AS open_pos, sum(o.overdue_pos) AS overdue_pos,
       round(100 * (1 - sum(d.bo) / sum(d.ord)), 1) AS fill_rate_last_90d_pct
FROM inventory_snapshots i JOIN products p USING (sku)
LEFT JOIN (SELECT sku, location_id, count(*) AS open_pos, count_if(expected_delivery < current_date()) AS overdue_pos
           FROM purchase_orders WHERE po_status IN ('Open', 'Partial') GROUP BY ALL) o USING (sku, location_id)
LEFT JOIN (SELECT sku, location_id, sum(units_backordered) AS bo, sum(units_ordered) AS ord
           FROM demand_history WHERE demand_date >= date_sub(current_date(), 90) GROUP BY ALL) d USING (sku, location_id)
WHERE i.snapshot_date = (SELECT max(snapshot_date) FROM inventory_snapshots)
GROUP BY p.supplier ORDER BY avg_days_on_hand_today"""))

# COMMAND ----------

# DBTITLE 1,0.6 Generate large customer orders with the buyer's note (for ai_classify in step 5.1)
# MAGIC %sql
# MAGIC -- 0.6 customer_orders: ~250 large customer orders from the last 60 days, each with the buyer's free-text note
# MAGIC CREATE OR REPLACE TABLE customer_orders AS
# MAGIC WITH cust AS (   -- who buys what: food, industrial and packaging customers (all fictitious)
# MAGIC   SELECT * FROM VALUES
# MAGIC     ('food',       array('Harbor Foods Distribution', 'Crescent Bakery Supply', 'Prairie Fresh Grocers', 'Summit Snacks Wholesale', 'Sunrise Food Service', 'Keystone Kitchens')),
# MAGIC     ('industrial', array('Brightline Builders', 'Northstar Fabrication', 'Granite Peak Contractors', 'Redwood Home Centers', 'Ironclad Machine Works',
# MAGIC                          'Lakeshore Hardware', 'Copperline Electric', 'Atlas Hydraulics', 'Pioneer Ag Equipment')),
# MAGIC     ('packaging',  array('Bluewater Packaging Co.', 'Metro Fulfillment Partners', 'Evergreen Pallet Exchange', 'Riverbend Distributors', 'Silverline Retail Group'))
# MAGIC   AS t(grp, names)
# MAGIC ), templates AS (   -- how buyers actually write: no label words. The last 2 notes of each type are deliberately ambiguous - they carry a cue from another type
# MAGIC   SELECT * FROM VALUES
# MAGIC     ('Regular Replenishment', array('Standard weekly restock against blanket PO {po}. Same quantities as usual, ship complete.',
# MAGIC                                     'Routine top-up of our {sub} bin stock - nothing unusual this cycle.',
# MAGIC                                     'Monthly replenishment for our {region} branches per the standing schedule.',
# MAGIC                                     'Reorder at our normal min/max levels; please ship on the regular Tuesday truck.',
# MAGIC                                     'Usual monthly order - a little heavier since things are picking up for the season.',
# MAGIC                                     'Restocking after a strong promo weekend at our stores; back to our normal quantities.')),
# MAGIC     ('Promotional Surge',     array('We are running your {disc}% off feature in our flyer - need extra {sub} to cover the lift.',
# MAGIC                                     'End-cap display going up in all {region} stores next week; please rush.',
# MAGIC                                     'Supporting the co-op ad for {sub}. Expecting a big bump while the price is down.',
# MAGIC                                     'Extra cases for the distributor rebate weekend event.',
# MAGIC                                     'Need more {sub} than usual for the next two weeks - our buyers are pushing it hard in the {region} stores.',
# MAGIC                                     'Stocking up ahead of the holiday sale event; volumes should drop back after.')),
# MAGIC     ('Seasonal Build',        array('Building inventory ahead of the {season} season - volumes will stay high for the next 6-8 weeks.',
# MAGIC                                     'Pre-season stock-up for our {region} customers, same as every year around this time.',
# MAGIC                                     'Getting ahead of the usual {season} rush before lead times stretch.',
# MAGIC                                     'Annual ramp for peak season; expect similar orders weekly until it tapers.',
# MAGIC                                     'Same time every year we ramp up - please send extra so we are not caught short.',
# MAGIC                                     'Big order to carry us through the busy months; the price looked good too.')),
# MAGIC     ('New Customer Onboarding', array('First order on our new account - please set us up on net-30 terms.',
# MAGIC                                     'Initial stocking order for our new {region} branch opening next month.',
# MAGIC                                     'Trial order for a new production line; more volume to follow once quality signs off.',
# MAGIC                                     'We just switched suppliers to Ironridge. Opening order to fill our shelves.',
# MAGIC                                     'Opening our new {region} branch - initial order plus a few weeks of buffer stock.',
# MAGIC                                     'First full truckload on our new account to take advantage of volume pricing.')),
# MAGIC     ('Safety Stock Build',    array('Raising our buffer stock after the shortages last month - want 3 extra weeks on hand.',
# MAGIC                                     'Port delays have us nervous; increasing our minimum levels on {sub}.',
# MAGIC                                     'Supplier allocation risk is high this quarter, so we are holding more {sub} in reserve.',
# MAGIC                                     'Protecting service levels: building a cushion in case lead times slip again.',
# MAGIC                                     'Ordering ahead because your lead times keep slipping; this should cover us through peak season.',
# MAGIC                                     'Larger than normal order to keep extra on the shelf - same items as our standing PO.')),
# MAGIC     ('Bulk / Forward Buy',    array('Buying ahead of the announced price increase on {sub} effective next quarter.',
# MAGIC                                     'Full truckload to qualify for the volume discount tier.',
# MAGIC                                     'Locking in current pricing for the next two quarters of usage.',
# MAGIC                                     'Consolidating six months of {sub} into one order to save on freight.',
# MAGIC                                     'Heard prices go up in January, and we want a cushion anyway - send the full lot.',
# MAGIC                                     'Taking a bigger position on {sub} while your promotion price lasts.'))
# MAGIC   AS t(order_type, tpl)
# MAGIC ), rate AS (
# MAGIC   SELECT sku, location_id, avg(units_ordered) AS avg_daily FROM demand_history
# MAGIC   WHERE demand_date >= date_sub(current_date(), 90) GROUP BY ALL
# MAGIC ), cand AS (
# MAGIC   SELECT d.demand_date AS order_date, d.sku, d.location_id, p.subcategory, p.unit_price, l.region, r.avg_daily, d.is_promotion,
# MAGIC          p.subcategory IN ('Steel Bar', 'Fasteners', 'Hydraulic Fittings', 'Power Tools', 'Sealants & Adhesives') AS construction,
# MAGIC          p.subcategory IN ('Flour', 'Cheese', 'Baking Mixes', 'Snack Bars') AS food,
# MAGIC          p.subcategory IN ('Cheese', 'Power Tools', 'Sealants & Adhesives', 'Baking Mixes', 'Snack Bars') AS promoted,
# MAGIC          CASE WHEN p.category = 'Packaging' THEN 'packaging' WHEN p.subcategory IN ('Flour', 'Cheese', 'Baking Mixes', 'Snack Bars') THEN 'food' ELSE 'industrial' END AS grp,
# MAGIC          pmod(xxhash64(d.sku, d.location_id, d.demand_date, 'type'), 100) AS k
# MAGIC   FROM demand_history d JOIN products p USING (sku) JOIN locations l USING (location_id) JOIN rate r USING (sku, location_id)
# MAGIC   WHERE d.demand_date >= date_sub(current_date(), 60) AND dayofweek(d.demand_date) BETWEEN 2 AND 6
# MAGIC     AND pmod(xxhash64(d.sku, d.location_id, d.demand_date, 'order'), 1000) < 28
# MAGIC ), typed AS (
# MAGIC   SELECT *,
# MAGIC          CASE WHEN is_promotion OR (k >= 88 AND promoted) THEN 'Promotional Surge'
# MAGIC               WHEN k < 35 THEN 'Regular Replenishment'
# MAGIC               WHEN k < 52 AND (construction OR food) THEN 'Seasonal Build'
# MAGIC               WHEN k < 52 THEN 'Regular Replenishment'
# MAGIC               WHEN k < 64 THEN 'New Customer Onboarding'
# MAGIC               WHEN k < 77 THEN 'Safety Stock Build'
# MAGIC               ELSE 'Bulk / Forward Buy' END AS order_type
# MAGIC   FROM cand
# MAGIC )
# MAGIC SELECT concat('SO-', lpad(CAST(row_number() OVER (ORDER BY t.order_date, t.sku, t.location_id) AS STRING), 5, '0')) AS order_id,
# MAGIC        t.order_date, element_at(c.names, 1 + CAST(pmod(xxhash64(t.sku, t.location_id, t.order_date, 'cust'), size(c.names)) AS INT)) AS customer_name,
# MAGIC        t.sku, t.location_id,
# MAGIC        CAST(round(t.avg_daily * CASE t.order_type WHEN 'Regular Replenishment' THEN 1.5 WHEN 'Promotional Surge' THEN 4 WHEN 'Seasonal Build' THEN 5
# MAGIC                                                   WHEN 'New Customer Onboarding' THEN 3 WHEN 'Safety Stock Build' THEN 5.5 ELSE 8 END
# MAGIC                   * (0.8 + 0.4 * pmod(xxhash64(t.sku, t.order_date, 'qty'), 1000) / 1000.0)) AS INT) AS quantity,
# MAGIC        round(t.unit_price * t.avg_daily * CASE t.order_type WHEN 'Regular Replenishment' THEN 1.5 WHEN 'Promotional Surge' THEN 4 WHEN 'Seasonal Build' THEN 5
# MAGIC                                                   WHEN 'New Customer Onboarding' THEN 3 WHEN 'Safety Stock Build' THEN 5.5 ELSE 8 END
# MAGIC                   * (0.8 + 0.4 * pmod(xxhash64(t.sku, t.order_date, 'qty'), 1000) / 1000.0), 2) AS order_value,
# MAGIC        replace(replace(replace(replace(replace(
# MAGIC          element_at(tp.tpl, 1 + CAST(pmod(xxhash64(t.sku, t.location_id, t.order_date, 'tpl'), size(tp.tpl)) AS INT)),
# MAGIC          '{po}', concat('BPO-', CAST(1000 + pmod(xxhash64(t.sku, t.location_id), 9000) AS STRING))),
# MAGIC          '{sub}', lower(t.subcategory)), '{region}', t.region),
# MAGIC          '{season}', CASE WHEN t.food THEN 'holiday baking' ELSE 'spring construction' END),
# MAGIC          '{disc}', CAST(10 + 5 * pmod(xxhash64(t.subcategory), 3) AS STRING)) AS order_note,
# MAGIC        t.order_type AS _true_order_type
# MAGIC FROM typed t
# MAGIC JOIN templates tp USING (order_type)
# MAGIC JOIN cust c USING (grp);
# MAGIC
# MAGIC -- The true order type goes into the answer key (and out of customer_orders); safe to re-run
# MAGIC DELETE FROM ground_truth WHERE event_type = 'order_type';
# MAGIC INSERT INTO ground_truth
# MAGIC SELECT concat('GT-', order_id), 'order_type', sku, location_id, order_date, order_id, _true_order_type, quantity FROM customer_orders;
# MAGIC
# MAGIC CREATE OR REPLACE TABLE customer_orders AS SELECT * EXCEPT (_true_order_type) FROM customer_orders;
# MAGIC
# MAGIC SELECT order_id, order_date, customer_name, sku, quantity, order_note FROM customer_orders ORDER BY order_value DESC LIMIT 10;

# COMMAND ----------

# DBTITLE 1,0.7 Check row counts
# MAGIC %sql
# MAGIC SELECT 'products' AS table_name, count(*) AS row_count FROM products UNION ALL
# MAGIC SELECT 'locations', count(*) FROM locations UNION ALL
# MAGIC SELECT 'demand_history', count(*) FROM demand_history UNION ALL
# MAGIC SELECT 'inventory_snapshots', count(*) FROM inventory_snapshots UNION ALL
# MAGIC SELECT 'purchase_orders', count(*) FROM purchase_orders UNION ALL
# MAGIC SELECT 'promotion_calendar', count(*) FROM promotion_calendar UNION ALL
# MAGIC SELECT 'external_factors', count(*) FROM external_factors UNION ALL
# MAGIC SELECT 'customer_orders', count(*) FROM customer_orders UNION ALL
# MAGIC SELECT 'ground_truth', count(*) FROM ground_truth;

# COMMAND ----------

# DBTITLE 1,0.8 The answer key — what the AI should find
# MAGIC %sql
# MAGIC -- ground_truth records every planted pattern. You'll see each one surface in sections 1-5, and MLflow scores against it.
# MAGIC SELECT event_type, count(DISTINCT event_id) AS planted_events, count(*) AS rows, min(event_date) AS first_date, max(event_date) AS last_date,
# MAGIC        any_value(description) AS example
# MAGIC FROM ground_truth
# MAGIC GROUP BY event_type
# MAGIC ORDER BY event_type;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.9 Comments for Genie, and your source data in Unity Catalog
# MAGIC Every table — and its key columns — gets a business description. Genie relies on these to pick the right table and column, and they show up next to the lineage graph in Unity Catalog. Then every source table is governed by **Unity Catalog**: permissions, lineage and audit come for free. Click a card to see the schema, sample data or lineage.

# COMMAND ----------

# DBTITLE 1,0.9 Add table and column comments, then show the source tables in Unity Catalog
COLUMN_COMMENTS = {
    ("products", "lead_time_days"): "Supplier lead time in days, from PO to receipt", ("products", "min_order_qty"): "Minimum order quantity (MOQ) per PO",
    ("products", "safety_stock_days"): "Days of forecast demand to hold as safety stock", ("products", "shelf_life_days"): "Shelf life in days for perishable food items; NULL if non-perishable",
    ("products", "unit_cost"): "Purchase cost per unit (USD)", ("products", "unit_price"): "List selling price per unit (USD)",
    ("locations", "location_name"): "Site name, e.g. 'Midwest DC' (DC = distribution center)",
    ("demand_history", "units_ordered"): "Units customers ordered that day (the demand signal)", ("demand_history", "units_shipped"): "Units shipped from stock that day",
    ("demand_history", "units_backordered"): "Units ordered but not shipped because stock ran out", ("demand_history", "revenue"): "Shipped units x price after promotion discount (USD)",
    ("demand_history", "is_promotion"): "TRUE when the item's subcategory was on promotion that day (see promotion_calendar)",
    ("inventory_snapshots", "available_qty"): "on_hand_qty - allocated_qty", ("inventory_snapshots", "in_transit_qty"): "Units on open purchase orders not yet received",
    ("inventory_snapshots", "days_of_supply"): "available_qty / trailing 28-day average daily demand",
    ("inventory_snapshots", "reorder_point"): "Current policy: trailing 28-day average daily demand x (lead time + safety stock days)",
    ("purchase_orders", "po_status"): "Received, Open (nothing received yet) or Partial (some received, rest outstanding)",
    ("purchase_orders", "actual_delivery"): "Date the PO was fully received; NULL while open or partial",
    ("promotion_calendar", "planned_lift"): "Planned demand multiplier during the promotion",
    ("demand_forecast", "units_ordered_forecast"): "Forecasted daily demand (DOUBLE); use units_ordered_upper/lower for the 90% prediction interval",
    ("demand_anomalies", "anomaly_score"): "0-1; higher = more unusual versus expected demand",
    ("demand_anomalies", "is_anomaly"): "TRUE when the day's demand is outside the expected range at the anomaly_threshold setting",
    ("demand_drivers", "contributor"): "ARRAY<STRING> of dimension=value pairs describing the segment, e.g. [\"category=Packaging\"]; [\"all\"] is the total",
    ("demand_drivers", "change"): "Change in total units ordered, last full quarter minus the quarter before",
    ("revenue_drivers", "change"): "Change in revenue (USD), last full quarter minus the quarter before",
    ("reorder_signals", "urgency"): "CRITICAL = available stock runs out before the next on-time PO can arrive (days_of_supply < days_to_next_receipt, which is the lead time if nothing is on order); HIGH = available + on-time open POs (overdue excluded) below reorder_point; MEDIUM = will cross the reorder point before next week's review; OK = adequate",
    ("reorder_signals", "reorder_point"): "Forecast daily demand x (lead time + safety stock days)",
    ("reorder_signals", "suggested_order_qty"): "Covers forecast demand over lead time + safety stock + a 7-day review period, minus available and on-order stock, rounded up to min_order_qty",
    ("reorder_signals", "estimated_order_cost"): "suggested_order_qty x unit_cost in USD",
    ("reorder_signals", "days_of_supply"): "available_qty / forecast daily demand",
    ("order_classifications", "order_type"): "ai_classify label read from the buyer's order note",
    ("ground_truth", "event_type"): "demand_anomaly (step 2.3), promotion (2.3), supplier_delay / stockout (4.3), order_type (5.3). Demo: planted events; your data: outcomes your team confirmed (step 0.12)",
    ("ground_truth", "entity_id"): "po_id for supplier_delay, order_id for order_type; otherwise NULL",
    ("ground_truth", "description"): "What happened; for order_type rows, the true order type",
    ("demand_commentary", "commentary"): "3-sentence weekly demand summary written by ai_query",
}
describe_tables()
show_uc_cards(roles={"Source", "Answer key"})

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.10 Meet your Genie agent
# MAGIC Sections 1–5 each end with **💬 Ask Genie**: the same insight, asked in plain English instead of SQL. That's how planners, buyers and demand managers will use these results — no SQL, no waiting on the data team, and every answer respects **Unity Catalog** permissions.
# MAGIC
# MAGIC Step 0.10 creates (or reuses) the **Demand Planning Genie** agent over this schema. **Why are the AI results written to tables?** The AI Functions run **once**, in the notebook; Genie then reads those tables and never re-runs a forecast or an LLM call per question — answers are fast, cheap and consistent. As later steps build tables, the agent picks them up automatically before each question.

# COMMAND ----------

# DBTITLE 1,0.10 Create (or reuse) the Genie agent
GENIE_TITLE = f"Demand Planning Genie ({SCHEMA})"
GENIE_INSTRUCTIONS = f"""This agent answers demand forecasting, anomaly, driver and replenishment questions for Ironridge Supply Co., a MFG/distribution company.
- Forecasts: use {fq('demand_forecast')}; units_ordered_forecast is the point forecast, units_ordered_upper/lower is the 90% interval. "Next month" = the next 30 days from today.
- Anomalies: use {fq('demand_anomalies')} WHERE is_anomaly (last 90 days). anomaly_score 0-1 (higher = more unusual).
- Drivers: use {fq('demand_drivers')} (units) or {fq('revenue_drivers')} (USD). contributor is an ARRAY<STRING> describing the segment; ["all"] is the total. They compare the last full quarter with the quarter before it. Ignore segments with support >= 0.9 (e.g. is_promotion=false) - they cover almost all rows and just restate the total; lead with the biggest remaining change.
- Reorders: use {fq('reorder_signals')} (one row per SKU x location - count rows, not distinct SKUs, for "how many SKUs"). needs_reorder = TRUE means action is needed; urgency = 'CRITICAL' means stock runs out before the next on-time PO can arrive. The cost of pending reorders = sum(estimated_order_cost) WHERE needs_reorder. Explanations per SKU are in {fq('reorder_narratives')}.
- History: use {fq('demand_history')} (units_ordered per sku, location_id and demand_date). Promotion-driven demand = units_ordered WHERE is_promotion. "Last month" = the previous calendar month.
- Products: use {fq('products')} for category, subcategory, supplier, lead_time_days. Locations: use {fq('locations')} for region, location_name (e.g. 'Midwest DC').
- Orders: {fq('order_classifications')} has the order_type of recent large orders. Weekly commentary: {fq('demand_commentary')}.
- Start with the answer (no restating the question). Always state the date range and filters used, and round to 1 decimal place."""
GENIE_EXAMPLES = [
    ("Which SKUs need to be reordered right now?",
     f"SELECT sku, location_id, urgency, suggested_order_qty, estimated_order_cost, days_of_supply\n"
     f"FROM {fq('reorder_signals')}\nWHERE needs_reorder = TRUE\n"
     f"ORDER BY CASE urgency WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 ELSE 4 END, estimated_order_cost DESC"),
    ("What's the forecasted demand for Fasteners next month?",
     f"SELECT f.demand_date, p.subcategory, f.sku, f.location_id,\n"
     f"  round(f.units_ordered_forecast) AS forecast_units\n"
     f"FROM {fq('demand_forecast')} f JOIN {fq('products')} p ON f.sku = p.sku\n"
     f"WHERE p.subcategory = 'Fasteners' AND f.demand_date BETWEEN current_date() AND date_add(current_date(), 30)\n"
     f"ORDER BY f.demand_date"),
]
create_or_sync_genie()
displayHTML(button("Open the Genie agent", GENIE_URL) + button(f"Open {CATALOG}.{SCHEMA} in Unity Catalog", uc_url(CATALOG, SCHEMA), "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0.11 💬 Ask Genie — explore the source data
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,0.11 💬 Ask Genie
ask("Which 5 SKUs had the highest units ordered over the last 90 days, and at which locations?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0.11b 🛠 Try it yourself
# MAGIC Open **`purchase_orders`** from the cards in **step 0.9** → *Sample data*, and sort by `expected_delivery`. Can you spot the supplier whose recent POs are still open past their expected date? You'll see the AI-driven reorder logic catch it in section 4.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0.12 Bring your own data — from any catalog and schema
# MAGIC Your data doesn't move. Everything after step 0.8 starts from the tables below, read **by name** from the notebook's working schema — so you create a **view** with each name that reads from wherever your data lives (`<your_catalog>.<your_schema>.<your_table>`), with the same column names. Every downstream cell keeps working, and Unity Catalog lineage runs from your source tables through the views to every forecast and reorder. The only exceptions are the MLflow accuracy checks in steps 2.3, 4.3 (late-supplier check) and 5.3, which score against a `ground_truth` answer key — they **skip themselves** if you don't have one, or score against **your own known outcomes** (see *Your own answer key* below).
# MAGIC
# MAGIC > **Where do the views go?** Create them in the schema set by the **`catalog` / `schema`** widgets (step S.2): every cell reads and writes there by table name. Then run the notebook **one section at a time from step 0.9**. **Run all** would re-run the generator steps 0.1–0.8 and replace your views with synthetic tables.
# MAGIC
# MAGIC 1. Set the **`catalog` / `schema`** widgets to a **new, empty working schema** for this notebook's views and outputs (e.g. `supply_chain` / `demand_planning`) — **not** the schema that holds your source tables. Run **S.0–S.3**.
# MAGIC 2. **Skip steps 0.1–0.8** (they generate demo data and replace tables in the working schema).
# MAGIC 3. Create one view per table below in the working schema — edit the template underneath (rename columns, aggregate order lines to one row per day × SKU × location). `promotion_calendar` and `external_factors` need **future rows** (your promotion plan, commodity / freight outlooks) for the forecast to use them; if you have none, return an empty set with the right columns.
# MAGIC 4. Run **step 0.12b** — it checks every view has the columns the notebook needs and tells you what's missing.
# MAGIC 5. Run **step 0.9 onwards, one section at a time** (not *Run all* — it would re-run steps 0.1–0.8 over your views). The **forecast backtest (step 1.4)** always runs on your own history.
# MAGIC
# MAGIC Minimum columns:
# MAGIC
# MAGIC | Table | Required columns | Typical source |
# MAGIC |---|---|---|
# MAGIC | `products` | `sku, product_name, category, subcategory, supplier, unit_cost, unit_price, lead_time_days, min_order_qty, safety_stock_days, shelf_life_days` | ERP item master (SAP MM, Oracle, NetSuite, Infor) |
# MAGIC | `locations` | `location_id, location_name, location_type, region, state` | ERP plants / warehouses |
# MAGIC | `demand_history` | `demand_date, sku, location_id, units_ordered, units_shipped, units_backordered, revenue, order_count, is_promotion, is_holiday_adjacent` (one row per day × SKU × location) | ERP sales orders + deliveries |
# MAGIC | `inventory_snapshots` | `snapshot_date, sku, location_id, on_hand_qty, in_transit_qty, allocated_qty, available_qty, reorder_point, days_of_supply` | WMS / ERP stock snapshots |
# MAGIC | `purchase_orders` | `po_id, sku, location_id, order_date, expected_delivery, actual_delivery, qty_ordered, qty_received, unit_cost, supplier, po_status` (`Open` / `Partial` / `Received`) | ERP purchasing |
# MAGIC | `promotion_calendar` | `promo_id, subcategory, start_date, end_date, discount_pct, planned_lift, description` (**include future promotions**) | Trade-promotion system |
# MAGIC | `external_factors` | `factor_date, commodity_price_index, freight_cost_index, weather_severity` (**include future rows**) | Commodity futures, freight-rate and weather feeds |
# MAGIC | `customer_orders` | `order_id, order_date, customer_name, sku, location_id, quantity, order_value, order_note` | ERP sales orders (header text / buyer notes) |
# MAGIC | `ground_truth` *(optional, only for the MLflow checks in steps 2.3, 4.3 and 5.3)* | `event_id, event_type, sku, location_id, event_date, entity_id, description, actual_value`. Rows the checks read, by `event_type`: `demand_anomaly`, `promotion`, `supplier_delay` / `stockout` and `order_type` — see *Your own answer key* below | Planner-confirmed anomaly investigations, PO receipt history (late POs), sales-ops order tags |
# MAGIC
# MAGIC ```sql
# MAGIC -- Template: run in the working schema (after S.2). Replace my_catalog.erp.* with your tables; keep the output column names.
# MAGIC CREATE OR REPLACE VIEW demand_history AS
# MAGIC SELECT CAST(order_date AS DATE) AS demand_date, material AS sku, plant AS location_id,
# MAGIC        sum(order_qty) AS units_ordered, sum(delivered_qty) AS units_shipped, sum(order_qty - delivered_qty) AS units_backordered,
# MAGIC        sum(net_value_usd) AS revenue, count(DISTINCT sales_doc) AS order_count,
# MAGIC        max(promo_flag) AS is_promotion, max(holiday_flag) AS is_holiday_adjacent
# MAGIC FROM my_catalog.erp.sales_order_lines
# MAGIC GROUP BY ALL;
# MAGIC
# MAGIC CREATE OR REPLACE VIEW products AS
# MAGIC SELECT material AS sku, description AS product_name, product_family AS category, product_group AS subcategory, vendor_name AS supplier,
# MAGIC        std_cost AS unit_cost, list_price AS unit_price, planned_delivery_days AS lead_time_days, min_lot_size AS min_order_qty,
# MAGIC        safety_days AS safety_stock_days, shelf_life_days
# MAGIC FROM my_catalog.erp.material_master;
# MAGIC
# MAGIC -- ...the same pattern for locations, inventory_snapshots, purchase_orders, promotion_calendar, external_factors and customer_orders.
# MAGIC
# MAGIC -- No future promotions or external factors? An empty view with the right columns works, e.g.:
# MAGIC -- CREATE OR REPLACE VIEW external_factors AS
# MAGIC -- SELECT CAST(NULL AS DATE) AS factor_date, CAST(NULL AS DOUBLE) AS commodity_price_index, CAST(NULL AS DOUBLE) AS freight_cost_index, CAST(NULL AS DOUBLE) AS weather_severity WHERE false;
# MAGIC ```
# MAGIC
# MAGIC **Your own answer key (optional).** The MLflow accuracy checks in **steps 2.3, 4.3 and 5.3** read a table named `ground_truth`. In the demo it holds the planted events; with your data, create it as a view over **outcomes your team has already confirmed** — anomalies a planner investigated, POs you know arrived late, a sample of orders whose type sales has tagged — with the columns in the last row above and these codes. Use the same SKU, location, PO and order IDs as your other views. Each check runs when its `event_type` rows exist and skips itself when they don't, so you can start with just one; step 0.12b lists what it found.
# MAGIC
# MAGIC | `event_type` | Used by | One row per… | Notes |
# MAGIC |---|---|---|---|
# MAGIC | `demand_anomaly` | step 2.3 | SKU × location × day a confirmed anomaly happened (the last 90 days — the window `ai_detect_anomalies` scores) | Rows of one multi-day event share an `event_id`; `description` = what it was, starting with its type, e.g. *"Data entry error: …"* (the text before `:` groups the detection rates) |
# MAGIC | `supplier_delay`, `stockout` | step 4.3 | late PO / stockout episode | `sku`, `location_id`, `event_date` in the last 40 days; `entity_id` = `po_id` for delays |
# MAGIC | `order_type` | step 5.3 | labeled order | `entity_id` = `order_id` in `customer_orders`; `description` = the true type, one of the six `ai_classify` labels in step 5.1 |
# MAGIC | `promotion` | step 2.3 | promotion | `event_id` = `promo_id` in `promotion_calendar` — lets step 2.3 check that promotions are *not* flagged |
# MAGIC
# MAGIC ```sql
# MAGIC -- Example: order types tagged by sales ops as the true type of each order (step 5.3)
# MAGIC CREATE OR REPLACE VIEW ground_truth AS
# MAGIC SELECT concat('GT-', order_id) AS event_id, 'order_type' AS event_type, sku, location_id, order_date AS event_date,
# MAGIC        order_id AS entity_id, confirmed_order_type AS description, CAST(quantity AS DOUBLE) AS actual_value
# MAGIC FROM my_catalog.sales_ops.order_type_labels;
# MAGIC ```

# COMMAND ----------

# DBTITLE 1,0.12b Check the tables (or your views) have the columns the notebook needs
REQUIRED = {
    "products": "sku, product_name, category, subcategory, supplier, unit_cost, unit_price, lead_time_days, min_order_qty, safety_stock_days, shelf_life_days",
    "locations": "location_id, location_name, location_type, region, state",
    "demand_history": "demand_date, sku, location_id, units_ordered, units_shipped, units_backordered, revenue, order_count, is_promotion, is_holiday_adjacent",
    "inventory_snapshots": "snapshot_date, sku, location_id, on_hand_qty, in_transit_qty, allocated_qty, available_qty, reorder_point, days_of_supply",
    "purchase_orders": "po_id, sku, location_id, order_date, expected_delivery, actual_delivery, qty_ordered, qty_received, unit_cost, supplier, po_status",
    "promotion_calendar": "promo_id, subcategory, start_date, end_date, discount_pct, planned_lift, description",
    "external_factors": "factor_date, commodity_price_index, freight_cost_index, weather_severity",
    "customer_orders": "order_id, order_date, customer_name, sku, location_id, quantity, order_value, order_note",
}
have, rows = existing_tables(), []
for t, cols in REQUIRED.items():
    if t not in have:
        rows.append((t, "MISSING", "create a table or view with this name in " + f"{CATALOG}.{SCHEMA}"))
        continue
    found = {r.col_name for r in spark.sql(f"SHOW COLUMNS IN {fq(t)}").collect()}
    missing = [c.strip() for c in cols.split(",") if c.strip() not in found]
    kind = spark.sql(f"DESCRIBE TABLE EXTENDED {fq(t)}").where("col_name = 'Type'").first()
    rows.append((t, "OK" if not missing else "MISSING COLUMNS", ", ".join(missing) or f"{(kind.data_type if kind else 'table').lower()} · {spark.table(fq(t)).count():,} rows"))
display(spark.createDataFrame(rows, "table string, status string, detail string"))
print("✓ Ready — continue with step 0.9." if all(r[1] == "OK" for r in rows) else "Fix the rows above (see step 0.12), then re-run this step.")
# Optional: ground_truth — the demo answer key, or your own labeled outcomes (step 0.12, *Your own answer key*)
GT_COLS = "event_id, event_type, sku, location_id, event_date, entity_id, description, actual_value"
if "ground_truth" in have:
    found = {r.col_name for r in spark.sql(f"SHOW COLUMNS IN {fq('ground_truth')}").collect()}
    missing = [c.strip() for c in GT_COLS.split(",") if c.strip() not in found]
    if missing:
        print(f"⚠️ ground_truth is missing columns: {', '.join(missing)} — see step 0.12.")
    else:
        print("ground_truth found — the MLflow checks below will score against it:")
        display(spark.sql("""SELECT k.event_type, k.used_by, coalesce(g.n, 0) AS rows, CASE WHEN coalesce(g.n, 0) > 0 THEN 'runs' ELSE 'skipped (no rows)' END AS check_status
                             FROM VALUES ('demand_anomaly', 'step 2.3'), ('promotion', 'step 2.3'), ('supplier_delay', 'step 4.3'), ('stockout', 'step 4.3'), ('order_type', 'step 5.3') AS k(event_type, used_by)
                             LEFT JOIN (SELECT event_type, count(*) AS n FROM ground_truth GROUP BY ALL) g USING (event_type)"""))
else:
    print("No ground_truth table — the MLflow accuracy checks in steps 2.3, 4.3 and 5.3 will skip themselves. "
          "To score the AI against outcomes you already know, create one (step 0.12, *Your own answer key*).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Demand forecasting — what will we need over the next 90 days?
# MAGIC **Business question:** *What will demand be for each SKU at each location over the next `forecast_days` days?*
# MAGIC
# MAGIC | Step | Question | Capability |
# MAGIC |---|---|---|
# MAGIC | 1.1–1.2 | Forecast **every SKU × location** series, conditioned on the promotion calendar and commodity / freight outlook | `ai_forecast` v2 with future covariates → `demand_forecast` |
# MAGIC | 1.3–1.4 | **Can we trust it?** Backtest it and log MAPE, RMSE, bias and interval coverage by category and location | `ai_forecast` + **MLflow** |
# MAGIC
# MAGIC > ⚠️ `ai_forecast` v2 is generally available (GA). **If an AI Function cell fails** (e.g. *function not found* / *not enabled*), a **workspace admin** may still need to turn on **AI Forecast V2** on the **Previews** page (some workspaces, such as those with the compliance security profile, still need it). Then re-run the failed cell.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 Forecast demand — `ai_forecast` v2 with future covariates
# MAGIC One SQL call forecasts **all ~210 SKU × location series** (`group_col => array('sku', 'location_id')`) at daily grain (`frequency => 'D'`), with a 90% `prediction_interval_width`, `positive_only => true` and `holiday_region => 'US'`. No model training, no serving endpoint — `ai_forecast` v2 uses a research-optimized time-series foundation model.
# MAGIC
# MAGIC **Key design decisions:**
# MAGIC * **Future covariates:** the input extends the date spine `forecast_days` into the future. `is_promotion` (from the **promotion calendar**), `commodity_price_index` and `freight_cost_index` (from the **projections** in `external_factors`) are populated on **both** history and future rows, so the forecast is conditioned on next month's planned promotions. *Your teams would populate these from their promotion calendar and commodity futures.*
# MAGIC * **NULL value column on future rows:** `ai_forecast` forecasts the rows where `units_ordered` is NULL.
# MAGIC * **Missing history days → 0:** `ai_forecast` v2 doesn't materialize zeros for days with no orders, so the grid fills them (sparse-data best practice).
# MAGIC * **Pre-aggregation with `GROUP BY`:** guarantees one row per (`demand_date`, `sku`, `location_id`) even if a source has several orders a day.
# MAGIC
# MAGIC *`ai_forecast` v2 is generally available (GA). If your workspace can't run it yet (some workspaces, such as those with the compliance security profile, need a workspace admin to turn on **AI Forecast V2** on the **Previews** page), the cell falls back to version 1 (no covariates) so the rest of the notebook still runs — check the `model_version` column.*

# COMMAND ----------

# DBTITLE 1,1.1 Run ai_forecast on the SQL warehouse
# ai_forecast runs on Databricks SQL — this cell sends the SQL below, exactly as written, to your SQL warehouse.
FORECAST_SQL = r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: ai_forecast version 1 (Public Preview) — same series, no covariates
    CREATE OR REPLACE TABLE {target} AS
    SELECT f.demand_date, f.sku, f.location_id, f.units_ordered_forecast, f.units_ordered_upper, f.units_ordered_lower,
           'ai_forecast v1 (fallback, no covariates)' AS model_version
    FROM ai_forecast(
      TABLE(SELECT demand_date, sku, location_id, CAST(sum(units_ordered) AS DOUBLE) AS units_ordered
            FROM demand_history WHERE demand_date <= cutoff GROUP BY ALL),
      horizon                   => date_add(horizon_end, 1),
      time_col                  => 'demand_date',
      value_col                 => 'units_ordered',
      group_col                 => array('sku', 'location_id'),
      prediction_interval_width => 0.9
    ) f
    WHERE f.demand_date > cutoff AND f.demand_date <= horizon_end;
  END;

  CREATE OR REPLACE TABLE {target} AS
  WITH date_spine AS (
    SELECT explode(sequence((SELECT min(demand_date) FROM demand_history), horizon_end, INTERVAL 1 DAY)) AS demand_date
  ),
  sku_locs AS (
    SELECT DISTINCT d.sku, d.location_id, p.subcategory FROM demand_history d JOIN products p USING (sku)
  ),
  full_grid AS (
    SELECT d.demand_date, sl.sku, sl.location_id, sl.subcategory FROM date_spine d CROSS JOIN sku_locs sl
  ),
  actuals AS (   -- pre-aggregate: exactly one row per (demand_date, sku, location_id) even if the source has several orders a day
    SELECT demand_date, sku, location_id, sum(units_ordered) AS units_ordered
    FROM demand_history GROUP BY demand_date, sku, location_id
  ),
  promo_days AS (   -- the promotion calendar covers the forecast window too, so it works as a FUTURE covariate
    SELECT DISTINCT subcategory, explode(sequence(start_date, end_date)) AS demand_date FROM promotion_calendar
  ),
  forecast_input AS (
    SELECT fg.demand_date, fg.sku, fg.location_id,
           -- value column: NULL on future rows, so ai_forecast predicts them; missing history days count as 0
           CASE WHEN fg.demand_date <= cutoff THEN CAST(coalesce(a.units_ordered, 0) AS DOUBLE) END AS units_ordered,
           -- covariates: populated on BOTH history and future rows
           CAST(pd.subcategory IS NOT NULL AS INT) AS is_promotion,
           ef.commodity_price_index,
           ef.freight_cost_index
    FROM full_grid fg
    LEFT JOIN actuals a USING (demand_date, sku, location_id)
    LEFT JOIN promo_days pd ON pd.subcategory = fg.subcategory AND pd.demand_date = fg.demand_date
    LEFT JOIN external_factors ef ON ef.factor_date = fg.demand_date
  )
  SELECT f.demand_date, f.sku, f.location_id, f.units_ordered_forecast, f.units_ordered_upper, f.units_ordered_lower,
         'ai_forecast v2 (promotions + commodity & freight indices as future covariates)' AS model_version
  FROM ai_forecast(
    TABLE(forecast_input),
    horizon                   => date_add(horizon_end, 1),
    time_col                  => 'demand_date',
    value_col                 => 'units_ordered',
    group_col                 => array('sku', 'location_id'),
    covariate_col             => array('is_promotion', 'commodity_price_index', 'freight_cost_index'),
    positive_only             => true,
    holiday_region            => 'US',
    frequency                 => 'D',
    prediction_interval_width => 0.9,
    version                   => '2'
  ) f
  WHERE f.demand_date > cutoff AND f.demand_date <= horizon_end;
END;
"""
LAST_DAY = spark.sql("SELECT max(demand_date) FROM demand_history").first()[0]      # last day of history
run_on_sql_warehouse(FORECAST_SQL.replace("{target}", "demand_forecast"),
                     cutoff=("DATE", f"DATE'{LAST_DAY}'"), horizon_end=("DATE", f"date_add(DATE'{LAST_DAY}', {FORECAST_DAYS})"))
display(spark.sql("""SELECT model_version, count(DISTINCT sku, location_id) AS series, min(demand_date) AS first_day, max(demand_date) AS last_day,
                            round(sum(units_ordered_forecast)) AS total_forecast_units FROM demand_forecast GROUP BY model_version"""))

# COMMAND ----------

# DBTITLE 1,1.2 Weekly demand by category — actual vs forecast
# MAGIC %sql
# MAGIC -- Weekly demand by category: the last 6 months of actuals, then the forecast (chart this as a line: x = week, y = units, color = series)
# MAGIC SELECT CAST(date_trunc('WEEK', d.demand_date) AS DATE) AS week, concat(p.category, ' · actual') AS series, sum(d.units_ordered) AS units
# MAGIC FROM demand_history d JOIN products p USING (sku)
# MAGIC WHERE d.demand_date >= date_sub(current_date(), 182) AND d.demand_date < CAST(date_trunc('WEEK', current_date()) AS DATE)
# MAGIC GROUP BY ALL
# MAGIC UNION ALL
# MAGIC SELECT CAST(date_trunc('WEEK', f.demand_date) AS DATE), concat(p.category, ' · forecast'), round(sum(f.units_ordered_forecast))
# MAGIC FROM demand_forecast f JOIN products p USING (sku)
# MAGIC WHERE f.demand_date >= CAST(date_trunc('WEEK', current_date()) AS DATE) + INTERVAL 7 DAYS
# MAGIC   AND f.demand_date < CAST(date_trunc('WEEK', (SELECT max(demand_date) FROM demand_forecast)) AS DATE)
# MAGIC GROUP BY ALL
# MAGIC ORDER BY week, series;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Weekly demand by category: the last 6 months of actuals, then the forecast (chart this as a line: x = week, y = units, color = series)
# MAGIC SELECT CAST(date_trunc('WEEK', d.demand_date) AS DATE) AS week, concat(p.category, ' · actual') AS series, sum(d.units_ordered) AS units
# MAGIC FROM demand_history d JOIN products p USING (sku)
# MAGIC WHERE d.demand_date >= date_sub(current_date(), 182) AND d.demand_date < CAST(date_trunc('WEEK', current_date()) AS DATE)
# MAGIC GROUP BY ALL
# MAGIC UNION ALL
# MAGIC SELECT CAST(date_trunc('WEEK', f.demand_date) AS DATE), concat(p.category, ' · forecast'), round(sum(f.units_ordered_forecast))
# MAGIC FROM demand_forecast f JOIN products p USING (sku)
# MAGIC WHERE f.demand_date >= CAST(date_trunc('WEEK', current_date()) AS DATE) + INTERVAL 7 DAYS
# MAGIC   AND f.demand_date < CAST(date_trunc('WEEK', (SELECT max(demand_date) FROM demand_forecast)) AS DATE)
# MAGIC GROUP BY ALL
# MAGIC ORDER BY week, series) SELECT `week`,SUM(`units`) `column_4158455225`,`series` FROM q GROUP BY `week`,`series`

# COMMAND ----------

# DBTITLE 1,1.2b Next 30 days — forecast vs the last 30 days, by subcategory
# MAGIC %sql
# MAGIC -- Where is demand heading? Promoted subcategories with a promotion on the calendar should stand out.
# MAGIC WITH f AS (SELECT p.subcategory, sum(units_ordered_forecast) AS fc, sum(units_ordered_lower) AS lo, sum(units_ordered_upper) AS hi
# MAGIC            FROM demand_forecast d JOIN products p USING (sku)
# MAGIC            WHERE demand_date <= date_add((SELECT min(demand_date) FROM demand_forecast), 29) GROUP BY ALL),
# MAGIC a AS (SELECT p.subcategory, sum(units_ordered) AS last_30
# MAGIC       FROM demand_history d JOIN products p USING (sku)
# MAGIC       WHERE demand_date > date_sub((SELECT max(demand_date) FROM demand_history), 30) GROUP BY ALL),
# MAGIC pr AS (SELECT subcategory, concat_ws(', ', collect_list(concat(promo_id, ' ', start_date))) AS promotions_in_window
# MAGIC        FROM promotion_calendar WHERE start_date <= date_add(current_date(), 30) AND end_date >= current_date() GROUP BY ALL)
# MAGIC SELECT f.subcategory, round(a.last_30) AS last_30_days_units, round(f.fc) AS next_30_days_forecast,
# MAGIC        round(f.lo) AS low_90, round(f.hi) AS high_90, round((f.fc / a.last_30 - 1) * 100, 1) AS change_pct, pr.promotions_in_window
# MAGIC FROM f JOIN a USING (subcategory) LEFT JOIN pr USING (subcategory)
# MAGIC ORDER BY change_pct DESC;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Where is demand heading? Promoted subcategories with a promotion on the calendar should stand out.
# MAGIC WITH f AS (SELECT p.subcategory, sum(units_ordered_forecast) AS fc, sum(units_ordered_lower) AS lo, sum(units_ordered_upper) AS hi
# MAGIC            FROM demand_forecast d JOIN products p USING (sku)
# MAGIC            WHERE demand_date <= date_add((SELECT min(demand_date) FROM demand_forecast), 29) GROUP BY ALL),
# MAGIC a AS (SELECT p.subcategory, sum(units_ordered) AS last_30
# MAGIC       FROM demand_history d JOIN products p USING (sku)
# MAGIC       WHERE demand_date > date_sub((SELECT max(demand_date) FROM demand_history), 30) GROUP BY ALL),
# MAGIC pr AS (SELECT subcategory, concat_ws(', ', collect_list(concat(promo_id, ' ', start_date))) AS promotions_in_window
# MAGIC        FROM promotion_calendar WHERE start_date <= date_add(current_date(), 30) AND end_date >= current_date() GROUP BY ALL)
# MAGIC SELECT f.subcategory, round(a.last_30) AS last_30_days_units, round(f.fc) AS next_30_days_forecast,
# MAGIC        round(f.lo) AS low_90, round(f.hi) AS high_90, round((f.fc / a.last_30 - 1) * 100, 1) AS change_pct, pr.promotions_in_window
# MAGIC FROM f JOIN a USING (subcategory) LEFT JOIN pr USING (subcategory)
# MAGIC ORDER BY change_pct DESC) SELECT `subcategory`,SUM(`change_pct`) `column_2316935127` FROM q GROUP BY `subcategory`

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3–1.4 Check accuracy in MLflow — can we trust the forecast?
# MAGIC **1.3** re-runs the **exact same `ai_forecast` SQL** with history **cut off 90 days early** (the promotions and covariates for those 90 days are known, just as they will be for the real horizon) and writes `forecast_backtest`. **1.4** compares it with what actually happened and logs to the notebook's **MLflow experiment**:
# MAGIC
# MAGIC * **WAPE** (weighted absolute % error — total miss ÷ total demand; robust to slow days), **weekly MAPE**, **RMSE** and **bias** — overall, **by category** and **by location**;
# MAGIC * **90% interval coverage** (a 90% interval should cover about 90% of actual days);
# MAGIC * a **seasonal-naive challenger** (same weekday, average of the 4 weeks before the cutoff) so you can see the AI forecast earn its place.
# MAGIC
# MAGIC *Expect the biggest misses on the 30 planted anomalies inside the backtest window — no forecast sees a data-entry error coming. That's why section 2 runs anomaly detection next to forecasting.*

# COMMAND ----------

# DBTITLE 1,1.3 Backtest — the same ai_forecast with history cut 90 days early
# The forecast SQL from step 1.1, with the cutoff moved back 90 days, sent to your SQL warehouse
run_on_sql_warehouse(FORECAST_SQL.replace("{target}", "forecast_backtest"),
                     cutoff=("DATE", f"date_sub(DATE'{LAST_DAY}', 90)"), horizon_end=("DATE", f"DATE'{LAST_DAY}'"))
display(spark.sql("""
SELECT b.demand_date, b.sku, b.location_id, round(b.units_ordered_forecast, 1) AS forecast, d.units_ordered AS actual,
       round(b.units_ordered_lower, 1) AS low_90, round(b.units_ordered_upper, 1) AS high_90, b.model_version
FROM forecast_backtest b JOIN demand_history d USING (demand_date, sku, location_id)
WHERE b.sku = 'FAS-0001' ORDER BY b.location_id, b.demand_date LIMIT 21"""))

# COMMAND ----------

# DBTITLE 1,1.4 MLflow — log WAPE, MAPE, RMSE, bias and interval coverage by category and location (+ a seasonal-naive challenger)
import mlflow, numpy as np, pandas as pd
bt = spark.sql("""
WITH cut AS (SELECT min(demand_date) AS first_day FROM forecast_backtest),
naive AS (   -- seasonal naive: the average of the same weekday in the 4 weeks before the cutoff
  SELECT d.sku, d.location_id, dayofweek(d.demand_date) AS dow, avg(d.units_ordered) AS naive
  FROM demand_history d, cut WHERE d.demand_date BETWEEN date_sub(cut.first_day, 28) AND date_sub(cut.first_day, 1) GROUP BY ALL)
SELECT b.demand_date, b.sku, b.location_id, p.category, l.location_name, b.units_ordered_forecast AS forecast,
       b.units_ordered_lower AS lower, b.units_ordered_upper AS upper, d.units_ordered AS actual, n.naive, b.model_version
FROM forecast_backtest b
JOIN demand_history d USING (demand_date, sku, location_id)
JOIN products p USING (sku) JOIN locations l USING (location_id)
JOIN naive n ON n.sku = b.sku AND n.location_id = b.location_id AND n.dow = dayofweek(b.demand_date)
""").toPandas()
bt["covered"] = (bt.actual >= bt.lower) & (bt.actual <= bt.upper)
bt["week"] = pd.to_datetime(bt.demand_date).dt.to_period("W").dt.start_time

def scores(g):
    wk = g.groupby(["sku", "location_id", "week"])[["forecast", "actual", "naive"]].sum()
    wk = wk[wk.actual > 0]
    return pd.Series({
        "wape_pct": 100 * (g.forecast - g.actual).abs().sum() / g.actual.sum(),
        "weekly_mape_pct": 100 * ((wk.forecast - wk.actual).abs() / wk.actual).mean(),
        "rmse_units": np.sqrt(((g.forecast - g.actual) ** 2).mean()),
        "bias_pct": 100 * (g.forecast.sum() - g.actual.sum()) / g.actual.sum(),
        "interval_coverage_pct": 100 * g.covered.mean(),
        "naive_wape_pct": 100 * (g.naive - g.actual).abs().sum() / g.actual.sum(),
        "naive_weekly_mape_pct": 100 * ((wk.naive - wk.actual).abs() / wk.actual).mean()}).round(1)
overall = scores(bt)
by_cat = bt.groupby("category").apply(scores).reset_index()
by_loc = bt.groupby("location_name").apply(scores).reset_index()
slug = lambda s: re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()

experiment()
with mlflow.start_run(run_name="1.4 ai_forecast backtest (90 days)") as run:
    mlflow.log_params({"function": "ai_forecast", "model_version": bt.model_version.iloc[0], "horizon_days": 90, "frequency": "D",
                       "prediction_interval_width": 0.9, "covariates": "is_promotion, commodity_price_index, freight_cost_index",
                       "group_col": "sku, location_id", "series": bt.groupby(["sku", "location_id"]).ngroups})
    mlflow.log_metrics({k: float(v) for k, v in overall.items() if not k.startswith("naive")})
    for r in by_cat.itertuples():
        mlflow.log_metrics({f"wape_pct_{slug(r.category)}": r.wape_pct, f"bias_pct_{slug(r.category)}": r.bias_pct})
    for r in by_loc.itertuples():
        mlflow.log_metrics({f"wape_pct_{slug(r.location_name)}": r.wape_pct})
    mlflow.log_table(by_cat, "backtest_by_category.json")
    mlflow.log_table(by_loc, "backtest_by_location.json")
    show_run(run, "AI Function: forecast backtest")
with mlflow.start_run(run_name="1.4 challenger: seasonal naive") as run:
    mlflow.log_params({"function": "seasonal naive (same weekday, 4 weeks before the cutoff)", "horizon_days": 90})
    mlflow.log_metrics({"wape_pct": float(overall.naive_wape_pct), "weekly_mape_pct": float(overall.naive_weekly_mape_pct)})
    show_run(run, "Challenger")
print(f"ai_forecast: WAPE {overall.wape_pct}% · weekly MAPE {overall.weekly_mape_pct}% · bias {overall.bias_pct}% · 90% interval covers {overall.interval_coverage_pct}% of days"
      f"  |  seasonal naive: WAPE {overall.naive_wape_pct}% · weekly MAPE {overall.naive_weekly_mape_pct}%")
display(by_cat)
display(by_loc)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1.5 💬 Ask Genie — forecast
# MAGIC Same insight, no SQL. Genie writes and runs the query against the governed tables (about 15 seconds).

# COMMAND ----------

# DBTITLE 1,1.5 💬 Ask Genie
ask("What's the forecasted demand for Fasteners at the Midwest DC next month?", before=("Step 1.1 (the forecast SQL)", 69))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1.6 🛠 Try it yourself
# MAGIC Set the **`forecast_days`** widget to `30`, re-run **S.2** and **step 1.1**. Compare `units_ordered_upper - units_ordered_lower` for the same SKU and day with the 90-day run — does the interval get narrower closer in? Then, in **step 1.1**, remove `'commodity_price_index', 'freight_cost_index'` from `covariate_col` and re-run steps 1.3–1.4: does the WAPE for **Raw Materials** change?

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Demand anomaly detection — what needs investigating?
# MAGIC **Business question:** *Are there any unusual demand patterns that need investigation?*
# MAGIC
# MAGIC | Step | Question | Capability |
# MAGIC |---|---|---|
# MAGIC | 2.1 | Which **days of demand** were abnormal — spikes, drops, data errors? | `ai_detect_anomalies` on units ordered → `demand_anomalies` |
# MAGIC | 2.2 | Which **revenue** days were abnormal *after accounting for promotions*? | `ai_detect_anomalies` with **promotion as a covariate** → `revenue_anomalies` |
# MAGIC | 2.3 | **How good is it?** Detection rate and false-positive rate against the answer key | **MLflow** `mlflow.genai.evaluate` |
# MAGIC
# MAGIC Both runs score **only the last 90 days** of each series (`only_last_n => 90`) and use everything before as context. Adjust the `anomaly_threshold` widget to tune sensitivity.
# MAGIC
# MAGIC *Fallback: if the Predictive AI Functions preview isn't enabled, a rolling 28-day mean ± 2.5 standard deviations runs instead (`method` column).*

# COMMAND ----------

# DBTITLE 1,2.1 Run ai_detect_anomalies on daily demand (SQL warehouse)
# ai_detect_anomalies runs on Databricks SQL — this cell sends the SQL below, exactly as written, to your SQL warehouse.
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: rolling 28-day mean ± 2.5 std of the same SKU x location as bounds — illustrative only
    CREATE OR REPLACE TABLE demand_anomalies AS
    WITH d AS (SELECT demand_date, sku, location_id, CAST(sum(units_ordered) AS DOUBLE) AS units_ordered FROM demand_history GROUP BY ALL),
    w AS (SELECT *, avg(units_ordered) OVER (PARTITION BY sku, location_id, dayofweek(demand_date) ORDER BY demand_date ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS mu,
                    stddev(units_ordered) OVER (PARTITION BY sku, location_id ORDER BY demand_date ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS sd
          FROM d)
    SELECT demand_date, sku, location_id, units_ordered, mu AS expected, mu - 2.5 * sd AS lower_bound, mu + 2.5 * sd AS upper_bound,
           least(1.0, abs(units_ordered - mu) / nullif(4 * sd, 0)) AS anomaly_score,
           abs(units_ordered - mu) > 2.5 * sd AS is_anomaly, 'rolling 28-day baseline (fallback)' AS method
    FROM w WHERE demand_date > date_sub((SELECT max(demand_date) FROM demand_history), 90);
  END;

  CREATE OR REPLACE TABLE demand_anomalies AS
  SELECT a.*, 'ai_detect_anomalies' AS method
  FROM ai_detect_anomalies(
    TABLE(
      SELECT demand_date, sku, location_id,
             CAST(SUM(units_ordered) AS DOUBLE) AS units_ordered    -- pre-aggregate: unique timestamps per series
      FROM demand_history
      GROUP BY demand_date, sku, location_id
    ),
    time_col          => 'demand_date',
    value_col         => 'units_ordered',
    group_col         => array('sku', 'location_id'),
    anomaly_threshold => anomaly_threshold,
    only_last_n       => 90,
    smoothing         => true
  ) a;
END;
""", anomaly_threshold=("DOUBLE", num("anomaly_threshold", 0.95)))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2 Revenue anomalies — with promotion as a covariate
# MAGIC A promotion that triples demand isn't an anomaly — it's the plan. Passing `covariate_col => 'is_promotion'` gives `ai_detect_anomalies` the promotion calendar as context for every day, so it can learn what a promoted day normally looks like for each item. Revenue also tells a different story than units: an order-entry error (an extra zero) inflates **units ordered** but never ships, so revenue doesn't move — while a customer's supply disruption hits both. Step 2.3 measures how each run treats the planted anomalies **and** the promotions, so you can see which signal to use for what.

# COMMAND ----------

# DBTITLE 1,2.2 Run ai_detect_anomalies on revenue with promotion as a covariate (SQL warehouse)
run_on_sql_warehouse(r"""
BEGIN
  DECLARE EXIT HANDLER FOR SQLEXCEPTION
  BEGIN
    -- Fallback: rolling 28-day mean ± 2.5 std, promotion days excluded from the baseline and never flagged — illustrative only
    CREATE OR REPLACE TABLE revenue_anomalies AS
    WITH d AS (SELECT demand_date, sku, location_id, CAST(sum(revenue) AS DOUBLE) AS revenue, CAST(max(CAST(is_promotion AS INT)) AS DOUBLE) AS is_promotion
               FROM demand_history GROUP BY ALL),
    w AS (SELECT *, avg(CASE WHEN is_promotion = 0 THEN revenue END) OVER (PARTITION BY sku, location_id, dayofweek(demand_date) ORDER BY demand_date ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS mu,
                    stddev(CASE WHEN is_promotion = 0 THEN revenue END) OVER (PARTITION BY sku, location_id ORDER BY demand_date ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS sd
          FROM d)
    SELECT demand_date, sku, location_id, revenue, is_promotion, mu AS expected, mu - 2.5 * sd AS lower_bound, mu + 2.5 * sd AS upper_bound,
           least(1.0, abs(revenue - mu) / nullif(4 * sd, 0)) AS anomaly_score,
           is_promotion = 0 AND abs(revenue - mu) > 2.5 * sd AS is_anomaly, 'rolling 28-day baseline (fallback)' AS method
    FROM w WHERE demand_date > date_sub((SELECT max(demand_date) FROM demand_history), 90);
  END;

  CREATE OR REPLACE TABLE revenue_anomalies AS
  SELECT a.*, 'ai_detect_anomalies (promotion covariate)' AS method
  FROM ai_detect_anomalies(
    TABLE(
      SELECT demand_date, sku, location_id,
             CAST(SUM(revenue) AS DOUBLE) AS revenue,                                  -- pre-aggregate: unique timestamps
             CAST(MAX(CAST(is_promotion AS INT)) AS DOUBLE) AS is_promotion
      FROM demand_history
      GROUP BY demand_date, sku, location_id
    ),
    time_col          => 'demand_date',
    value_col         => 'revenue',
    group_col         => array('sku', 'location_id'),
    covariate_col     => 'is_promotion',
    anomaly_threshold => anomaly_threshold,
    only_last_n       => 90
  ) a;
END;
""", anomaly_threshold=("DOUBLE", num("anomaly_threshold", 0.95)))

# COMMAND ----------

# DBTITLE 1,2.2b Flagged anomalies — the investigation list
# MAGIC %sql
# MAGIC -- Flagged demand anomalies by week — chart this as stacked columns: x = week, y = days_flagged, color = signal
# MAGIC SELECT CAST(date_trunc('WEEK', demand_date) AS DATE) AS week, 'units ordered' AS signal, count_if(is_anomaly) AS days_flagged FROM demand_anomalies GROUP BY ALL
# MAGIC UNION ALL
# MAGIC SELECT CAST(date_trunc('WEEK', demand_date) AS DATE), 'revenue (promotion-aware)', count_if(is_anomaly) FROM revenue_anomalies GROUP BY ALL
# MAGIC ORDER BY week, signal;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Flagged demand anomalies by week — chart this as stacked columns: x = week, y = days_flagged, color = signal
# MAGIC SELECT CAST(date_trunc('WEEK', demand_date) AS DATE) AS week, 'units ordered' AS signal, count_if(is_anomaly) AS days_flagged FROM demand_anomalies GROUP BY ALL
# MAGIC UNION ALL
# MAGIC SELECT CAST(date_trunc('WEEK', demand_date) AS DATE), 'revenue (promotion-aware)', count_if(is_anomaly) FROM revenue_anomalies GROUP BY ALL
# MAGIC ORDER BY week, signal) SELECT `week`,SUM(`days_flagged`) `column_6525190663`,`signal` FROM q GROUP BY `week`,`signal`

# COMMAND ----------

# MAGIC %md
# MAGIC *Expect the **Labor Day** and **Thanksgiving** weeks to show up too: B2B demand really does collapse on a holiday, so these are genuine dips rather than data problems — a planner dismisses them in seconds (the `is_holiday_adjacent` flag in `demand_history` tells you which days they are).*

# COMMAND ----------

# DBTITLE 1,2.2c The biggest anomalies — units vs revenue, with the promotion flag
# MAGIC %sql
# MAGIC SELECT a.demand_date, a.sku, p.product_name, l.location_name, round(a.units_ordered) AS units_ordered, round(a.expected) AS expected_units,
# MAGIC        round(a.anomaly_score, 2) AS anomaly_score, d.units_shipped, d.is_promotion,
# MAGIC        coalesce(r.is_anomaly, false) AS revenue_also_flagged, a.method
# MAGIC FROM demand_anomalies a
# MAGIC JOIN products p USING (sku) JOIN locations l USING (location_id)
# MAGIC JOIN demand_history d USING (demand_date, sku, location_id)
# MAGIC LEFT JOIN revenue_anomalies r USING (demand_date, sku, location_id)
# MAGIC WHERE a.is_anomaly
# MAGIC ORDER BY a.anomaly_score DESC, abs(a.units_ordered - a.expected) DESC
# MAGIC LIMIT 25;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.3 Check detection in MLflow — did we find the planted anomalies, and only those?
# MAGIC Every planted anomaly and every recent promotion from `ground_truth` becomes a record in a versioned **MLflow evaluation dataset in Unity Catalog** (`anomaly_detection_eval` — it shows in the experiment's *Datasets* tab). A planted anomaly **should** be flagged; a promotion **should not** (it's on the calendar). `mlflow.genai.evaluate` runs a **traced `predict_fn`** that returns what each detector flagged for that SKU, location and dates, and **custom scorers** grade both detectors — every record becomes a trace you can open. On top, the run logs the **detection rate by anomaly type** and the **false-positive rate** on ordinary days.

# COMMAND ----------

# DBTITLE 1,2.3 MLflow — detection rate and false-positive rate vs the answer key (mlflow.genai.evaluate)
# Answer key: reads ground_truth (event_type 'demand_anomaly' = confirmed anomalies in the last 90 days; recent promotions come from
# ground_truth 'promotion' rows + promotion_calendar and should NOT be flagged).
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.12) — without 'demand_anomaly' rows this cell skips itself.
import mlflow, pandas as pd
from mlflow.genai.scorers import scorer
if answer_key("demand_anomaly") == 0:
    print("No 'demand_anomaly' rows in ground_truth — skipping this check. To score your own data, add the anomalies your planners confirmed (step 0.12).")
else:
    events = spark.sql("""
    SELECT event_id, event_type, description, CAST(sku AS STRING) AS sku, CAST(location_id AS STRING) AS location_id,
           CAST(min(event_date) AS STRING) AS start_date, CAST(max(event_date) AS STRING) AS end_date
    FROM ground_truth WHERE event_type = 'demand_anomaly' GROUP BY ALL
    UNION ALL   -- every recent promotion, per SKU x location it touched
    SELECT g.event_id, 'promotion', g.description, s.sku, s.location_id, CAST(greatest(c.start_date, w.d0) AS STRING), CAST(least(c.end_date, w.d1) AS STRING)
    FROM ground_truth g JOIN promotion_calendar c ON c.promo_id = g.event_id
    JOIN (SELECT min(demand_date) AS d0, max(demand_date) AS d1 FROM demand_anomalies) w ON c.end_date >= w.d0 AND c.start_date <= w.d1
    JOIN (SELECT DISTINCT d.sku, d.location_id, p.subcategory FROM demand_history d JOIN products p USING (sku)) s ON s.subcategory = c.subcategory
    """).toPandas()
    anomaly_ds = eval_dataset("anomaly_detection_eval", [
        {"inputs": {"event_id": r.event_id, "sku": r.sku, "location_id": r.location_id, "start_date": r.start_date, "end_date": r.end_date},
         "expectations": {"should_flag": r.event_type == "demand_anomaly", "event_type": r.event_type}} for r in events.itertuples()])

    flags = spark.sql("""SELECT a.sku, a.location_id, CAST(a.demand_date AS STRING) AS d, a.is_anomaly AS units_flag, coalesce(r.is_anomaly, false) AS revenue_flag
                         FROM demand_anomalies a LEFT JOIN revenue_anomalies r USING (demand_date, sku, location_id)""").toPandas()
    FLAGS = {(r.sku, r.location_id, r.d): (bool(r.units_flag), bool(r.revenue_flag)) for r in flags.itertuples()}

    @mlflow.trace(span_type="TOOL")
    def detectors(event_id, sku, location_id, start_date, end_date):
        """What each ai_detect_anomalies run flagged for this SKU x location between start_date and end_date."""
        days = pd.date_range(start_date, end_date).strftime("%Y-%m-%d")
        hits = [FLAGS.get((sku, location_id, d), (False, False)) for d in days]
        return {"units_detector_flagged": any(h[0] for h in hits), "revenue_detector_flagged": any(h[1] for h in hits)}
    @scorer
    def units_detector_correct(outputs, expectations): return outputs["units_detector_flagged"] == expectations["should_flag"]
    @scorer
    def promotion_aware_detector_correct(outputs, expectations): return outputs["revenue_detector_flagged"] == expectations["should_flag"]

    experiment()
    with mlflow.start_run(run_name="2.3 ai_detect_anomalies vs ground truth") as run:
        res = mlflow.genai.evaluate(data=anomaly_ds, predict_fn=detectors, scorers=[units_detector_correct, promotion_aware_detector_correct])
        # detection rate by planted type, and false positives on ordinary days (no planted anomaly, no promotion)
        out = events.copy()
        pred = [detectors(r.event_id, r.sku, r.location_id, r.start_date, r.end_date) for r in events.itertuples()]
        out["units_flagged"] = [p["units_detector_flagged"] for p in pred]; out["revenue_flagged"] = [p["revenue_detector_flagged"] for p in pred]
        out["kind"] = out.description.str.split(":").str[0].where(out.event_type == "demand_anomaly", "Promotion (should NOT be flagged)")
        summary = out.groupby("kind").agg(events=("event_id", "count"), units_detector_flagged_pct=("units_flagged", lambda x: round(100 * x.mean(), 1)),
                                          revenue_detector_flagged_pct=("revenue_flagged", lambda x: round(100 * x.mean(), 1))).reset_index()
        fp = spark.sql("""
          SELECT round(100 * avg(CAST(a.is_anomaly AS INT)), 2) AS units_fp_pct, round(100 * avg(CAST(coalesce(r.is_anomaly, false) AS INT)), 2) AS revenue_fp_pct, count(*) AS ordinary_days
          FROM demand_anomalies a LEFT JOIN revenue_anomalies r USING (demand_date, sku, location_id) JOIN demand_history d USING (demand_date, sku, location_id)
          WHERE NOT d.is_promotion AND NOT EXISTS (SELECT 1 FROM ground_truth g WHERE g.event_type = 'demand_anomaly' AND g.sku = a.sku AND g.location_id = a.location_id AND g.event_date = a.demand_date)
        """).first()
        anomalies = out[out.event_type == "demand_anomaly"]; promos = out[out.event_type == "promotion"]
        mlflow.log_params({"anomaly_threshold": num("anomaly_threshold", 0.95), "only_last_n": 90, "method": spark.table("demand_anomalies").first().method})
        mlflow.log_metrics({"units_detection_rate_pct": round(100 * anomalies.units_flagged.mean(), 1),
                            "revenue_detection_rate_pct": round(100 * anomalies.revenue_flagged.mean(), 1),
                            "units_promotions_flagged_pct": round(100 * promos.units_flagged.mean(), 1),
                            "revenue_promotions_flagged_pct": round(100 * promos.revenue_flagged.mean(), 1),
                            "units_false_positive_rate_pct": float(fp.units_fp_pct), "revenue_false_positive_rate_pct": float(fp.revenue_fp_pct)})
        mlflow.log_table(summary, "detection_by_type.json")
        show_run(run, "AI Function: anomaly detection vs ground truth")
    display(summary)
    print(f"Units detector: found {anomalies.units_flagged.sum()} of {len(anomalies)} planted anomalies, false-positive rate {fp.units_fp_pct}% of {fp.ordinary_days:,} ordinary days · "
          f"promotion-aware revenue detector: flagged {promos.revenue_flagged.mean():.0%} of promotions (units detector: {promos.units_flagged.mean():.0%})")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.4 💬 Ask Genie — anomalies
# MAGIC Same insight, no SQL.

# COMMAND ----------

# DBTITLE 1,2.4 💬 Ask Genie
ask("Which SKUs had demand anomalies in the last 30 days?", before=("Steps 2.1 and 2.2c (detect and list anomalies)", 42))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2.5 🛠 Try it yourself
# MAGIC Set **`anomaly_threshold`** to `0.90`, re-run **S.2**, **steps 2.1–2.2** and **step 2.3**. How many more anomalies appear — and does the detection rate go up more than the false-positive rate? Then set it to `0.99` and compare again.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Demand driver analysis — why did demand change?
# MAGIC **Business question:** *What drove the change in demand last quarter vs the quarter before?*
# MAGIC
# MAGIC `ai_top_drivers` compares a **test** group with a **control** group and ranks the segments — and **combinations** of segments — that explain the difference, in one SQL call. It uses clean quarter boundaries from S.2: **control = the previous full quarter** (`pq_start` to the day before `lfq_start`), **test = the last full quarter** (`lfq_start` to `lfq_end`), so the periods never overlap.
# MAGIC
# MAGIC **Key design notes:**
# MAGIC * `is_test` must be **boolean**, and rows where it's NULL are dropped — so the NULL filter sits in the **outer** `WHERE` (not in the same `SELECT` that defines `is_test`).
# MAGIC * All dimension columns are **cast to STRING** — otherwise numeric IDs would be treated as quantities and grouped into ranges.
# MAGIC * `aggregation => 'sum'` because we want the **total** demand change.
# MAGIC * A segment that covers almost every row (e.g. `is_promotion=false` — 96% of days have no promotion) just restates the total, so the views below keep segments with **`support` under 90%** (plus `all`, the total itself).

# COMMAND ----------

# DBTITLE 1,3.1 ai_top_drivers — what explains last quarter's demand change (SQL warehouse)
# ai_top_drivers runs on Databricks SQL — this cell sends the SQL below, exactly as written, to your SQL warehouse.
DRIVERS_SQL = r"""
CREATE OR REPLACE TABLE {target} AS
SELECT * FROM ai_top_drivers(
  input => TABLE(
    SELECT * FROM (
      SELECT
        CAST(p.category AS STRING) AS category,
        CAST(p.subcategory AS STRING) AS subcategory,
        CAST(l.region AS STRING) AS region,
        CAST(l.location_name AS STRING) AS location_name,
        CAST(p.supplier AS STRING) AS supplier,
        CAST(d.is_promotion AS STRING) AS is_promotion,
        CAST(d.{metric} AS DOUBLE) AS {metric},
        CASE
          WHEN d.demand_date BETWEEN pq_start AND date_sub(lfq_start, 1) THEN FALSE   -- previous quarter (control)
          WHEN d.demand_date BETWEEN lfq_start AND lfq_end THEN TRUE                  -- last full quarter (test)
          ELSE NULL
        END AS is_test
      FROM demand_history d
      JOIN products p ON d.sku = p.sku
      JOIN locations l ON d.location_id = l.location_id
      WHERE d.demand_date >= pq_start
    ) sub
    WHERE is_test IS NOT NULL
  ),
  metric      => '{metric}',
  is_test     => 'is_test',
  dimensions  => ARRAY('category', 'subcategory', 'region', 'location_name', 'supplier', 'is_promotion'),
  aggregation => 'sum'
)
ORDER BY ABS(change) DESC;
"""
QUARTERS = dict(lfq_start=("DATE", "CAST(date_trunc('QUARTER', date_sub(date_trunc('QUARTER', current_date()), 1)) AS DATE)"),
                lfq_end=("DATE", "date_sub(date_trunc('QUARTER', current_date()), 1)"),
                pq_start=("DATE", "add_months(CAST(date_trunc('QUARTER', date_sub(date_trunc('QUARTER', current_date()), 1)) AS DATE), -3)"))
run_on_sql_warehouse(DRIVERS_SQL.replace("{target}", "demand_drivers").replace("{metric}", "units_ordered"), **QUARTERS)

# COMMAND ----------

# DBTITLE 1,3.2 ai_top_drivers — the same question for revenue (SQL warehouse)
# Same pattern, metric => 'revenue'
run_on_sql_warehouse(DRIVERS_SQL.replace("{target}", "revenue_drivers").replace("{metric}", "revenue"), **QUARTERS)

# COMMAND ----------

# DBTITLE 1,3.3 The top drivers — units and revenue
# MAGIC %sql
# MAGIC -- What drove the change? Top 8 segments for each metric ('all' = the total change)
# MAGIC SELECT 'units ordered' AS metric, array_join(contributor, ' & ') AS contributor, round(metric_control) AS previous_quarter, round(metric_test) AS last_quarter,
# MAGIC        round(change) AS change, round(relative_change * 100, 1) AS change_pct, round(support * 100, 1) AS share_of_rows_pct
# MAGIC FROM demand_drivers
# MAGIC WHERE support < 0.9 OR array_contains(contributor, 'all')
# MAGIC QUALIFY row_number() OVER (ORDER BY abs(change) DESC) <= 8
# MAGIC UNION ALL
# MAGIC SELECT 'revenue (USD)', array_join(contributor, ' & '), round(metric_control), round(metric_test), round(change), round(relative_change * 100, 1), round(support * 100, 1)
# MAGIC FROM revenue_drivers
# MAGIC WHERE support < 0.9 OR array_contains(contributor, 'all')
# MAGIC QUALIFY row_number() OVER (ORDER BY abs(change) DESC) <= 8
# MAGIC ORDER BY metric DESC, abs(change) DESC;

# COMMAND ----------

# DBTITLE 1,3.3b Demand change by segment — chart
# MAGIC %sql
# MAGIC -- The segments behind last quarter's change in units (chart this as horizontal bars: x = contributor, y = change)
# MAGIC SELECT array_join(contributor, ' & ') AS contributor, round(change) AS change
# MAGIC FROM demand_drivers
# MAGIC WHERE NOT array_contains(contributor, 'all') AND support < 0.9
# MAGIC QUALIFY row_number() OVER (ORDER BY abs(change) DESC) <= 10
# MAGIC ORDER BY abs(change) DESC;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- The segments behind last quarter's change in units (chart this as horizontal bars: x = contributor, y = change)
# MAGIC SELECT array_join(contributor, ' & ') AS contributor, round(change) AS change
# MAGIC FROM demand_drivers
# MAGIC WHERE NOT array_contains(contributor, 'all') AND support < 0.9
# MAGIC QUALIFY row_number() OVER (ORDER BY abs(change) DESC) <= 10
# MAGIC ORDER BY abs(change) DESC) SELECT `contributor`,SUM(`change`) `column_7460979068` FROM q GROUP BY `contributor`

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3.4 💬 Ask Genie — drivers
# MAGIC Same insight, no SQL.

# COMMAND ----------

# DBTITLE 1,3.4 💬 Ask Genie
ask("What drove the change in demand last quarter?", before=("Step 3.1 (the ai_top_drivers SQL)", 36))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3.5 🛠 Try it yourself
# MAGIC In **step 3.1**, change `aggregation => 'sum'` to `aggregation => 'avg'` and re-run it with step 3.3. With `avg`, `ai_top_drivers` explains the change in **average daily units per SKU × location** rather than total units — does Packaging still lead, and do segments with few rows move up or down? Change it back to `'sum'` when you're done.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Replenishment recommendations — what do we reorder, and how much?
# MAGIC **Business question:** *Which SKUs need to be reordered now, and how much should we order?*
# MAGIC
# MAGIC The current policy (step 0.5) reorders from **trailing** demand. Step 4.1 replaces it with the **forecast** from section 1 — so upcoming promotions, seasonal ramps and trends are covered *before* they hit — and checks **open purchase orders** so nothing is double-ordered:
# MAGIC
# MAGIC | Column | How it's calculated |
# MAGIC |---|---|
# MAGIC | `forecast_daily_demand` | Average `units_ordered_forecast` over the item's lead time (from `demand_forecast`) |
# MAGIC | `reorder_point` | forecast daily demand × (lead time + safety stock days) |
# MAGIC | `open_po_qty`, `overdue_po_qty`, `days_to_next_receipt` | Outstanding qty on `Open` / `Partial` POs; the part already past its expected date; days until the next **on-time** PO is due (the lead time if none) |
# MAGIC | `urgency` | **CRITICAL** = available stock runs out before the next on-time PO can arrive · **HIGH** = available + on-time POs (overdue POs don't count — you can't rely on them) are below the reorder point · **MEDIUM** = will cross it before next week's review · **OK** |
# MAGIC | `suggested_order_qty` | Covers forecast demand over lead time + safety stock + 7-day review, minus available and **all** on-order stock (so nothing is double-ordered), rounded **up** to the MOQ |
# MAGIC | `recommended_action` | *Place order now*, *Expedite overdue PO* (stock is short only because a PO is late) or *No action* |

# COMMAND ----------

# DBTITLE 1,4.1 Calculate reorder signals — forecast + inventory + open POs
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE reorder_signals AS
# MAGIC WITH inv AS (
# MAGIC   SELECT * FROM inventory_snapshots WHERE snapshot_date = (SELECT max(snapshot_date) FROM inventory_snapshots)
# MAGIC ), fc AS (    -- forecast daily demand over each item's lead time (capped at the forecast horizon)
# MAGIC   SELECT f.sku, f.location_id, avg(f.units_ordered_forecast) AS forecast_daily
# MAGIC   FROM demand_forecast f JOIN products p USING (sku) JOIN inv i USING (sku, location_id)
# MAGIC   WHERE f.demand_date > i.snapshot_date AND f.demand_date <= date_add(i.snapshot_date, p.lead_time_days)
# MAGIC   GROUP BY ALL
# MAGIC ), po AS (    -- open POs: avoid double-ordering, and spot the late ones
# MAGIC   SELECT sku, location_id, count(*) AS open_pos, sum(qty_ordered - qty_received) AS open_po_qty,
# MAGIC          sum(CASE WHEN expected_delivery < current_date() THEN qty_ordered - qty_received ELSE 0 END) AS overdue_po_qty,
# MAGIC          min(CASE WHEN expected_delivery >= current_date() THEN expected_delivery END) AS next_on_time_delivery
# MAGIC   FROM purchase_orders WHERE po_status IN ('Open', 'Partial')
# MAGIC   GROUP BY ALL
# MAGIC ), s AS (
# MAGIC   SELECT i.sku, p.product_name, p.category, p.subcategory, p.supplier, i.location_id, l.location_name, l.region,
# MAGIC          p.lead_time_days, p.safety_stock_days, p.min_order_qty, p.unit_cost, p.shelf_life_days,
# MAGIC          i.on_hand_qty, i.allocated_qty, i.available_qty,
# MAGIC          coalesce(po.open_pos, 0) AS open_pos, coalesce(po.open_po_qty, 0) AS open_po_qty, coalesce(po.overdue_po_qty, 0) AS overdue_po_qty,
# MAGIC          coalesce(datediff(po.next_on_time_delivery, current_date()), p.lead_time_days) AS days_to_next_receipt,
# MAGIC          greatest(fc.forecast_daily, 0.1) AS fd,
# MAGIC          i.reorder_point AS current_policy_reorder_point
# MAGIC   FROM inv i JOIN products p USING (sku) JOIN locations l USING (location_id)
# MAGIC   JOIN fc USING (sku, location_id) LEFT JOIN po USING (sku, location_id)
# MAGIC ), calc AS (
# MAGIC   SELECT *,
# MAGIC          round(fd, 1) AS forecast_daily_demand,
# MAGIC          round(fd * (lead_time_days + safety_stock_days)) AS reorder_point,
# MAGIC          available_qty + open_po_qty AS inventory_position,
# MAGIC          round(available_qty / fd, 1) AS days_of_supply,
# MAGIC          available_qty + open_po_qty - overdue_po_qty AS position_excl_overdue,
# MAGIC          -- overdue POs still count against double-ordering, but not as stock you can rely on
# MAGIC          CASE WHEN available_qty / fd < days_to_next_receipt THEN 'CRITICAL'
# MAGIC               WHEN available_qty + open_po_qty - overdue_po_qty < fd * (lead_time_days + safety_stock_days) THEN 'HIGH'
# MAGIC               WHEN available_qty + open_po_qty - overdue_po_qty < fd * (lead_time_days + safety_stock_days + 7) THEN 'MEDIUM'
# MAGIC               ELSE 'OK' END AS urgency,
# MAGIC          CAST(ceil(greatest(0, fd * (lead_time_days + safety_stock_days + 7) - available_qty - open_po_qty) / min_order_qty) * min_order_qty AS INT) AS order_qty_calc
# MAGIC   FROM s
# MAGIC )
# MAGIC SELECT sku, product_name, category, subcategory, supplier, location_id, location_name, region,
# MAGIC        lead_time_days, safety_stock_days, min_order_qty, unit_cost, shelf_life_days,
# MAGIC        on_hand_qty, allocated_qty, available_qty, open_pos, open_po_qty, overdue_po_qty, days_to_next_receipt, inventory_position, position_excl_overdue,
# MAGIC        forecast_daily_demand, days_of_supply, current_policy_reorder_point, reorder_point, urgency,
# MAGIC        urgency <> 'OK' AS needs_reorder,
# MAGIC        CASE WHEN urgency = 'OK' THEN 0 ELSE order_qty_calc END AS suggested_order_qty,
# MAGIC        round(CASE WHEN urgency = 'OK' THEN 0 ELSE order_qty_calc END * unit_cost, 2) AS estimated_order_cost,
# MAGIC        CASE WHEN urgency = 'OK' THEN 'No action'
# MAGIC             WHEN order_qty_calc > 0 THEN 'Place order now'
# MAGIC             WHEN overdue_po_qty > 0 THEN 'Expedite overdue PO'
# MAGIC             ELSE 'Monitor' END AS recommended_action,
# MAGIC        -- perishable check: would the stock after this order last longer than half the shelf life?
# MAGIC        shelf_life_days IS NOT NULL AND (available_qty + open_po_qty + CASE WHEN urgency = 'OK' THEN 0 ELSE order_qty_calc END) / fd > 0.5 * shelf_life_days AS perishable_risk
# MAGIC FROM calc;
# MAGIC
# MAGIC SELECT urgency, count(*) AS sku_locations, sum(suggested_order_qty) AS units_to_order, round(sum(estimated_order_cost)) AS estimated_cost_usd,
# MAGIC        count_if(recommended_action = 'Expedite overdue PO') AS expedite_only
# MAGIC FROM reorder_signals GROUP BY urgency
# MAGIC ORDER BY CASE urgency WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 ELSE 4 END;

# COMMAND ----------

# DBTITLE 1,4.1b Reorder urgency by location — chart
# MAGIC %sql
# MAGIC -- SKU x location count by urgency and site (chart this as stacked columns: x = location_name, y = skus, color = urgency)
# MAGIC SELECT location_name, urgency, count(*) AS skus
# MAGIC FROM reorder_signals
# MAGIC WHERE urgency <> 'OK'
# MAGIC GROUP BY ALL
# MAGIC ORDER BY location_name, urgency;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- SKU x location count by urgency and site (chart this as stacked columns: x = location_name, y = skus, color = urgency)
# MAGIC SELECT location_name, urgency, count(*) AS skus
# MAGIC FROM reorder_signals
# MAGIC WHERE urgency <> 'OK'
# MAGIC GROUP BY ALL
# MAGIC ORDER BY location_name, urgency) SELECT `location_name`,SUM(`skus`) `column_2437738617`,`urgency` FROM q GROUP BY `location_name`,`urgency`

# COMMAND ----------

# DBTITLE 1,4.1c The reorder list
# MAGIC %sql
# MAGIC SELECT urgency, sku, product_name, location_name, supplier, available_qty, days_of_supply, lead_time_days, open_po_qty, overdue_po_qty,
# MAGIC        reorder_point, current_policy_reorder_point, suggested_order_qty, estimated_order_cost, recommended_action, perishable_risk
# MAGIC FROM reorder_signals
# MAGIC WHERE needs_reorder
# MAGIC ORDER BY CASE urgency WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 ELSE 3 END, estimated_order_cost DESC
# MAGIC LIMIT 30;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.2 Explain every reorder — `ai_gen`
# MAGIC Buyers act faster on a recommendation they can read. For every **CRITICAL** and **HIGH** SKU × location (up to 40, most urgent first), `ai_gen` writes **one paragraph**: what to do, why (stock, forecast, lead time, late POs), and what it costs — and for **perishable food items** (`shelf_life_days`), a warning when the order would leave more stock than can be sold before it expires.

# COMMAND ----------

# DBTITLE 1,4.2 ai_gen writes the reorder recommendations
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE reorder_narratives AS
# MAGIC WITH top AS (
# MAGIC   SELECT * FROM reorder_signals
# MAGIC   WHERE urgency IN ('CRITICAL', 'HIGH')
# MAGIC   ORDER BY CASE urgency WHEN 'CRITICAL' THEN 1 ELSE 2 END, estimated_order_cost DESC
# MAGIC   LIMIT 40
# MAGIC )
# MAGIC SELECT sku, product_name, location_name, supplier, urgency, suggested_order_qty, estimated_order_cost, recommended_action, perishable_risk,
# MAGIC        ai_gen(concat(
# MAGIC          'You are a supply planner at Ironridge Supply Co. Write ONE short paragraph (3-4 sentences, plain text, no bullets, no greeting) ',
# MAGIC          'recommending what the buyer should do for this item. Use only these facts and cite the numbers. ',
# MAGIC          'Item: ', product_name, ' (', sku, ') at ', location_name, '. Supplier: ', supplier, '. Urgency: ', urgency, '. ',
# MAGIC          'Available stock: ', available_qty, ' units = ', days_of_supply, ' days of supply at the forecast of ', forecast_daily_demand, ' units/day. ',
# MAGIC          'Lead time: ', lead_time_days, ' days; safety stock: ', safety_stock_days, ' days. ',
# MAGIC          'Open POs: ', open_po_qty, ' units', CASE WHEN overdue_po_qty > 0 THEN concat(', of which ', overdue_po_qty, ' units are OVERDUE from the supplier') ELSE '' END, '. ',
# MAGIC          'Recommended action: ', recommended_action, '. Suggested order: ', suggested_order_qty, ' units (MOQ ', min_order_qty, ') costing $',
# MAGIC          format_number(estimated_order_cost, 0), '. ',
# MAGIC          CASE WHEN perishable_risk THEN concat('WARNING: perishable item with a ', shelf_life_days, '-day shelf life - after this order the stock would last more than half its shelf life, so advise ordering less or splitting the delivery. ')
# MAGIC               WHEN shelf_life_days IS NOT NULL THEN concat('Perishable item (', shelf_life_days, '-day shelf life) - remind the buyer not to over-order. ') ELSE '' END
# MAGIC        )) AS recommendation
# MAGIC FROM top;
# MAGIC
# MAGIC SELECT urgency, sku, location_name, recommended_action, estimated_order_cost, recommendation
# MAGIC FROM reorder_narratives ORDER BY CASE urgency WHEN 'CRITICAL' THEN 1 ELSE 2 END, estimated_order_cost DESC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.3 Log the reorder signals in MLflow
# MAGIC The run records the **reorder signal distribution** (SKU × locations and dollars by urgency) — so every week's run can be compared with the last — and checks it against the answer key: **were the SKUs hit by the late supplier flagged?** It also compares the forecast-based reorder point with the **current trailing-demand policy** item by item: where the forecast is **10%+ higher** (upcoming promotions, growth — the old policy would run short) and where it's **10%+ lower** (seasonal slowdowns, and trailing averages inflated by past promotions and spikes — the old policy would overstock and tie up cash).

# COMMAND ----------

# DBTITLE 1,4.3 MLflow — log the reorder signal distribution and check it against the answer key
# Answer key: only the late-supplier check reads ground_truth (event_type 'supplier_delay' / 'stockout' in the last 40 days);
# the reorder distribution and the forecast-vs-policy comparison always run.
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.12) — without those rows the check is left out.
import mlflow, pandas as pd
rs = spark.table("reorder_signals").toPandas()
HAS_KEY = answer_key("supplier_delay", "stockout") > 0
late = spark.sql("SELECT DISTINCT sku, location_id FROM ground_truth WHERE event_type IN ('supplier_delay', 'stockout') AND event_date >= date_sub(current_date(), 40)").toPandas() \
       if HAS_KEY else pd.DataFrame(columns=["sku", "location_id"])
late_rs = rs.merge(late, on=["sku", "location_id"])
dist = rs.groupby("urgency").agg(sku_locations=("sku", "count"), units=("suggested_order_qty", "sum"), cost_usd=("estimated_order_cost", "sum")).round(0).reset_index()
higher = rs[rs.reorder_point > 1.1 * rs.current_policy_reorder_point]
lower = rs[rs.reorder_point < 0.9 * rs.current_policy_reorder_point]
excess_units = ((lower.current_policy_reorder_point - lower.reorder_point) * lower.unit_cost.astype(float)).sum()
experiment()
with mlflow.start_run(run_name="4.3 reorder signals") as run:
    mlflow.log_params({"forecast_days": FORECAST_DAYS, "review_period_days": 7, "forecast": spark.table("demand_forecast").first().model_version})
    mlflow.log_metrics({**{f"sku_locations_{u.lower()}": int(n) for u, n in zip(dist.urgency, dist.sku_locations)},
                        "pct_needing_reorder": round(100 * rs.needs_reorder.mean(), 1),
                        "total_reorder_cost_usd": round(float(rs.estimated_order_cost.sum()), 0),
                        **({"late_supplier_recall_pct": round(100 * late_rs.urgency.isin(["CRITICAL", "HIGH"]).mean(), 1)} if len(late_rs) else {}),
                        "items_forecast_rop_10pct_above_policy": len(higher), "items_forecast_rop_10pct_below_policy": len(lower),
                        "policy_excess_stock_usd": round(float(excess_units), 0),
                        "perishable_risk_count": int(rs.perishable_risk.sum())})
    mlflow.log_table(dist, "reorder_distribution.json")
    show_run(run, "Reorder signals")
display(dist)
print((f"{late_rs.urgency.isin(['CRITICAL', 'HIGH']).sum()} of {len(late_rs)} SKU x locations hit by the late supplier are CRITICAL or HIGH · " if len(late_rs) else "")
      + f"vs the trailing-demand policy, the forecast's reorder point is 10%+ higher for {len(higher)} items and 10%+ lower for {len(lower)} "
      f"(about ${excess_units:,.0f} of stock the old policy would hold that the forecast says isn't needed)")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.4 💬 Ask Genie — replenishment
# MAGIC Same insight, no SQL.

# COMMAND ----------

# DBTITLE 1,4.4 💬 Ask Genie
ask("Which SKUs need to be reordered right now?", before=("Step 4.1 (forecast + inventory + open POs)", 55))

# COMMAND ----------

# DBTITLE 1,4.5 💬 Ask Genie
ask("Which supplier has the most SKUs needing reorder?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4.6 🛠 Try it yourself
# MAGIC Set **`forecast_days`** to `30`, re-run **S.2**, **step 1.1** and **step 4.1**. How does the reorder list change? *(Hint: items with lead times longer than 30 days now plan on a shorter forecast window.)* Then, in **step 4.1**, change the review period from `+ 7` to `+ 14` days in both places and watch `suggested_order_qty` and the MEDIUM count move.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Order classification and demand commentary
# MAGIC **Business question:** *Can we automatically classify orders and write the weekly demand commentary?*
# MAGIC
# MAGIC | Step | What happens | AI Function |
# MAGIC |---|---|---|
# MAGIC | 5.1 | Read the buyer's note on every large recent order and label it: Regular Replenishment, Promotional Surge, Seasonal Build, New Customer Onboarding, Safety Stock Build, Bulk / Forward Buy | `ai_classify` → `order_classifications` |
# MAGIC | 5.2 | Write a 3-sentence **demand summary for each of the last 8 weeks** for the S&OP meeting | `ai_query` → `demand_commentary` |
# MAGIC | 5.3 | **How accurate is the classification?** | **MLflow** `mlflow.genai.evaluate` vs the true order types |
# MAGIC
# MAGIC > **Production pattern:** step 5.1 is a direct SQL call (one-time, on synthetic data). In production, use the **`ai_classify` Job task** (*Classification* in the Jobs UI) for recurring, incremental classification of new orders.

# COMMAND ----------

# DBTITLE 1,5.1 ai_classify labels every large order from the buyer's note
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE order_classifications AS
# MAGIC SELECT o.order_id, o.order_date, o.customer_name, o.sku, p.subcategory, o.location_id, o.quantity, o.order_value, o.order_note,
# MAGIC        ai_classify(o.order_note, ARRAY('Regular Replenishment', 'Promotional Surge', 'Seasonal Build',
# MAGIC                                        'New Customer Onboarding', 'Safety Stock Build', 'Bulk / Forward Buy')) AS order_type
# MAGIC FROM customer_orders o JOIN products p USING (sku);
# MAGIC
# MAGIC -- Order mix — chart this as columns: x = order_type, y = order_value
# MAGIC SELECT order_type, count(*) AS orders, round(sum(quantity)) AS units, round(sum(order_value)) AS order_value
# MAGIC FROM order_classifications GROUP BY order_type ORDER BY order_value DESC;

# COMMAND ----------

# MAGIC %sql WITH q AS (-- Order mix — chart this as columns: x = order_type, y = order_value
# MAGIC SELECT order_type, count(*) AS orders, round(sum(quantity)) AS units, round(sum(order_value)) AS order_value
# MAGIC FROM order_classifications GROUP BY order_type ORDER BY order_value DESC) SELECT `order_type`,SUM(`order_value`) `column_9650676464` FROM q GROUP BY `order_type`

# COMMAND ----------

# DBTITLE 1,5.2 ai_query writes the weekly demand commentary
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE demand_commentary AS
# MAGIC WITH wk AS (
# MAGIC   SELECT CAST(date_trunc('WEEK', d.demand_date) AS DATE) AS week_start, p.category,
# MAGIC          sum(d.units_ordered) AS units, sum(d.revenue) AS revenue, sum(d.units_backordered) AS backordered,
# MAGIC          sum(CASE WHEN d.is_promotion THEN d.units_ordered ELSE 0 END) AS promo_units
# MAGIC   FROM demand_history d JOIN products p USING (sku)
# MAGIC   GROUP BY ALL
# MAGIC ), tot AS (
# MAGIC   SELECT week_start, sum(units) AS units, sum(revenue) AS revenue, sum(backordered) AS backordered, sum(promo_units) AS promo_units,
# MAGIC          concat_ws('; ', collect_list(concat(category, ' ', format_number(units, 0), ' units'))) AS category_mix
# MAGIC   FROM wk GROUP BY week_start
# MAGIC ), cmp AS (
# MAGIC   SELECT t.*, lag(t.units) OVER (ORDER BY t.week_start) AS prev_week_units, ly.units AS last_year_units
# MAGIC   FROM tot t LEFT JOIN tot ly ON ly.week_start = date_sub(t.week_start, 364)
# MAGIC ), weeks AS (
# MAGIC   SELECT * FROM cmp
# MAGIC   WHERE week_start >= date_sub(CAST(date_trunc('WEEK', current_date()) AS DATE), 56) AND week_start < CAST(date_trunc('WEEK', current_date()) AS DATE)
# MAGIC ), anom AS (
# MAGIC   SELECT CAST(date_trunc('WEEK', a.demand_date) AS DATE) AS week_start, count_if(a.is_anomaly) AS anomalies,
# MAGIC          concat_ws(', ', slice(array_distinct(collect_list(CASE WHEN a.is_anomaly THEN concat(p.product_name, ' at ', l.location_name) END)), 1, 4)) AS anomaly_examples
# MAGIC   FROM demand_anomalies a JOIN products p USING (sku) JOIN locations l USING (location_id)
# MAGIC   GROUP BY ALL
# MAGIC ), promo AS (
# MAGIC   SELECT w.week_start, concat_ws('; ', collect_set(c.description)) AS promotions
# MAGIC   FROM weeks w JOIN promotion_calendar c ON c.start_date <= date_add(w.week_start, 6) AND c.end_date >= w.week_start
# MAGIC   GROUP BY ALL
# MAGIC )
# MAGIC SELECT w.week_start, round(w.units) AS units, round(w.revenue) AS revenue_usd,
# MAGIC        round((w.units / w.prev_week_units - 1) * 100, 1) AS vs_prior_week_pct, round((w.units / w.last_year_units - 1) * 100, 1) AS vs_last_year_pct,
# MAGIC        round(100 * w.promo_units / w.units, 1) AS promotion_share_pct, round(100 * (1 - w.backordered / w.units), 1) AS fill_rate_pct,
# MAGIC        coalesce(a.anomalies, 0) AS anomalies_flagged,
# MAGIC        ai_query(llm_endpoint, concat(
# MAGIC          'You are a demand planner writing the weekly demand note for the S&OP meeting at Ironridge Supply Co. ',
# MAGIC          'Write exactly 3 sentences, plain text, no bullets, no headings. Sentence 1: total demand and how it compares with the prior week and the same week last year. ',
# MAGIC          'Sentence 2: what drove it (category mix, promotions). Sentence 3: risks to watch (anomalies, fill rate / backorders). Cite the numbers below. ',
# MAGIC          'Week starting ', w.week_start, '. Units ordered: ', format_number(w.units, 0), ' (prior week ', format_number(w.prev_week_units, 0),
# MAGIC          ', same week last year ', coalesce(format_number(w.last_year_units, 0), 'n/a'), '). Revenue: $', format_number(w.revenue, 0), '. ',
# MAGIC          'By category: ', w.category_mix, '. Promotion share of units: ', round(100 * w.promo_units / w.units, 1), '%. Promotions running: ', coalesce(p.promotions, 'none'), '. ',
# MAGIC          'Fill rate: ', round(100 * (1 - w.backordered / w.units), 1), '% (', format_number(w.backordered, 0), ' units backordered). ',
# MAGIC          'Demand anomalies flagged by ai_detect_anomalies: ', coalesce(a.anomalies, 0), coalesce(concat(' (e.g. ', a.anomaly_examples, ')'), ''), '.')) AS commentary
# MAGIC FROM weeks w LEFT JOIN anom a USING (week_start) LEFT JOIN promo p USING (week_start);
# MAGIC
# MAGIC SELECT week_start, units, vs_prior_week_pct, promotion_share_pct, fill_rate_pct, anomalies_flagged, commentary FROM demand_commentary ORDER BY week_start DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.3 Check the classification in MLflow
# MAGIC The true order types from `ground_truth` are registered as a versioned **MLflow evaluation dataset in Unity Catalog** (`order_type_eval`). `mlflow.genai.evaluate` runs a **traced `predict_fn`** that returns the label `ai_classify` wrote for each order, and a **custom scorer** checks it — every order becomes a trace you can open. The run also logs **accuracy per order type** and the **confusion matrix** (which types get mixed up). About a third of the notes are deliberately ambiguous — a routine order that mentions the season, a forward buy that also wants a cushion — so expect some honest mix-ups; open the confusion matrix and a few traces to see which, and whether you'd have labeled them differently.

# COMMAND ----------

# DBTITLE 1,5.3 MLflow — ai_classify accuracy vs the true order types (mlflow.genai.evaluate)
# Answer key: reads ground_truth (event_type 'order_type': entity_id = order_id, description = the true type, one of step 5.1's labels).
# Bring your own data? Create a ground_truth view over the outcomes you know (step 0.12) — without 'order_type' rows this cell skips itself.
import mlflow, pandas as pd
from mlflow.genai.scorers import scorer
if answer_key("order_type") == 0:
    print("No 'order_type' rows in ground_truth — skipping this check. To score your own data, label a sample of orders (step 0.12).")
else:
    truth = spark.sql("""SELECT o.order_id, o.order_note, g.description AS true_type
                         FROM customer_orders o JOIN ground_truth g ON g.event_type = 'order_type' AND g.entity_id = o.order_id""").toPandas()
    order_ds = eval_dataset("order_type_eval", [{"inputs": {"order_id": r.order_id, "order_note": r.order_note}, "expectations": {"order_type": r.true_type}}
                                                for r in truth.itertuples()])
    LABELS = {r.order_id: r.order_type for r in spark.table("order_classifications").select("order_id", "order_type").collect()}

    @mlflow.trace(span_type="CHAT_MODEL")
    def classified(order_id, order_note):
        """Returns the label ai_classify wrote for this order in step 5.1."""
        return {"order_type": LABELS.get(order_id)}
    @scorer
    def order_type_correct(outputs, expectations): return outputs["order_type"] == expectations["order_type"]

    experiment()
    with mlflow.start_run(run_name="5.3 ai_classify order type accuracy") as run:
        res = mlflow.genai.evaluate(data=order_ds, predict_fn=classified, scorers=[order_type_correct])
        truth["predicted"] = truth.order_id.map(LABELS)
        per_type = truth.assign(ok=truth.predicted == truth.true_type).groupby("true_type").agg(orders=("ok", "size"), accuracy_pct=("ok", lambda x: round(100 * x.mean(), 1))).reset_index()
        confusion = pd.crosstab(truth.true_type, truth.predicted).reset_index()
        mlflow.log_metrics({"accuracy_pct": round(100 * (truth.predicted == truth.true_type).mean(), 1), "orders": len(truth)})
        mlflow.log_table(per_type, "accuracy_by_type.json")
        mlflow.log_table(confusion, "confusion_matrix.json")
        show_run(run, "AI Function: order classification accuracy")
    print(f"ai_classify accuracy: {100 * (truth.predicted == truth.true_type).mean():.1f}% on {len(truth)} orders")
    display(per_type)
    display(confusion)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5.4 💬 Ask Genie — orders and promotions
# MAGIC Same insight, no SQL.

# COMMAND ----------

# DBTITLE 1,5.4 💬 Ask Genie
ask("How much of last month's demand was promotion-driven?")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5.5 🛠 Try it yourself
# MAGIC In **step 5.1**, add a seventh label — `'Project / One-Time Build'` — to the `ai_classify` array and re-run steps 5.1 and 5.3. Which orders move into the new label, and what happens to accuracy for the other types? No training data, no retraining — just a new label. Then switch the `llm_endpoint` widget, re-run **S.2** and **step 5.2**, and compare the commentary.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Wrap-up — put it in front of the business

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.1 The Demand Planning Genie agent
# MAGIC The agent you've been asking since step 0.11 now covers every gold and AI Function table:
# MAGIC
# MAGIC **Tables:** `demand_forecast`, `demand_anomalies`, `demand_drivers`, `revenue_drivers`, `reorder_signals`, `reorder_narratives`, `order_classifications`, `demand_commentary`, plus `products`, `locations`, `demand_history`, `inventory_snapshots`, `purchase_orders` and `promotion_calendar`.
# MAGIC
# MAGIC The AI Function results were written to tables **once**; Genie reads those tables and never re-runs a forecast or an LLM call per question.

# COMMAND ----------

# DBTITLE 1,6.1 Sync the Genie agent and ask about the cost of pending reorders
create_or_sync_genie()
ask("What's the total estimated cost of all pending reorders, by urgency?")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.2 The demand planning dashboard — one page
# MAGIC Step 6.2 builds (or updates) a one-page **AI/BI dashboard** on the gold tables, with the Genie agent attached (*Ask Genie* button):
# MAGIC
# MAGIC | View | Chart | Data |
# MAGIC |---|---|---|
# MAGIC | Forecast overview | Line | Weekly actual vs forecast demand by category, with the 90% interval |
# MAGIC | Anomaly timeline | Scatter | Anomalies by date, colored by metric (units / revenue), sized by anomaly score |
# MAGIC | Demand drivers | Horizontal bar | Top 10 contributors to last quarter's change (`ai_top_drivers`) |
# MAGIC | Reorder urgency | Stacked bar | SKU × location count by urgency and location |
# MAGIC | Inventory health | Heatmap | Days of supply by category × location |
# MAGIC | Order mix | Pie | Order classification breakdown (`ai_classify`) |
# MAGIC | Weekly trend | Combo | Weekly demand (bars) + backtest forecast accuracy, weekly MAPE (line) |

# COMMAND ----------

# DBTITLE 1,6.2 Build the one-page demand planning dashboard
DATASETS = {
    "forecast": f"""SELECT CAST(date_trunc('WEEK', d.demand_date) AS DATE) AS week, concat(p.category, ' · actual') AS series, sum(d.units_ordered) AS units
                    FROM {fq('demand_history')} d JOIN {fq('products')} p USING (sku)
                    WHERE d.demand_date >= date_sub(current_date(), 182) AND d.demand_date < CAST(date_trunc('WEEK', current_date()) AS DATE) GROUP BY ALL
                    UNION ALL SELECT CAST(date_trunc('WEEK', f.demand_date) AS DATE), concat(p.category, ' · forecast'), sum(f.units_ordered_forecast)
                    FROM {fq('demand_forecast')} f JOIN {fq('products')} p USING (sku)
                    WHERE f.demand_date >= CAST(date_trunc('WEEK', current_date()) AS DATE) + INTERVAL 7 DAYS
                      AND f.demand_date < CAST(date_trunc('WEEK', (SELECT max(demand_date) FROM {fq('demand_forecast')})) AS DATE) GROUP BY ALL
                    UNION ALL SELECT CAST(date_trunc('WEEK', f.demand_date) AS DATE), 'All · forecast low (90%)', sum(f.units_ordered_lower)
                    FROM {fq('demand_forecast')} f WHERE f.demand_date >= CAST(date_trunc('WEEK', current_date()) AS DATE) + INTERVAL 7 DAYS
                      AND f.demand_date < CAST(date_trunc('WEEK', (SELECT max(demand_date) FROM {fq('demand_forecast')})) AS DATE) GROUP BY ALL
                    UNION ALL SELECT CAST(date_trunc('WEEK', f.demand_date) AS DATE), 'All · forecast high (90%)', sum(f.units_ordered_upper)
                    FROM {fq('demand_forecast')} f WHERE f.demand_date >= CAST(date_trunc('WEEK', current_date()) AS DATE) + INTERVAL 7 DAYS
                      AND f.demand_date < CAST(date_trunc('WEEK', (SELECT max(demand_date) FROM {fq('demand_forecast')})) AS DATE) GROUP BY ALL""",
    "anomalies": f"""SELECT demand_date, 'units ordered' AS metric, anomaly_score, concat(sku, ' @ ', location_id) AS series, units_ordered - expected AS deviation
                     FROM {fq('demand_anomalies')} WHERE is_anomaly
                     UNION ALL SELECT demand_date, 'revenue', anomaly_score, concat(sku, ' @ ', location_id), revenue - expected FROM {fq('revenue_anomalies')} WHERE is_anomaly""",
    "drivers": f"""SELECT array_join(contributor, ' & ') AS contributor, round(change) AS change FROM {fq('demand_drivers')}
                   WHERE NOT array_contains(contributor, 'all') AND support < 0.9 ORDER BY abs(change) DESC LIMIT 10""",
    "urgency": f"SELECT location_name, urgency, count(*) AS skus FROM {fq('reorder_signals')} WHERE urgency <> 'OK' GROUP BY ALL",
    "inventory": f"""SELECT category, location_name, round(avg(days_of_supply), 1) AS days_of_supply FROM {fq('reorder_signals')} GROUP BY ALL""",
    "orders": f"SELECT order_type, count(*) AS orders, sum(order_value) AS order_value FROM {fq('order_classifications')} GROUP BY ALL",
    "weekly": f"""WITH d AS (SELECT CAST(date_trunc('WEEK', demand_date) AS DATE) AS week, sum(units_ordered) AS units FROM {fq('demand_history')}
                            WHERE demand_date >= date_sub(current_date(), 182) AND demand_date < CAST(date_trunc('WEEK', current_date()) AS DATE) GROUP BY ALL),
                  b AS (SELECT CAST(date_trunc('WEEK', b.demand_date) AS DATE) AS week, b.sku, b.location_id, sum(b.units_ordered_forecast) AS fc, sum(h.units_ordered) AS act
                        FROM {fq('forecast_backtest')} b JOIN {fq('demand_history')} h USING (demand_date, sku, location_id) GROUP BY ALL),
                  m AS (SELECT week, round(100 * avg(abs(fc - act) / act), 1) AS weekly_mape_pct FROM b WHERE act > 0 GROUP BY week)
                  SELECT d.week, d.units, m.weekly_mape_pct FROM d LEFT JOIN m USING (week)""",
    "kpis": f"""SELECT (SELECT round(sum(units_ordered_forecast)) FROM {fq('demand_forecast')} WHERE demand_date <= date_add(current_date(), 30)) AS forecast_next_30_days,
                       (SELECT count_if(is_anomaly) FROM {fq('demand_anomalies')} WHERE demand_date >= date_sub(current_date(), 30)) AS anomalies_last_30_days,
                       (SELECT count_if(needs_reorder) FROM {fq('reorder_signals')}) AS skus_to_reorder,
                       (SELECT round(sum(estimated_order_cost)) FROM {fq('reorder_signals')} WHERE needs_reorder) AS reorder_cost_usd""",
}
WIDGETS = [
    text_widget("# Ironridge Supply Co. — demand forecasting & replenishment\nThe next 90 days of demand, what looked abnormal, what drove last quarter's change and what to reorder now. "
                "Built on Databricks AI Functions; every number traces back to its source in Unity Catalog. Use **Ask Genie** for anything else.", 0, 0, 12, 2),
    counter_widget("kpis", "forecast_next_30_days", "Forecast demand, next 30 days (units)", 0, 2, 3),
    counter_widget("kpis", "anomalies_last_30_days", "Demand anomalies, last 30 days", 3, 2, 3),
    counter_widget("kpis", "skus_to_reorder", "SKU × locations to reorder", 6, 2, 3),
    counter_widget("kpis", "reorder_cost_usd", "Estimated reorder cost ($)", 9, 2, 3),
    line_widget("forecast", "week", "units", "series", "Forecast overview — weekly actual vs forecast by category (ai_forecast, 90% interval)", 0, 5, 12, 7),
    scatter_widget("anomalies", "demand_date", "anomaly_score", "metric", "anomaly_score", "Anomaly timeline (ai_detect_anomalies)", 0, 12, 6, 6),
    bar_widget("drivers", "contributor", "change", None, "Demand drivers — last quarter vs the quarter before (ai_top_drivers)", 6, 12, 6, 6, horizontal=True),
    bar_widget("urgency", "location_name", "skus", "urgency", "Reorder urgency by location", 0, 18, 6, 6),
    heatmap_widget("inventory", "location_name", "category", "days_of_supply", "Inventory health — days of supply by category × location", 6, 18, 6, 6),
    pie_widget("orders", "order_type", "order_value", "Order mix (ai_classify), by order value", 0, 24, 5, 6),
    combo_widget("weekly", "week", "units", "weekly_mape_pct", "Weekly demand (bars) and backtest forecast accuracy — weekly MAPE % (line)", 5, 24, 7, 6),
]
DASHBOARD_URL = publish_dashboard(DASHBOARD_NAME, DATASETS, WIDGETS)
displayHTML(button("Open the demand planning dashboard", DASHBOARD_URL) + button("Open the Genie agent", GENIE_URL, "#1B3139"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.3 Lineage — from the order line to the reorder dollar
# MAGIC Unity Catalog records **every** table-to-table hop automatically. Open the cards below → **Lineage**. For example: *`demand_history` + `promotion_calendar` + `external_factors` → `demand_forecast` (`ai_forecast`) → `reorder_signals` (+ `inventory_snapshots`, `purchase_orders`) → `reorder_narratives` (`ai_gen`)*. Step 6.3b reads the same lineage from the `system.access.table_lineage` system table.

# COMMAND ----------

# DBTITLE 1,6.3 Everything you built, in Unity Catalog
show_uc_cards(roles={"ai_forecast", "MLflow", "ai_detect_anomalies", "ai_top_drivers", "ai_classify", "Insight", "ai_gen", "ai_query"},
              title="AI Function and insight tables")

# COMMAND ----------

# DBTITLE 1,6.3b Lineage of the reorder numbers, from the system table
try:
    display(spark.sql(f"""
    SELECT DISTINCT source_table_full_name AS source, target_table_full_name AS target
    FROM system.access.table_lineage
    WHERE target_table_catalog = '{CATALOG}' AND target_table_schema = '{SCHEMA}'
      AND source_table_full_name IS NOT NULL AND source_table_full_name NOT LIKE '__databricks%'
      AND target_table_name IN ('demand_forecast', 'reorder_signals', 'reorder_narratives')
      AND event_date >= current_date() - INTERVAL 2 DAYS
    ORDER BY target, source"""))
except Exception as e:
    print("system.access.table_lineage isn't readable here (ask an admin to grant access to the system schema) — use the Lineage tab on the cards in step 6.3.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.4 The MLflow experiment — the trust layer
# MAGIC One experiment — with its traces stored in **Unity Catalog** — holds the proof behind every number in the dashboard: the **forecast backtest** (WAPE, MAPE, RMSE, bias, interval coverage, vs a seasonal-naive challenger), **anomaly detection** against the planted events, the **reorder signal** distribution and **order classification accuracy**. Open the experiment's **Datasets** tab to see the evaluation datasets, and **Traces** to open any single scored record.

# COMMAND ----------

# DBTITLE 1,6.4 The trust layer — every MLflow run in this notebook
runs = mlflow.search_runs(experiment_ids=[experiment().experiment_id], order_by=["start_time DESC"])
keep = ["wape_pct", "weekly_mape_pct", "bias_pct", "interval_coverage_pct", "units_detection_rate_pct", "units_false_positive_rate_pct",
        "revenue_promotions_flagged_pct", "late_supplier_recall_pct", "pct_needing_reorder", "total_reorder_cost_usd", "accuracy_pct"]
cols = [f"metrics.{k}" for k in keep if f"metrics.{k}" in runs.columns]
display(runs.drop_duplicates("tags.mlflow.runName")[["tags.mlflow.runName"] + cols].rename(columns=lambda c: c.replace("metrics.", "").replace("tags.mlflow.runName", "run")))
displayHTML(button("Open the MLflow experiment", f"{HOST}/ml/experiments/{experiment().experiment_id}{ORG}"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Executive summary

# COMMAND ----------

# DBTITLE 1,7.1 Executive summary — the four planning questions
# MAGIC %sql
# MAGIC SELECT '1 · Forecast' AS area, concat('Forecast demand, next ', forecast_days, ' days (units)') AS metric, format_number(sum(units_ordered_forecast), 0) AS value FROM demand_forecast
# MAGIC UNION ALL SELECT '1 · Forecast', 'Forecast model', any_value(model_version) FROM demand_forecast
# MAGIC UNION ALL SELECT '2 · Anomalies', 'Demand anomalies flagged, last 90 days', CAST(count_if(is_anomaly) AS STRING) FROM demand_anomalies
# MAGIC UNION ALL SELECT '2 · Anomalies', 'SKU x locations with an anomaly', CAST(count(DISTINCT CASE WHEN is_anomaly THEN concat(sku, location_id) END) AS STRING) FROM demand_anomalies
# MAGIC UNION ALL SELECT '3 · Drivers', 'Change in units, last quarter vs the one before', format_number(max(CASE WHEN array_contains(contributor, 'all') THEN change END), 0) FROM demand_drivers
# MAGIC UNION ALL SELECT '3 · Drivers', 'Top driver (ai_top_drivers)', array_join(max_by(contributor, abs(change)), ' & ') FROM demand_drivers WHERE NOT array_contains(contributor, 'all') AND support < 0.9
# MAGIC UNION ALL SELECT '4 · Replenishment', 'SKU x locations to reorder (CRITICAL / HIGH / MEDIUM)',
# MAGIC                  concat(count_if(needs_reorder), ' (', count_if(urgency = 'CRITICAL'), ' / ', count_if(urgency = 'HIGH'), ' / ', count_if(urgency = 'MEDIUM'), ')') FROM reorder_signals
# MAGIC UNION ALL SELECT '4 · Replenishment', 'Estimated cost of pending reorders (USD)', format_number(sum(estimated_order_cost), 0) FROM reorder_signals WHERE needs_reorder
# MAGIC UNION ALL SELECT '4 · Replenishment', 'Supplier with the most SKUs to reorder', max_by(supplier, n) FROM (SELECT supplier, count_if(needs_reorder) AS n FROM reorder_signals GROUP BY supplier)
# MAGIC UNION ALL SELECT '5 · Orders', 'Largest order type by value (ai_classify)', max_by(order_type, v) FROM (SELECT order_type, sum(order_value) AS v FROM order_classifications GROUP BY order_type);

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Your turn — ask anything, then build more
# MAGIC **Ask your own question:** pick one in the **`question`** widget — or type anything in **`custom_question`** — and re-run **step 8.1**. Click **Continue this conversation in Genie** to drill down with follow-ups and charts.

# COMMAND ----------

# DBTITLE 1,8.1 💬 Ask Genie your own question
question = dbutils.widgets.get("custom_question").strip() or dbutils.widgets.get("question")
ask(question)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8.2 🚀 Build more — ideas to take this further
# MAGIC | Idea | How | Effort |
# MAGIC |---|---|---|
# MAGIC | **Predict late POs** | `ai_predict_class` on `purchase_orders` history (supplier, lead time, season, qty) → probability each open PO arrives late; feed it into `days_to_next_receipt` in step 4.1 | 30 min |
# MAGIC | **Cold-start demand for new SKUs** | `ai_predict_value` on product attributes (subcategory, price, supplier) to predict demand for SKUs with little history | 30 min |
# MAGIC | **Match SKUs across ERPs after an acquisition** | `ai_similarity` on product names and descriptions | 30 min |
# MAGIC | **Fill in missing supplier data** | `ai_enrich` for lead times and MOQs from web data | 30 min |
# MAGIC | **Read incoming POs and invoices** | `ai_parse_document` → `ai_extract` (see the *Order, Invoice & Engineering Document Intelligence for Manufacturing* notebook) | 1 hr |
# MAGIC | **What-if on lead times** | A Unity Catalog **SQL table function**, e.g. `reorder_what_if(lead_time_shift_days)`: *"What happens to reorder costs if lead times increase by 5 days?"* — and add it to the Genie agent | 1 hr |
# MAGIC | **An MLflow model for audit / real-time scoring** | Train a gradient-boosted demand model on the features this notebook creates, register it in Unity Catalog with an `@champion` alias, compare it with `ai_forecast` in the step 1.4 experiment, and serve it with **Model Serving** if an order system needs sub-second scoring | 1 day |
# MAGIC | **Schedule it** | A **Lakeflow Job**: forecast → anomalies → reorder signals daily, with `ai_classify` as a native **AI Function task** (*Classification*) for new orders | 1 hr |
# MAGIC | **Share Genie** with the business | Open the Genie agent → **Share** → add your planners, buyers and demand managers | 2 min |
# MAGIC | **Your real data** | Point the views in *Bring your own data* (step 0.12) at your ERP, WMS and promotion data | 1–2 days |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. What you just saw — and where to take it next
# MAGIC
# MAGIC * **Four planning questions, one governed foundation.** Demand, inventory, purchase orders, promotions and external factors — all in Unity Catalog, with lineage from every order line to every reorder dollar.
# MAGIC * **AI Functions did the heavy lifting in SQL.** `ai_forecast` (with future covariates), `ai_detect_anomalies`, `ai_top_drivers`, `ai_classify`, `ai_gen` and `ai_query` — no ML pipelines, feature stores or model endpoints to manage.
# MAGIC * **MLflow shows you can trust the numbers.** A 90-day backtest against a challenger, detection and false-positive rates against planted anomalies, and classification accuracy against the true order types — all in one experiment with traces in Unity Catalog.
# MAGIC * **Genie and a dashboard put it in front of the business.** Planners and buyers ask in plain English; Genie reads the precomputed tables, so answers are fast and consistent.
# MAGIC
# MAGIC **Production path**
# MAGIC 1. **Land real data** — ERP, WMS, purchasing and promotion feeds via Lakeflow Connect / partner connectors into Unity Catalog; swap the views in *Bring your own data* (step 0.12).
# MAGIC 2. **Schedule it** — run this notebook (or its SQL steps) as a daily Lakeflow Job, with `ai_classify` as an AI Function task for new orders.
# MAGIC 3. **Share the Genie agent and the dashboard** with supply chain.
# MAGIC 4. **Graduate where needed** — keep `ai_forecast` as the baseline, and add a registered MLflow model only where audit or real-time scoring requires it.
# MAGIC
# MAGIC **Docs:** [ai_forecast](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast) · [ai_detect_anomalies](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_detect_anomalies) · [ai_top_drivers](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_top_drivers) · [ai_classify](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) · [ai_gen](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_gen) · [ai_query](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_query) · [MLflow GenAI evaluation](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/) · [Genie](https://docs.databricks.com/aws/en/genie/)
