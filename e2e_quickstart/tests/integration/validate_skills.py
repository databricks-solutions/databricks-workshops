"""Skill-level validation of the Genie Code prompts (prompts/missions.md) against a live Launchpad deployment.

  uv run --no-sync python tests/integration/validate_skills.py -p <profile> [--catalog <catalog>]
      [--only sql,p6,p7,p9,p11] [--json /tmp/skills_report.json]

What it does (each step uses the repo's skill text with the values Genie Code gets from Step 0 filled in:
`launchpad.context.find`, then `launchpad.skills.render` for <catalog>, <schema> and {ctx["key"]}):
  sql  every read-only statement (SELECT / WITH) in every launchpad-* skill runs on the Serverless SQL warehouse
  p6   tests the three widget queries P6 asks for and adds that 'Customer health' page through the Lakeview API
       (what Genie Code builds in the dashboard editor), so the M6 checkpoint can be checked
  p7   asks the Genie Agent the P7 question, computes the right answer from gold_sales_lines, applies the skill's
       fix (example SQL + benchmark through launchpad.genie.create_or_update_space) and asks again
  p9   runs the skill's `databricks postgres create-branch` command, applies a DDL + insert on the dev branch,
       proves production is unchanged and registers the branch (mission M9 checkpoint)
  p11  collects the ops-brief numbers with the skill's queries, applies its anomaly rules and writes one
       ops_daily_brief row (source genie_code_chat — the job-task variant needs the Genie Code UI)

This does not drive Genie Code itself (that needs the workspace UI); it proves the skills' commands, SQL and
APIs work as written, which is what Genie Code executes.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from launchpad import api, context, genie, lakebase, naming, skills  # noqa: E402
from launchpad import state as st  # noqa: E402

SKILLS_DIR = ROOT / ".agents" / "skills"
P7_QUESTION = "Which product categories have the highest return rate over the last 90 days?"
READ_ONLY = re.compile(r"^\s*(SELECT|WITH|DESCRIBE|SHOW)\b", re.I)


def rendered_skills(values: dict) -> dict[str, str]:
    """values = launchpad.context.find(w): what Step 0 prints."""
    return {d.name: skills.render((d / "SKILL.md").read_text(), values)
            for d in sorted(SKILLS_DIR.iterdir()) if d.name.startswith("launchpad-") and (d / "SKILL.md").exists()}


def sql_blocks(text: str) -> list[str]:
    return re.findall(r"```sql\n(.*?)```", text, re.S)


def statements(block: str) -> list[str]:
    body = "\n".join(line for line in block.splitlines() if not line.strip().startswith("--"))
    return [s.strip() for s in body.split(";") if s.strip()]


def is_template(stmt: str) -> bool:
    return bool(re.search(r"<[a-z_ -]+>|\.\.\.|…", stmt))


# --------------------------------------------------------------------------------------------- sql sweep
def check_sql(w, s, values, report):
    wh = s["resources"]["sql_warehouse_id"]
    for name, text in rendered_skills(values).items():
        left = re.findall(r"\{\{LP_[A-Z_]+\}\}|<catalog>|<schema>|\{ctx\[[^]]+\]\}", text)
        if left:
            report.append({"check": "placeholders", "skill": name, "ok": False, "detail": f"unrendered {sorted(set(left))}"})
        for block in sql_blocks(text):
            for stmt in statements(block):
                if not READ_ONLY.match(stmt) or is_template(stmt):
                    continue
                t0 = time.time()
                r = api.run_sql(w, wh, stmt, raise_on_error=False)
                entry = {"check": "sql", "skill": name, "ok": r.ok, "ms": round((time.time() - t0) * 1000),
                         "sql": " ".join(stmt.split())[:160]}
                if r.ok:
                    entry["rows"] = len(r.rows)
                    entry["first_row"] = r.rows[0] if r.rows else None
                else:
                    entry["detail"] = (r.error or "")[:300]
                    # tables created later by a mission are expected to be missing on a fresh deployment
                    entry["expected_missing"] = "TABLE_OR_VIEW_NOT_FOUND" in (r.error or "") and any(
                        t in stmt for t in ("gold_customer_cohorts", "fit_runs", "fit_recommendations"))
                report.append(entry)
                print(("  ok  " if r.ok else ("  --  " if entry.get("expected_missing") else "  !!  ")) +
                      f"{name}: {entry['sql'][:100]}" + (f"  -> {entry.get('rows')} row(s)" if r.ok else f"  -> {entry['detail'][:140]}"))


# --------------------------------------------------------------------------------------------- P7 Genie
def ask_genie(w, space_id: str, question: str) -> dict:
    base = f"/api/2.0/genie/spaces/{space_id}"
    d = api.call(w, "POST", f"{base}/start-conversation", body={"content": question})
    cid = d.get("conversation_id") or (d.get("conversation") or {}).get("id")
    mid = d.get("message_id") or (d.get("message") or {}).get("id")
    msg: dict = {}
    for _ in range(90):
        msg = api.call(w, "GET", f"{base}/conversations/{cid}/messages/{mid}")
        if msg.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED"):
            break
        time.sleep(2)
    out = {"status": msg.get("status"), "sql": None, "rows": [], "columns": [], "conversation_id": cid}
    for att in msg.get("attachments") or []:
        if att.get("query"):
            out["sql"] = att["query"].get("query")
            r = api.call(w, "GET", f"{base}/conversations/{cid}/messages/{mid}/attachments/{att['attachment_id']}/query-result")
            sr = r.get("statement_response") or {}
            out["columns"] = [c["name"] for c in ((sr.get("manifest") or {}).get("schema") or {}).get("columns", [])]
            out["rows"] = (sr.get("result") or {}).get("data_array") or []
    return out


def top_categories(rows, columns) -> list[str]:
    if not rows:
        return []
    ci = next((i for i, c in enumerate(columns) if "categ" in c.lower()), 0)
    return [str(r[ci]) for r in rows[:3]]


def check_p7(w, s, values, report):
    sid = s["resources"]["genie_space_id"]
    cat, sch = s["catalog"], s["schema"]
    wh = s["resources"]["sql_warehouse_id"]
    truth_sql = (f"SELECT category, ROUND(100 * SUM(CASE WHEN status = 'returned' THEN quantity ELSE 0 END) / "
                 f"NULLIF(SUM(quantity), 0), 2) AS return_rate_pct FROM {cat}.{sch}.gold_sales_lines "
                 f"WHERE order_date > date_sub((SELECT max(order_date) FROM {cat}.{sch}.gold_daily_sales), 90) "
                 f"GROUP BY category ORDER BY return_rate_pct DESC")
    truth = api.run_sql(w, wh, truth_sql)
    assert truth.ok, truth.error
    want = [r[0] for r in truth.rows[:3]]
    truth_rate = {r[0]: float(r[1]) for r in truth.rows}
    before = ask_genie(w, sid, P7_QUESTION)
    got_before = top_categories(before["rows"], before["columns"])
    print(f"  truth top-3: {want}\n  Genie before: {before['status']} top-3 {got_before}\n    sql: {(before['sql'] or '')[:300]}")
    # the skill's fix: example SQL + benchmark for this question, applied with create_or_update_space
    d = json.loads((ROOT / "src" / "genie" / "lakeshore_analyst.json").read_text())
    tmpl = truth_sql.replace(f"{cat}.{sch}.", "{catalog}.{schema}.")
    if not any(x["identifier"].endswith(".gold_sales_lines") for x in d["tables"]):   # the skill's step 3a
        d["tables"].append({"identifier": "{catalog}.{schema}.gold_sales_lines",
                            "description": "Order lines (non-cancelled orders) with status; use for exact return rates."})
    if not any(e["question"] == P7_QUESTION for e in d["example_sqls"]):
        d["example_sqls"].append({"question": P7_QUESTION, "sql": tmpl})
    if not any(b["question"] == P7_QUESTION for b in d.get("benchmarks", [])):
        d.setdefault("benchmarks", []).append({"question": P7_QUESTION, "sql": tmpl})
    # exactly the call the skill shows (no title: the space keeps its current one)
    genie.create_or_update_space(w, definition=d, catalog=cat, schema=sch, warehouse_id=wh, parent_path="", space_id=sid)
    after = ask_genie(w, sid, P7_QUESTION)
    got_after = top_categories(after["rows"], after["columns"])
    print(f"  Genie after:  {after['status']} top-3 {got_after}\n    sql: {(after['sql'] or '')[:300]}")
    space = api.get_or_none(w, f"/api/2.0/genie/spaces/{sid}", {"include_serialized_space": "true"}) or {}
    ser = json.loads(space.get("serialized_space") or "{}")
    has_bench = any(P7_QUESTION in json.dumps(q) for q in (ser.get("benchmarks") or {}).get("questions", []))
    # correct = the exact line-level rates (from gold_sales_lines), not an estimate: compare each returned rate
    def rates(res):
        cols = [c.lower() for c in res["columns"]]
        ci = next((i for i, c in enumerate(cols) if "categ" in c), 0)
        ri = next((i for i, c in enumerate(cols) if "rate" in c or "pct" in c), len(cols) - 1)
        out = {}
        for row in res["rows"]:
            try:
                v = float(row[ri])
            except (TypeError, ValueError):
                continue
            out[row[ci]] = v * 100 if v < 1 else v
        return out
    got = rates(after)
    exact = bool(got) and all(abs(v - truth_rate.get(k, -99)) <= 0.051 for k, v in got.items())
    uses_lines = "gold_sales_lines" in (after["sql"] or "")
    print(f"  after: uses gold_sales_lines={uses_lines}, rates match truth={exact} ({got})")
    # (no ranking comparison: synthetic categories can tie to two decimals — the per-category rate match is stricter)
    report.append({"check": "p7", "ok": exact and uses_lines and has_bench,
                   "truth": want, "before": got_before, "after": got_after, "benchmark_saved": has_bench,
                   "uses_gold_sales_lines": uses_lines, "rates_exact": exact, "sql_after": after["sql"]})


# --------------------------------------------------------------------------------------------- P6 dashboard page
def _widget(name, dataset, fields, spec, pos):
    return {"widget": {"name": name, "queries": [{"name": "main_query", "query": {
        "datasetName": dataset, "fields": [{"name": n, "expression": e} for n, e in fields],
        "disaggregated": spec["widgetType"] == "counter"}}], "spec": spec}, "position": pos}


def check_p6(w, s, values, report):
    """What P6 asks Genie Code (in the dashboard editor) to add: a 'Customer health' page with a counter, a bar and a
    line chart — built here through the Lakeview API to prove the queries work and the M6 checkpoint sees it."""
    cat, sch, wh = s["catalog"], s["schema"], s["resources"]["sql_warehouse_id"]
    did = s["resources"]["dashboards"]["executive"]
    queries = {
        "p6_high_risk": f"SELECT count(*) AS high_risk_customers FROM {cat}.{sch}.gold_customer_360 WHERE churn_risk = 'high'",
        "p6_risk_region": f"SELECT region, count(*) AS customers FROM {cat}.{sch}.gold_customer_360 WHERE churn_risk = 'high' GROUP BY region",
        "p6_weekly_revenue": (f"SELECT CAST(date_trunc('WEEK', `Order Date`) AS DATE) AS week, `Channel` AS channel, "
                              f"MEASURE(`Revenue`) AS revenue FROM {cat}.{sch}.mv_lakeshore_sales GROUP BY ALL"),
    }
    for name, q in queries.items():
        r = api.run_sql(w, wh, q)
        print(f"  {name}: {len(r.rows)} row(s), first {r.rows[0] if r.rows else None}")
    d = api.call(w, "GET", f"/api/2.0/lakeview/dashboards/{did}")
    ser = json.loads(d["serialized_dashboard"])
    before = len(ser["pages"])
    if not any(p.get("displayName") == "Customer health" for p in ser["pages"]):
        ser["datasets"] += [{"name": n, "displayName": n, "queryLines": [q]} for n, q in queries.items()]
        ser["pages"].append({"name": "customer-health", "displayName": "Customer health", "layout": [
            _widget("p6-counter", "p6_high_risk", [("high_risk_customers", "`high_risk_customers`")],
                    {"version": 2, "widgetType": "counter", "encodings": {"value": {"fieldName": "high_risk_customers",
                     "displayName": "High churn-risk customers"}}, "frame": {"showTitle": True, "title": "High churn-risk customers"}},
                    {"x": 0, "y": 0, "width": 2, "height": 3}),
            _widget("p6-bar", "p6_risk_region", [("region", "`region`"), ("sum(customers)", "SUM(`customers`)")],
                    {"version": 3, "widgetType": "bar", "encodings": {
                        "x": {"fieldName": "region", "scale": {"type": "categorical"}, "displayName": "Region"},
                        "y": {"fieldName": "sum(customers)", "scale": {"type": "quantitative"}, "displayName": "Customers"}},
                     "frame": {"showTitle": True, "title": "High churn-risk customers by region"}},
                    {"x": 2, "y": 0, "width": 4, "height": 6}),
            _widget("p6-line", "p6_weekly_revenue", [("week", "`week`"), ("channel", "`channel`"), ("sum(revenue)", "SUM(`revenue`)")],
                    {"version": 3, "widgetType": "line", "encodings": {
                        "x": {"fieldName": "week", "scale": {"type": "temporal"}, "displayName": "Week"},
                        "y": {"fieldName": "sum(revenue)", "scale": {"type": "quantitative"}, "displayName": "Net revenue (USD)"},
                        "color": {"fieldName": "channel", "scale": {"type": "categorical"}, "displayName": "Channel"}},
                     "frame": {"showTitle": True, "title": "Weekly net revenue by channel"}},
                    {"x": 0, "y": 6, "width": 6, "height": 6}),
        ]})
        api.call(w, "PATCH", f"/api/2.0/lakeview/dashboards/{did}", body={"serialized_dashboard": json.dumps(ser)})
        api.call(w, "POST", f"/api/2.0/lakeview/dashboards/{did}/published", body={"embed_credentials": True, "warehouse_id": wh})
    after = len(json.loads(api.call(w, "GET", f"/api/2.0/lakeview/dashboards/{did}")["serialized_dashboard"])["pages"])
    print(f"  executive dashboard pages {before} -> {after}")
    report.append({"check": "p6", "ok": after > before or any(p.get("displayName") == "Customer health" for p in ser["pages"]),
                   "pages": [before, after]})


# --------------------------------------------------------------------------------------------- P9 Lakebase
def _run_skill_cli(cmd: str, profile: str) -> dict:
    args = shlex.split(cmd) + ["-p", profile, "-o", "json"]
    p = subprocess.run(args, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[:80]}… failed: {p.stderr.strip()[:500]}")
    return json.loads(p.stdout or "{}")


def check_p9(w, s, values, report, profile):
    proj = s["resources"]["lakebase"]["project"]
    text = rendered_skills(values)["launchpad-lakebase"]
    cmd = re.search(r"`(databricks postgres create-branch [^`]+)`", text).group(1)
    branch = f"projects/{proj}/branches/dev"
    if api.get_or_none(w, f"/api/2.0/postgres/{branch}") is None:
        print(f"  running the skill's command: {cmd[:120]}…")
        _run_skill_cli(cmd, profile)
    # the branch brings its own read-write endpoint; find it rather than assume its id
    eps, rw = [], []
    for _ in range(60):
        eps = (api.get_or_none(w, f"/api/2.0/postgres/{branch}/endpoints") or {}).get("endpoints", [])
        rw = [e for e in eps if "READ_WRITE" in json.dumps([e.get("spec"), e.get("status")])]
        if rw and ((rw[0].get("status") or {}).get("hosts") or {}).get("host"):
            break
        time.sleep(10)
    print(f"  endpoints on dev: {[e['name'].rsplit('/', 1)[-1] for e in eps]}")
    ep_id = rw[0]["name"].rsplit("/", 1)[-1]
    prod = lakebase.connect(w, proj)
    dev = lakebase.connect(w, proj, branch="dev", endpoint=ep_id)
    cols_sql = ("SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' "
                "AND table_name = 'app_orders' ORDER BY ordinal_position")
    with prod, dev, prod.cursor() as pc, dev.cursor() as dc:
        pc.execute("SELECT count(*) FROM app_orders")
        prod_before = pc.fetchone()[0]
        dc.execute("ALTER TABLE app_orders ADD COLUMN IF NOT EXISTS promo_code TEXT")
        dc.execute("INSERT INTO app_orders (order_id, customer_id, product_id, store_id, quantity, amount, status, promo_code) "
                   "VALUES (%s, 'C-TEST', 'P-TEST', 'S000', 1, 9.99, 'placed', 'LAUNCHPAD10')", (str(uuid.uuid4()),))
        dc.execute("SELECT count(*), count(promo_code) FROM app_orders")
        dev_count, dev_promo = dc.fetchone()
        pc.execute("SELECT count(*) FROM app_orders")
        prod_after = pc.fetchone()[0]
        pc.execute(cols_sql)
        prod_cols = [r[0] for r in pc.fetchall()]
        dc.execute(cols_sql)
        dev_cols = [r[0] for r in dc.fetchall()]
    st.register(w, s["catalog"], s["schema"], "lakebase_branch", branch, "dev", "genie-code")
    ok = "promo_code" in dev_cols and "promo_code" not in prod_cols and prod_after == prod_before and dev_promo >= 1
    print(f"  production rows {prod_before}->{prod_after} cols {prod_cols}\n  dev rows {dev_count} (promo {dev_promo}) cols {dev_cols}")
    report.append({"check": "p9", "ok": ok, "endpoint_id": ep_id, "prod_rows": [prod_before, prod_after],
                   "dev_rows": dev_count, "prod_has_promo": "promo_code" in prod_cols, "dev_has_promo": "promo_code" in dev_cols})


# --------------------------------------------------------------------------------------------- P11 ops brief
def check_p11(w, s, values, report):
    wh = s["resources"]["sql_warehouse_id"]
    text = rendered_skills(values)["launchpad-ops-brief"]
    q = [stmt for b in sql_blocks(text) for stmt in statements(b) if READ_ONLY.match(stmt)]
    res = []
    for stmt in q[:4]:
        r = api.run_sql(w, wh, stmt)
        assert r.ok, f"{stmt[:80]}: {r.error}"
        res.append(r.rows[0] if r.rows else [])
    (revenue, orders, rev7), (pstatus, dq, silver_rows), (neg, topcat), (spend,) = res
    revenue, rev7 = float(revenue or 0), float(rev7 or 0)
    change = (revenue - rev7) / rev7 if rev7 else 0.0
    anomalies = []
    if change <= -0.2 or change >= 0.3:
        anomalies.append(f"revenue {change:+.0%} vs 7-day avg")
    if pstatus != "COMPLETED":
        anomalies.append(f"pipeline {pstatus}")
    dq, silver_rows = int(dq or 0), int(silver_rows or 0)
    if dq > 0.01 * (dq + silver_rows):
        anomalies.append(f"{dq} rows dropped by expectations ({dq / (dq + silver_rows):.1%})")
    cat, sch, budget = s["catalog"], s["schema"], float(s["config"]["budget_usd"])
    headline = f"Revenue ${revenue:,.0f} ({change:+.1%} vs 7-day avg); pipeline {pstatus}; {neg or 0} negative tickets"
    md = (f"**{headline}**\\n- Revenue ${revenue:,.0f} on {orders} orders (7-day avg ${rev7:,.0f})\\n"
          f"- Pipeline {pstatus}, {dq} rows dropped\\n- Support: {neg} negative tickets, top {topcat}\\n"
          f"- Spend to date ${float(spend or 0):,.2f} of ${budget:,.0f}\\n- Anomalies: {', '.join(anomalies) or 'none'}")
    esc = lambda x: str(x).replace("'", "''")  # noqa: E731
    stmts = [f"DELETE FROM {cat}.{sch}.ops_daily_brief WHERE brief_date = date_sub(current_date(), 1) AND source = 'genie_code_chat'",
             f"INSERT INTO {cat}.{sch}.ops_daily_brief SELECT date_sub(current_date(), 1), current_timestamp(), 'genie_code_chat', "
             f"'{esc(headline)}', '{esc(pstatus)}', {revenue}, {rev7}, {round(change * 100, 1)}, {int(orders or 0)}, "
             f"{int(dq or 0)}, {int(neg or 0)}, {float(spend or 0)}, {budget}, '{esc(', '.join(anomalies) or 'none')}', '{esc(md)}'"]
    for stmt in stmts:
        r = api.run_sql(w, wh, stmt)
        assert r.ok, r.error
    r = api.run_sql(w, wh, f"SELECT count(*) FROM {cat}.{sch}.ops_daily_brief WHERE source = 'genie_code_chat'")
    print(f"  {headline}\n  anomalies: {anomalies or 'none'}; rows from chat: {r.rows[0][0]}")
    report.append({"check": "p11", "ok": int(r.rows[0][0]) >= 1, "headline": headline, "anomalies": anomalies})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--profile", required=True)
    ap.add_argument("--catalog", help="optional: fail if the deployment found is in another catalog")
    ap.add_argument("--schema", default=naming.DEFAULT_SCHEMA)
    ap.add_argument("--only", default="sql,p6,p7,p9,p11")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    w = api.client(a.profile)
    values = context.find(w)          # exactly what a skill's Step 0 gives Genie Code
    if not values["deployed"]:
        sys.exit(context.NOT_DEPLOYED)
    if a.catalog and a.catalog != values["catalog"]:
        sys.exit(f"the deployment is in catalog {values['catalog']}, not {a.catalog}")
    s = st.load(w, values["catalog"], values["schema"])
    report: list[dict] = []
    for step in a.only.split(","):
        print(f"== {step}")
        try:
            {"sql": lambda: check_sql(w, s, values, report),
             "p6": lambda: check_p6(w, s, values, report),
             "p7": lambda: check_p7(w, s, values, report),
             "p9": lambda: check_p9(w, s, values, report, a.profile),
             "p11": lambda: check_p11(w, s, values, report)}[step]()
        except Exception as exc:  # report and keep going
            print(f"  !! {step} failed: {exc}")
            report.append({"check": step, "ok": False, "detail": str(exc)[:500]})
    bad = [r for r in report if not r["ok"] and not r.get("expected_missing")]
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    print(f"\n{len(report) - len(bad)}/{len(report)} checks passed" + (f"; FAILED: {[r.get('check') + ':' + str(r.get('skill', '')) for r in bad]}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
