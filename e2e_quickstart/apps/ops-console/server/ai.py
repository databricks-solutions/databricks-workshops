"""Ask AI: (A) FMAPI assistant with one read-only `run_sql` tool on Lakehouse//RT, (B) Genie Conversation API."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

from . import mock
from .config import settings
from .dbx import DbxError, api, auth_headers, host, workspace_id
from .sqlwh import SqlError, execute
from .tasks import Task

log = logging.getLogger("launchpad.ai")

MAX_ROWS = 200
SQL_TIMEOUT_S = 30
MAX_TOOL_ROUNDS = 5

# =============================================================================================================
# SQL guard: read-only SELECT/WITH over <catalog>.<schema> only
# =============================================================================================================
_DENY_WORDS = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|grant|revoke|truncate|copy|optimize|vacuum|call|refresh|"
    r"msck|restore|clone|undrop|comment|repair|deny)\b", re.IGNORECASE)
_DENY_FUNCS = re.compile(
    r"\b(read_files|read_kafka|read_kinesis|read_pubsub|read_pulsar|read_statestore|read_state_metadata|"
    r"ai_[a-z_]+|http_request|secret|list_secrets|java_method|reflect|try_reflect|vector_search|cloud_files_state|"
    r"event_log|identifier|url_fetch|remote_query)\s*\(", re.IGNORECASE)
_STRINGS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_IDENT = r"(?:`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)"
_DOTTED = re.compile(rf"{_IDENT}(?:\s*\.\s*{_IDENT})+")
_FROM_JOIN = re.compile(rf"\b(?:from|join)\s+({_IDENT}(?:\s*\.\s*{_IDENT})*)", re.IGNORECASE)
_TRAILING_LIMIT = re.compile(r"\blimit\s+(\d+)(\s+offset\s+\d+)?\s*$", re.IGNORECASE)
_FROM_FUNCS = re.compile(r"\b(?:extract|trim|substring|substr|overlay|position)\s*\([^()]*\)", re.IGNORECASE)


class SqlRejected(ValueError):
    pass


def _parts(name: str) -> list[str]:
    return [p.strip().strip("`").lower() for p in name.split(".")]


def guard_sql(sql: str, catalog: str, schema: str) -> str:
    """Validate an LLM-written statement; return the statement to run (LIMIT ≤ 200 enforced)."""
    if not sql or not sql.strip():
        raise SqlRejected("empty statement")
    stripped = _COMMENTS.sub(" ", sql).strip()
    while stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    scan = _STRINGS.sub("''", stripped)
    if ";" in scan:
        raise SqlRejected("only one statement is allowed")
    if not re.match(r"^\s*\(?\s*(select|with)\b", scan, re.IGNORECASE):
        raise SqlRejected("only SELECT / WITH queries are allowed")
    m = _DENY_WORDS.search(scan)
    if m:
        raise SqlRejected(f"keyword '{m.group(1).upper()}' is not allowed (read-only)")
    m = _DENY_FUNCS.search(scan)
    if m:
        raise SqlRejected(f"function '{m.group(1)}' is not allowed")
    cat, sch = catalog.lower(), schema.lower()
    for dotted in _DOTTED.findall(scan):
        p = _parts(dotted)
        # 3+ part names must live in <catalog>.<schema> (or be <schema>.<table>.<column>)
        if len(p) >= 3 and not ((p[0] == cat and p[1] == sch) or p[0] == sch):
            raise SqlRejected(f"'{dotted}' is outside {catalog}.{schema}")
    # EXTRACT(x FROM col), TRIM(BOTH ' ' FROM col), SUBSTRING(s FROM 1) use FROM without a table
    from_scan = _FROM_FUNCS.sub(" fn() ", scan)
    for ref in _FROM_JOIN.findall(from_scan):
        p = _parts(ref)
        if len(p) == 2 and p[0] != sch:
            raise SqlRejected(f"'{ref}' is outside {catalog}.{schema}")
        if p and p[0] in ("system", "information_schema"):
            raise SqlRejected(f"'{ref}' is not allowed")
    lm = _TRAILING_LIMIT.search(stripped)
    if lm:
        if int(lm.group(1)) > MAX_ROWS:
            stripped = stripped[: lm.start()] + f"LIMIT {MAX_ROWS}" + (lm.group(2) or "")
    else:
        stripped = f"{stripped}\nLIMIT {MAX_ROWS}"
    return stripped


# =============================================================================================================
# Schema context for the system prompt (UC metadata API: no warehouse needed)
# =============================================================================================================
STATIC_SCHEMA = {
    "gold_sales_lines": "order_id, line_no, order_date, order_month, channel, region, segment, loyalty_tier, category, "
                        "subcategory, brand, product_id, product_name, store_id, store_name, quantity, net_amount, "
                        "cost_amount, status",
    "gold_daily_sales": "order_date, channel, region, category, orders, units, net_revenue, cogs, gross_margin",
    "gold_customer_360": "customer_id, full_name, email_masked, city, state, region, segment, loyalty_tier, "
                         "signup_date, orders_count, lifetime_value, avg_order_value, first_order_date, "
                         "last_order_date, days_since_last_order, returns_count, tickets_count, negative_tickets_90d, "
                         "last_ticket_sentiment, sessions_30d, favorite_category, churn_risk, refreshed_at",
    "gold_product_performance": "product_id, product_name, category, brand, unit_price, units_30d, revenue_30d, "
                                "views_30d, add_to_cart_30d, purchases_30d, view_to_purchase_rate, return_rate_90d",
    "gold_funnel_daily": "event_date, channel, device, sessions, product_views, add_to_carts, checkouts, purchases, "
                         "cart_rate, checkout_rate, purchase_rate",
    "gold_ticket_insights": "created_date, ai_category, ai_sentiment, channel, priority, tickets, "
                            "label_category_match_rate",
    "gold_store_daily": "order_date, store_id, store_name, store_type, region, orders, net_revenue",
}
_schema_cache: tuple[float, dict] | None = None


def schema_context() -> dict[str, str]:
    global _schema_cache
    s = settings()
    if _schema_cache and time.time() - _schema_cache[0] < 3600:
        return _schema_cache[1]
    tables: dict[str, str] = {}
    if not s.mock and s.has_schema:
        try:
            d = api("GET", "/api/2.1/unity-catalog/tables",
                    params={"catalog_name": s.catalog, "schema_name": s.schema, "omit_properties": "true",
                            "max_results": 200}, timeout=20)
            for t in d.get("tables", []) or []:
                name = t.get("name", "")
                if not name.startswith("gold_"):
                    continue
                cols = ", ".join(f"{c.get('name')} {str(c.get('type_text') or '').lower()}".strip()
                                 for c in (t.get("columns") or []))
                if cols:
                    tables[name] = cols
        except DbxError as exc:
            log.info("UC table listing unavailable, using static schema: %s", exc)
    if not tables:
        tables = dict(STATIC_SCHEMA)
    _schema_cache = (time.time(), tables)
    return tables


def system_prompt() -> str:
    s = settings()
    lines = "\n".join(f"- {s.catalog}.{s.schema}.{t}({cols})" for t, cols in sorted(schema_context().items()))
    return (
        "You are the data assistant inside the Lakeshore Outfitters Launchpad Ops Console. Lakeshore Outfitters is a "
        "fictional omni-channel outdoor & lifestyle retailer (web, app and 60 stores). Answer business questions with "
        "the `run_sql` tool, which runs Databricks SQL (Spark SQL dialect) on a Lakehouse//RT warehouse.\n\n"
        f"Tables (catalog `{s.catalog}`, schema `{s.schema}`; unqualified names resolve there):\n{lines}\n\n"
        "Rules:\n"
        "- One read-only SELECT or WITH statement per call; only the tables above; results are capped at 200 rows, "
        "so aggregate.\n"
        "- The data is synthetic with ~90 days of history. 'Recent' means relative to MAX(order_date) / "
        "MAX(event_date) in the data, not necessarily today's date.\n"
        "- If a query fails, read the error, fix the SQL and retry (at most a few times).\n"
        "- Final answer: concise (2-6 sentences or a small markdown table), numbers with units and the time window. "
        "Don't paste the SQL in the answer; the UI shows it."
    )


RUN_SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": "Run ONE read-only Databricks SQL SELECT/WITH query on the Lakeshore Outfitters gold tables "
                       "and return up to 200 rows as JSON.",
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SELECT or WITH statement."}},
            "required": ["sql"],
        },
    },
}

# =============================================================================================================
# LLM routing: Unity Gateway (UC model services) → serving endpoints (OpenAI-compatible)
# =============================================================================================================
_route_ok: tuple[float, str] | None = None


class LlmError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_other_route: bool = False):
        super().__init__(message)
        self.status = status
        self.retry_other_route = retry_other_route


def gateway_model(name: str) -> str:
    if name.startswith("system.ai."):
        return name
    base = name[len("databricks-"):] if name.startswith("databricks-") else name
    return f"system.ai.{base}"


def serving_model(name: str) -> str:
    if name.startswith("system.ai."):
        return "databricks-" + name[len("system.ai."):]
    return name


def _gateway_url() -> str:
    h = host()
    domain = "azuredatabricks.net" if h.endswith(".azuredatabricks.net") else (
        "gcp.databricks.com" if ".gcp.databricks.com" in h else "cloud.databricks.com")
    return f"https://{workspace_id()}.ai-gateway.{domain}/mlflow/v1/chat/completions"


def _post_chat(route: str, model: str, payload: dict, timeout: float) -> dict:
    if route == "gateway":
        url, body = _gateway_url(), {**payload, "model": gateway_model(model)}
    else:
        url, body = f"{host()}/serving-endpoints/chat/completions", {**payload, "model": serving_model(model)}
    try:
        resp = httpx.post(url, headers=auth_headers(), json=body, timeout=timeout)
    except httpx.TransportError as exc:
        raise LlmError(f"{route}: {exc}", retry_other_route=True) from exc
    if resp.status_code >= 400:
        retry = resp.status_code in (401, 403, 404) or (route == "gateway" and resp.status_code >= 500)
        raise LlmError(f"{route} HTTP {resp.status_code}: {resp.text[:400]}", status=resp.status_code,
                       retry_other_route=retry)
    return resp.json()


def chat(messages: list[dict], model: str, tools: list | None = None, max_tokens: int = 1500,
         timeout: float = 90) -> tuple[dict, str]:
    global _route_ok
    s = settings()
    # No temperature: Claude 5.5 models reject it ("does not support the temperature parameter").
    payload: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if s.llm_route in ("gateway", "serving"):
        routes = [s.llm_route]
    elif _route_ok and time.time() - _route_ok[0] < 1800:
        routes = [_route_ok[1], "serving" if _route_ok[1] == "gateway" else "gateway"]
    else:
        routes = ["gateway", "serving"]
    last: Exception | None = None
    for route in routes:
        try:
            out = _post_chat(route, model, payload, timeout)
            _route_ok = (time.time(), route)
            return out, route
        except LlmError as exc:
            last = exc
            log.info("LLM route %s failed: %s", route, exc)
            if not exc.retry_other_route:
                break
    raise last or LlmError("no LLM route available")


def _tool_run_sql(sql: str, step: dict) -> dict:
    s = settings()
    try:
        safe = guard_sql(sql, s.catalog or "", s.schema)
    except SqlRejected as exc:
        step.update(status="rejected", error=str(exc))
        return {"error": f"rejected: {exc}"}
    step["sql"] = safe
    if not s.rt_warehouse_id:
        step.update(status="error", error="no Lakehouse//RT warehouse configured")
        return {"error": "no warehouse configured"}
    try:
        res = execute(s.rt_warehouse_id, safe, catalog=s.catalog, schema=s.schema, timeout_s=SQL_TIMEOUT_S,
                      row_limit=MAX_ROWS)
    except SqlError as exc:
        msg = "timed out after 30s" if exc.code == "TIMEOUT" else str(exc)[:600]
        step.update(status="error", error=msg)
        return {"error": msg}
    rows = res.rows[:MAX_ROWS]
    step.update(status="ok", columns=res.columns, rows=rows[:50], row_count=len(rows), sql_ms=round(res.elapsed_ms))
    payload = {"columns": res.columns, "rows": rows[:60], "row_count": len(rows)}
    text = json.dumps(payload, default=str)
    if len(text) > 12000:
        payload = {"columns": res.columns, "rows": rows[:15], "row_count": len(rows), "note": "truncated"}
    return payload


def run_assistant(task: Task, history: list[dict], question: str) -> dict:
    s = settings()
    if s.mock:
        return mock.assistant_answer(task, question)
    t0 = time.perf_counter()
    msgs: list[dict] = [{"role": "system", "content": system_prompt()}]
    for m in history[-10:]:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip():
            msgs.append({"role": m["role"], "content": m["content"][:4000]})
    msgs.append({"role": "user", "content": question[:4000]})
    steps: list[dict] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    llm_ms = 0.0
    route = None
    answer = ""
    task.update(phase="thinking", steps=steps)
    for _round in range(MAX_TOOL_ROUNDS + 1):
        tools = [RUN_SQL_TOOL] if _round < MAX_TOOL_ROUNDS else None
        t1 = time.perf_counter()
        resp, route = chat(msgs, s.chat_model, tools=tools)
        llm_ms += (time.perf_counter() - t1) * 1000
        u = resp.get("usage") or {}
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            answer = msg.get("content") or ""
            if isinstance(answer, list):  # content blocks
                answer = "".join(b.get("text", "") for b in answer if isinstance(b, dict))
            break
        msgs.append({"role": "assistant", "content": msg.get("content") or None, "tool_calls": calls})
        for call in calls:
            fn = (call.get("function") or {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            step = {"tool": fn.get("name"), "sql": args.get("sql"), "status": "running"}
            steps.append(step)
            task.update(phase="running_sql", steps=steps)
            if fn.get("name") != "run_sql":
                result = {"error": "unknown tool"}
                step.update(status="error", error="unknown tool")
            else:
                result = _tool_run_sql(str(args.get("sql") or ""), step)
            msgs.append({"role": "tool", "tool_call_id": call.get("id"), "content": json.dumps(result, default=str)})
            task.update(phase="thinking", steps=steps)
    sql_ms = sum(st.get("sql_ms", 0) for st in steps)
    return {
        "answer": answer or "(no answer)",
        "steps": steps,
        "model": s.chat_model,
        "route": route,
        "usage": {**usage, "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"]},
        "latency_ms": {"total": round((time.perf_counter() - t0) * 1000), "llm": round(llm_ms), "sql": round(sql_ms)},
    }


# =============================================================================================================
# Genie Conversation API
# =============================================================================================================
_TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED")


def run_genie(task: Task, space_id: str, question: str, conversation_id: str | None) -> dict:
    s = settings()
    if s.mock:
        return mock.genie_answer(task, question)
    t0 = time.perf_counter()
    base = f"/api/2.0/genie/spaces/{space_id}"
    if conversation_id:
        d = api("POST", f"{base}/conversations/{conversation_id}/messages", body={"content": question}, timeout=30)
        message_id = d.get("message_id") or d.get("id")
    else:
        d = api("POST", f"{base}/start-conversation", body={"content": question}, timeout=30)
        conversation_id = d.get("conversation_id") or (d.get("conversation") or {}).get("id")
        message_id = d.get("message_id") or (d.get("message") or {}).get("id")
    task.update(phase="SUBMITTED", conversation_id=conversation_id)
    msg: dict = {}
    delay = 1.0
    deadline = time.time() + 180
    while time.time() < deadline:
        msg = api("GET", f"{base}/conversations/{conversation_id}/messages/{message_id}", timeout=20)
        st = msg.get("status", "UNKNOWN")
        task.update(phase=st)
        if st in _TERMINAL:
            break
        time.sleep(delay)
        delay = min(delay * 1.3, 3.0)
    status = msg.get("status", "TIMEOUT")
    out: dict[str, Any] = {"conversation_id": conversation_id, "message_id": message_id, "status": status,
                           "text": None, "sql": None, "description": None, "columns": [], "rows": [],
                           "row_count": None, "suggested": [], "error": None}
    if status != "COMPLETED":
        err = msg.get("error") or {}
        out["error"] = err.get("error") or err.get("message") or (
            "Genie did not finish within 3 minutes" if status == "TIMEOUT" else f"Genie returned {status}")
    for att in msg.get("attachments") or []:
        if att.get("text"):
            out["text"] = (out["text"] + "\n\n" if out["text"] else "") + (att["text"].get("content") or "")
        if att.get("query"):
            q = att["query"]
            out["sql"] = q.get("query")
            out["description"] = q.get("description")
            out["row_count"] = (q.get("query_result_metadata") or {}).get("row_count")
            aid = att.get("attachment_id")
            if aid and status == "COMPLETED":
                try:
                    r = api("GET", f"{base}/conversations/{conversation_id}/messages/{message_id}/attachments/{aid}"
                                   "/query-result", timeout=30)
                    sr = r.get("statement_response") or {}
                    cols = ((sr.get("manifest") or {}).get("schema") or {}).get("columns") or []
                    out["columns"] = [c.get("name") for c in cols]
                    out["rows"] = ((sr.get("result") or {}).get("data_array") or [])[:MAX_ROWS]
                except DbxError as exc:
                    out["error"] = f"could not fetch the result: {exc}"[:400]
        if att.get("suggested_questions"):
            out["suggested"] = (att["suggested_questions"].get("questions") or [])[:3]
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return out
