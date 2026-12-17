"""The Genie morning briefing (steady pace): ask the Lakeshore Analyst Genie Agent a short list of questions
(src/genie/briefing.json) through the Genie Conversation API and keep one row per answer for the briefing alert.

All the questions go into one conversation, so the briefing shows up as a single chat in the Genie Agent's history
and can be continued there. REST through `api.call` (retries on 429/5xx), so no newer SDK fields are needed.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .api import call

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED"}
MAX_ANSWER_CHARS = 700
MAX_ROWS_SHOWN = 5
BRIEFING_FILE = Path(__file__).resolve().parents[1] / "genie" / "briefing.json"


def load_questions(path: str | Path | None = None) -> list[str]:
    data = json.loads(Path(path or BRIEFING_FILE).read_text())
    qs = [str(q).strip() for q in data.get("questions") or [] if str(q).strip()]
    if not qs:
        raise ValueError(f"no questions in {path or BRIEFING_FILE}")
    return qs[:10]


# ---------------------------------------------------------------- pure formatting ---------------------------------
def _plain(text: str) -> str:
    """Genie answers are Markdown; the email table shows plain text."""
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", text or "")
    t = re.sub(r"(?m)^\s*[-*]\s+", "• ", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\s*\n\s*", " ", t).strip()
    return t if len(t) <= MAX_ANSWER_CHARS else t[: MAX_ANSWER_CHARS - 1].rstrip() + "…"


def _fmt(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f.is_integer() and abs(f) < 1e15:
        return f"{int(f):,}"
    return f"{f:,.2f}"


def rows_text(columns: list[str], rows: list[list[Any]]) -> str:
    """A compact one-line rendering of a small result: 'a: 1, b: 2; a: 3, b: 4'."""
    if not rows:
        return "no rows"
    shown = []
    for r in rows[:MAX_ROWS_SHOWN]:
        shown.append(", ".join(f"{c}: {_fmt(v)}" for c, v in zip(columns, r)))
    more = f" (+{len(rows) - MAX_ROWS_SHOWN} more)" if len(rows) > MAX_ROWS_SHOWN else ""
    return "; ".join(shown) + more


def answer_from(message: dict, result: dict | None = None) -> dict:
    """{status, answer, sql} from a Genie message (and its query result, if any)."""
    status = str(message.get("status", "")).upper()
    atts = message.get("attachments") or []
    text = next((a["text"].get("content") for a in atts if (a.get("text") or {}).get("content")), None)
    query = next((a["query"] for a in atts if a.get("query")), None) or {}
    sql = query.get("query") or ""
    if status != "COMPLETED":
        err = (message.get("error") or {}).get("error") or status.lower() or "no answer"
        return {"status": "failed", "answer": _plain(f"Genie couldn't answer: {err}"), "sql": sql}
    parts = []
    if text:
        parts.append(text)
    elif query.get("description"):
        parts.append(query["description"])
    if result:
        stmt = result.get("statement_response") or result
        cols = [c.get("name") for c in (((stmt.get("manifest") or {}).get("schema") or {}).get("columns") or [])]
        data = ((stmt.get("result") or {}).get("data_array")) or []
        if cols and (not text or len(data) <= MAX_ROWS_SHOWN):
            parts.append(rows_text(cols, data))
    if not parts:
        return {"status": "failed", "answer": "Genie returned no answer.", "sql": sql}
    return {"status": "answered", "answer": _plain(" — ".join(parts)), "sql": sql}


# ---------------------------------------------------------------- Genie API ---------------------------------------
def _poll(w, space_id: str, conv_id: str, msg_id: str, timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    delay = 2.0
    while True:
        m = call(w, "GET", f"/api/2.0/genie/spaces/{space_id}/conversations/{conv_id}/messages/{msg_id}") or {}
        if str(m.get("status", "")).upper() in TERMINAL or time.time() > deadline:
            return m
        time.sleep(delay)
        delay = min(delay * 1.5, 10.0)


def _query_result(w, space_id: str, conv_id: str, msg: dict) -> dict | None:
    for a in msg.get("attachments") or []:
        if a.get("query") and a.get("attachment_id"):
            try:
                return call(w, "GET", f"/api/2.0/genie/spaces/{space_id}/conversations/{conv_id}/messages/"
                                      f"{msg.get('message_id') or msg.get('id')}/attachments/{a['attachment_id']}"
                                      "/query-result")
            except Exception:
                return None
    return None


def ask(w, space_id: str, question: str, conversation_id: str | None = None, timeout_s: float = 180) -> dict:
    """Ask one question (in an existing conversation if given). Returns ids + {status, answer, sql}."""
    if conversation_id:
        r = call(w, "POST", f"/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages",
                 body={"content": question}) or {}
        conv_id = conversation_id
        msg_id = r.get("message_id") or r.get("id")
    else:
        r = call(w, "POST", f"/api/2.0/genie/spaces/{space_id}/start-conversation", body={"content": question}) or {}
        conv_id = r.get("conversation_id") or (r.get("conversation") or {}).get("id")
        msg_id = r.get("message_id") or (r.get("message") or {}).get("id")
    if not conv_id or not msg_id:
        return {"conversation_id": conv_id, "message_id": msg_id, "status": "failed",
                "answer": "Genie didn't start a conversation.", "sql": ""}
    msg = _poll(w, space_id, conv_id, msg_id, timeout_s)
    msg.setdefault("message_id", msg_id)
    result = _query_result(w, space_id, conv_id, msg) if str(msg.get("status", "")).upper() == "COMPLETED" else None
    return {"conversation_id": conv_id, "message_id": msg_id, **answer_from(msg, result)}


def run(w, space_id: str, questions: list[str], pause_s: float = 3.0) -> list[dict]:
    """Ask every question in one conversation. A failed question doesn't stop the rest."""
    out, conv = [], None
    for i, q in enumerate(questions, start=1):
        try:
            r = ask(w, space_id, q, conversation_id=conv)
        except Exception as exc:
            r = {"conversation_id": conv, "message_id": None, "status": "failed",
                 "answer": _plain(f"Genie couldn't answer: {str(exc)[:300]}"), "sql": ""}
        conv = conv or r.get("conversation_id")
        out.append({"position": i, "question": q, **r})
        if pause_s and i < len(questions):
            time.sleep(pause_s)  # stay well under the Conversation API's per-workspace rate limit
    return out


__all__ = ["load_questions", "answer_from", "rows_text", "ask", "run", "BRIEFING_FILE"]
