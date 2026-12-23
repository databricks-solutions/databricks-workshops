"""Trigger a job and render live task progress (used by START_HERE and the CLI)."""

from __future__ import annotations

import html
import time
from collections.abc import Callable

from . import api

_TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}
_ICON = {"SUCCESS": "✅", "FAILED": "❌", "TIMEDOUT": "⏱️", "CANCELED": "⛔", "EXCLUDED": "➖", "SKIPPED": "➖",
         "UPSTREAM_FAILED": "⛔", "UPSTREAM_CANCELED": "⛔", "SUCCESS_WITH_FAILURES": "⚠️"}


def task_rows(run: dict) -> list[dict]:
    rows = []
    for t in run.get("tasks", []) or []:
        st = t.get("state", {}) or {}
        life = st.get("life_cycle_state", "PENDING")
        result = st.get("result_state")
        start, end = t.get("start_time") or 0, t.get("end_time") or 0
        dur = ((end or int(time.time() * 1000)) - start) / 1000 if start else 0
        rows.append({
            "task": t.get("task_key"),
            "state": result or life,
            "icon": _ICON.get(result or "", "⏳" if life in ("RUNNING", "PENDING", "QUEUED", "BLOCKED") else "·"),
            "seconds": round(dur),
            "message": (st.get("state_message") or "")[:160],
            "run_page_url": t.get("run_page_url"),
        })
    order = {"RUNNING": 0, "PENDING": 1, "QUEUED": 1, "BLOCKED": 2}
    return sorted(rows, key=lambda r: (r["seconds"] == 0, order.get(r["state"], 3)))


def is_done(run: dict) -> bool:
    return (run.get("state", {}) or {}).get("life_cycle_state") in _TERMINAL


def succeeded(run: dict) -> bool:
    return (run.get("state", {}) or {}).get("result_state") == "SUCCESS"


def render_html(run: dict, title: str = "Launch progress") -> str:
    rows = task_rows(run)
    done = sum(1 for r in rows if r["state"] in ("SUCCESS", "EXCLUDED", "SKIPPED"))
    url = run.get("run_page_url", "")
    trs = "".join(
        f"<tr><td>{r['icon']}</td><td><code>{html.escape(str(r['task']))}</code></td><td>{html.escape(r['state'])}</td>"
        f"<td style='text-align:right'>{r['seconds']}s</td><td style='color:#666'>{html.escape(r['message'])}</td></tr>"
        for r in rows
    )
    state = (run.get("state", {}) or {})
    status = state.get("result_state") or state.get("life_cycle_state", "")
    return (
        f"<div style='font-family:system-ui,sans-serif'><h3 style='margin:4px 0'>{html.escape(title)} — "
        f"{done}/{len(rows)} tasks · {html.escape(status)}</h3>"
        f"<p><a href='{html.escape(url)}' target='_blank'>Open the job run ↗</a></p>"
        f"<table style='border-collapse:collapse'>{trs}</table></div>"
    )


def render_text(run: dict) -> str:
    return "\n".join(f"{r['icon']} {r['task']:<24} {r['state']:<12} {r['seconds']:>5}s {r['message']}"
                     for r in task_rows(run))


def run_job(w, job_id: int, job_parameters: dict | None = None, only: list[str] | None = None) -> int:
    """run-now. `only` runs just those task keys (the Jobs API task subset; the guided build's chapters use it):
    dependencies between the selected tasks keep their order, unselected upstream tasks are not run."""
    body: dict = {"job_id": int(job_id)}
    if job_parameters:
        body["job_parameters"] = {k: str(v) for k, v in job_parameters.items()}
    if only:
        body["only"] = list(only)
    return api.call(w, "POST", "/api/2.2/jobs/run-now", body=body)["run_id"]


def get_run(w, run_id: int) -> dict:
    return api.call(w, "GET", "/api/2.2/jobs/runs/get", query={"run_id": run_id})


def wait(w, run_id: int, on_update: Callable[[dict], None] | None = None, poll_s: float = 15,
         timeout_s: float = 7200) -> dict:
    deadline = time.time() + timeout_s
    while True:
        run = get_run(w, run_id)
        if on_update:
            on_update(run)
        if is_done(run):
            return run
        if time.time() > deadline:
            raise TimeoutError(f"run {run_id} still running after {timeout_s}s")
        time.sleep(poll_s)


def find_active_run(w, job_id: int) -> int | None:
    resp = api.call(w, "GET", "/api/2.2/jobs/runs/list", query={"job_id": job_id, "active_only": "true"}) or {}
    runs = resp.get("runs") or []
    return runs[0]["run_id"] if runs else None
