"""Render the Warehouse Fit report as self-contained HTML (inline CSS + SVG) and Markdown."""

from __future__ import annotations

import html
import math

from .stats import fmt_ms

ACCENT_SQL = "#1B3139"  # Databricks navy
ACCENT_RT = "#FF3621"  # Databricks red-orange
GOOD = "#00A972"
WARN = "#FFAB00"
MUTED = "#5B6770"


def _e(v) -> str:
    return html.escape("" if v is None else str(v))


def _rec_color(rec: str) -> str:
    if rec.startswith("RT"):
        return GOOD
    if rec.startswith("Serverless"):
        return ACCENT_RT
    if rec.startswith("Either"):
        return WARN
    return MUTED


def _bar_chart(rows: list[dict], width: int = 640) -> str:
    """Grouped horizontal bars of p50 per archetype, log scale (latencies span ~3 orders of magnitude)."""
    vals = [v for r in rows for v in (r.get("sql_p50_ms"), r.get("rt_p50_ms")) if v]
    if not vals:
        return "<p class='muted'>No timings to chart.</p>"
    lo = math.log10(max(1.0, min(vals)) / 2)
    hi = math.log10(max(vals) * 1.15)
    label_w, bar_h, gap = 260, 14, 10
    h = len(rows) * (2 * bar_h + gap + 6) + 40
    parts = [f"<svg viewBox='0 0 {width} {h}' width='100%' role='img' aria-label='p50 latency by archetype'>"]

    def x(v: float) -> float:
        return label_w + (math.log10(max(v, 1.0)) - lo) / (hi - lo) * (width - label_w - 70)

    for ticks in (1, 10, 100, 1000, 10000, 100000):
        if lo <= math.log10(ticks) <= hi:
            xx = x(ticks)
            parts.append(f"<line x1='{xx:.1f}' x2='{xx:.1f}' y1='0' y2='{h - 26}' stroke='#e5e7eb'/>")
            parts.append(f"<text x='{xx:.1f}' y='{h - 8}' font-size='11' fill='{MUTED}' text-anchor='middle'>"
                         f"{fmt_ms(ticks)}</text>")
    y = 6
    for r in rows:
        parts.append(f"<text x='{label_w - 8}' y='{y + bar_h + 2}' font-size='12' text-anchor='end' "
                     f"fill='#111'>{_e(r['archetype'])}</text>")
        for series, key, color in (("SQL", "sql_p50_ms", ACCENT_SQL), ("RT", "rt_p50_ms", ACCENT_RT)):
            v = r.get(key)
            yy = y + (0 if series == "SQL" else bar_h + 2)
            if v:
                bw = max(2.0, x(v) - label_w)
                parts.append(f"<rect x='{label_w}' y='{yy}' width='{bw:.1f}' height='{bar_h}' fill='{color}' rx='2'/>")
                parts.append(f"<text x='{label_w + bw + 4:.1f}' y='{yy + bar_h - 3}' font-size='11' "
                             f"fill='#111'>{series} {fmt_ms(v)}</text>")
            else:
                parts.append(f"<text x='{label_w + 4}' y='{yy + bar_h - 3}' font-size='11' fill='{MUTED}'>"
                             f"{series}: no successful runs</text>")
        y += 2 * bar_h + gap + 6
    parts.append("</svg>")
    return "".join(parts)


CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'DM Sans',Helvetica,Arial,sans-serif;color:#0b1f24;
margin:0;background:#f7f8fa} main{max-width:1080px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:36px 0 10px;border-bottom:2px solid #e5e7eb;padding-bottom:6px}
.muted{color:#5B6770;font-size:13px} .card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:18px 20px;margin:14px 0}
.verdict{border-left:6px solid #00A972} .verdict.warn{border-left-color:#FFAB00} .verdict.bad{border-left-color:#FF3621}
.kpis{display:flex;gap:14px;flex-wrap:wrap} .kpi{flex:1;min-width:150px;background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:22px} table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}
th,td{padding:7px 9px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top} th{background:#f2f4f7;font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums} .pill{display:inline-block;padding:2px 9px;border-radius:999px;color:#fff;font-size:12px;font-weight:600}
code{font-family:ui-monospace,Menlo,monospace;font-size:12px;background:#f2f4f7;padding:1px 4px;border-radius:4px}
.note{font-size:12.5px;color:#3b4a52} ul{margin:6px 0 0 18px;padding:0} li{margin:3px 0}
"""


def _pill(rec: str) -> str:
    return f"<span class='pill' style='background:{_rec_color(rec)}'>{_e(rec)}</span>"


def render_html(m: dict) -> str:
    v = m["verdict"]
    verdict_cls = "card verdict" + (" warn" if v.get("tone") == "warn" else (" bad" if v.get("tone") == "bad" else ""))
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>Warehouse Fit {_e(m['run_id'])}</title>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head><body><main>"]
    out.append(f"<h1>Warehouse Fit: Lakehouse//RT vs Serverless SQL</h1>"
               f"<div class='muted'>Run <code>{_e(m['run_id'])}</code> · mode <b>{_e(m['mode'])}</b> · "
               f"started {_e(m['started_at'])} · finished {_e(m['finished_at'])} · "
               f"{_e(m.get('catalog'))}.{_e(m.get('schema'))}</div>")
    out.append(f"<div class='{verdict_cls}'><div style='font-size:18px;font-weight:700'>{_e(v['headline'])}</div>"
               f"<p style='margin:8px 0 0'>{_e(v['summary'])}</p></div>")

    if m.get("candidates"):
        out.append("<div class='card'><b>Candidate workloads for Lakehouse//RT</b> "
                   "<span class='muted'>(current list-price spend that could move. Not savings.)</span><table>"
                   "<tr><th>Pattern</th><th>Shape</th><th class='num'>Share of SELECTs</th>"
                   "<th class='num'>Spend (list)</th><th>Why</th></tr>")
        for c in m["candidates"]:
            out.append(f"<tr><td><code>{_e(c['label'])}</code></td><td>{_e(c.get('shape'))}</td>"
                       f"<td class='num'>{c['share_pct']:.1f}%</td><td class='num'>${(c.get('spend_usd') or 0):,.2f}</td>"
                       f"<td>{_e(c.get('reason'))}</td></tr>")
        out.append("</table></div>")

    out.append("<div class='kpis'>")
    for label, value in m["kpis"]:
        out.append(f"<div class='kpi'><span class='muted'>{_e(label)}</span><b>{_e(value)}</b></div>")
    out.append("</div>")

    syn = m.get("synthetic")
    if syn:
        out.append("<h2>1. Synthetic archetypes (same SQL, same size, Small on both)</h2>")
        out.append(f"<div class='card'>{_bar_chart(syn['archetypes'])}"
                   f"<p class='note'>p50 of {_e(syn['metric_label'])}, log scale. Warm-up runs are excluded. "
                   f"{syn['reps']} repetitions per archetype per engine. Keys are re-drawn per repetition, "
                   "and the Serverless SQL result cache is defeated with a unique comment.</p></div>")
        out.append("<div class='card'><table><tr><th>Archetype</th><th>Category</th>"
                   "<th class='num'>SQL p50</th><th class='num'>RT p50</th><th class='num'>SQL p90</th>"
                   "<th class='num'>RT p90</th><th class='num'>Speedup</th><th>Recommendation</th></tr>")
        for a in syn["archetypes"]:
            out.append(
                f"<tr><td><code>{_e(a['archetype'])}</code><br><span class='muted'>{_e(a.get('description'))}</span></td>"
                f"<td>{_e(a['category'])}</td><td class='num'>{fmt_ms(a.get('sql_p50_ms'))}</td>"
                f"<td class='num'>{fmt_ms(a.get('rt_p50_ms'))}</td><td class='num'>{fmt_ms(a.get('sql_p90_ms'))}</td>"
                f"<td class='num'>{fmt_ms(a.get('rt_p90_ms'))}</td>"
                f"<td class='num'>{('%.1fx' % a['speedup_p50']) if a.get('speedup_p50') else '–'}</td>"
                f"<td>{_pill(a['recommendation'])}<div class='note'>{_e(a['reason'])}</div></td></tr>"
            )
        out.append("</table></div>")
        if syn.get("concurrency"):
            out.append("<div class='card'><b>Concurrency (point lookups, client-side)</b><table>"
                       "<tr><th>Engine</th><th class='num'>Threads</th><th class='num'>Seconds</th>"
                       "<th class='num'>QPS</th><th class='num'>p50</th><th class='num'>p95</th>"
                       "<th class='num'>p99</th><th class='num'>Errors</th></tr>")
            for c in syn["concurrency"]:
                out.append(f"<tr><td>{_e(c['engine_label'])}</td><td class='num'>{c['threads']}</td>"
                           f"<td class='num'>{c['seconds']:.0f}</td><td class='num'>{c['qps']:.2f}</td>"
                           f"<td class='num'>{fmt_ms(c['p50'])}</td><td class='num'>{fmt_ms(c['p95'])}</td>"
                           f"<td class='num'>{fmt_ms(c['p99'])}</td><td class='num'>{c['errors']}</td></tr>")
            out.append("</table></div>")
        if syn.get("cold_start"):
            out.append("<div class='card'><b>Cold start (STOPPED to first result)</b><table>"
                       "<tr><th>Engine</th><th class='num'>Warehouse RUNNING</th>"
                       "<th class='num'>First result</th></tr>")
            for eng, cs in syn["cold_start"].items():
                out.append(f"<tr><td>{_e(eng)}</td><td class='num'>{fmt_ms(cs.get('ready_ms'))}</td>"
                           f"<td class='num'>{fmt_ms(cs.get('first_result_ms'))}</td></tr>")
            out.append("</table></div>")

    hist = m.get("history")
    if hist:
        out.append("<h2>2. Your query history</h2>")
        out.append(f"<div class='card'><p class='note'>{_e(hist['note'])}</p>"
                   "<table><tr><th>Pattern</th><th>Shape</th><th class='num'>Runs</th><th class='num'>p50</th>"
                   "<th class='num'>p90</th><th class='num'>Fit</th><th>Eligible</th><th>Blockers / risks</th>"
                   "<th>Recommendation</th></tr>")
        for p in hist["patterns"]:
            blk = "; ".join(p.get("blockers") or []) or "none"
            risks = "; ".join(p.get("risks") or [])
            out.append(
                f"<tr><td><code>{_e(p['label'])}</code><div class='note'><code>{_e(p['sample'][:140])}</code></div></td>"
                f"<td>{_e(p['shape'])}</td><td class='num'>{p['executions']}</td>"
                f"<td class='num'>{fmt_ms(p.get('p50_ms'))}</td><td class='num'>{fmt_ms(p.get('p90_ms'))}</td>"
                f"<td class='num'>{p.get('fit_score')}</td><td>{'yes' if p['eligible'] else 'no'}</td>"
                f"<td class='note'>{_e(blk)}{('<br>' + _e(risks)) if risks else ''}</td>"
                f"<td>{_pill(p['recommendation'])}<div class='note'>{_e(p.get('reason'))}</div></td></tr>"
            )
        out.append("</table></div>")

    out.append("<h2>Method and caveats</h2><div class='card'><ul>")
    for n in m["notes"]:
        out.append(f"<li>{_e(n)}</li>")
    out.append("</ul></div>")
    out.append(f"<p class='muted'>Estimated run cost at list price: <b>${m['cost']['estimated_usd']:.2f}</b>. "
               "Estimate only: warehouse wall-clock × effective DBU/h × list price. Lakehouse//RT (Beta) intro "
               "discount applied (30% fewer DBUs until 2027-01-31, observed in a test workspace's billing data). "
               "List prices measured in a test workspace (AWS us-east-1, Dec 2026); yours may differ.</p>")
    out.append("</main></body></html>")
    return "".join(out)


def render_markdown(m: dict) -> str:
    v = m["verdict"]
    lines = [f"# Warehouse Fit: Lakehouse//RT vs Serverless SQL", "",
             f"Run `{m['run_id']}` · mode **{m['mode']}** · started {m['started_at']} · finished {m['finished_at']}", "",
             f"## Verdict: {v['headline']}", "", v["summary"], ""]
    if m.get("candidates"):
        lines += ["### Candidate workloads (current list-price spend that could move; not savings)", "",
                  "| Pattern | Shape | Share of SELECTs | Spend (list) | Why |", "|---|---|---:|---:|---|"]
        for c in m["candidates"]:
            lines.append(f"| `{c['label']}` | {c.get('shape')} | {c['share_pct']:.1f}% | "
                         f"${(c.get('spend_usd') or 0):,.2f} | {c.get('reason')} |")
        lines.append("")
    for label, value in m["kpis"]:
        lines.append(f"- **{label}**: {value}")
    lines.append("")
    syn = m.get("synthetic")
    if syn:
        lines += ["## 1. Synthetic archetypes", "",
                  "| Archetype | Category | SQL p50 | RT p50 | SQL p90 | RT p90 | Speedup | Recommendation |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for a in syn["archetypes"]:
            sp = ("%.1fx" % a["speedup_p50"]) if a.get("speedup_p50") else "–"
            lines.append(f"| `{a['archetype']}` | {a['category']} | {fmt_ms(a.get('sql_p50_ms'))} | "
                         f"{fmt_ms(a.get('rt_p50_ms'))} | {fmt_ms(a.get('sql_p90_ms'))} | "
                         f"{fmt_ms(a.get('rt_p90_ms'))} | {sp} | {a['recommendation']} |")
        lines.append("")
        for c in syn.get("concurrency") or []:
            lines.append(f"- Concurrency {c['engine_label']}: {c['threads']} threads, {c['seconds']:.0f}s, "
                         f"QPS {c['qps']:.2f}, p50 {fmt_ms(c['p50'])}, p95 {fmt_ms(c['p95'])}, p99 {fmt_ms(c['p99'])}, "
                         f"errors {c['errors']}")
        lines.append("")
    hist = m.get("history")
    if hist:
        lines += ["## 2. Query history", "", hist["note"], "",
                  "| Pattern | Shape | Runs | p50 | p90 | Fit | Eligible | Recommendation |",
                  "|---|---|---:|---:|---:|---:|---|---|"]
        for p in hist["patterns"]:
            lines.append(f"| `{p['label']}` | {p['shape']} | {p['executions']} | {fmt_ms(p.get('p50_ms'))} | "
                         f"{fmt_ms(p.get('p90_ms'))} | {p.get('fit_score')} | {'yes' if p['eligible'] else 'no'} | "
                         f"{p['recommendation']} |")
        lines.append("")
    lines += ["## Method and caveats", ""] + [f"- {n}" for n in m["notes"]]
    lines += ["", f"Estimated run cost at list price: ${m['cost']['estimated_usd']:.2f} (list prices measured in a "
                  "test workspace, AWS us-east-1, Dec 2026; yours may differ)."]
    return "\n".join(lines) + "\n"
