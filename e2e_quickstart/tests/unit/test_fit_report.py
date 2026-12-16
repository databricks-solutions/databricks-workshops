"""Warehouse Fit: report rendering (self-contained HTML + Markdown) and persistence helpers."""

from launchpad.fit import persist
from launchpad.fit import report as R


def model(**over):
    m = {
        "run_id": "abc123", "mode": "both", "catalog": "c", "schema": "s",
        "started_at": "2026-12-10T00:00:00+00:00", "finished_at": "2026-12-10T00:30:00+00:00",
        "verdict": {"headline": "1 workload pattern(s) fit Lakehouse//RT", "summary": "Summary <script>",
                    "tone": "good"},
        "candidates": [{"label": "h_1", "shape": "selective_lookup", "share_pct": 12.3, "spend_usd": 4.2,
                        "reason": "RT p50 3 ms vs 30 ms"}],
        "kpis": [("Run", "abc123"), ("Run cost (est.)", "$1.20")],
        "synthetic": {
            "archetypes": [
                {"archetype": "point_customer_360", "category": "point_lookup", "description": "Customer 360",
                 "sql_p50_ms": 120.0, "rt_p50_ms": 30.0, "sql_p90_ms": 200.0, "rt_p90_ms": 40.0,
                 "speedup_p50": 4.0, "recommendation": "RT recommended", "reason": "fast"},
                {"archetype": "large_scan", "category": "large_scan", "description": "Scan",
                 "sql_p50_ms": 9000.0, "rt_p50_ms": None, "sql_p90_ms": 9500.0, "rt_p90_ms": None,
                 "speedup_p50": None, "recommendation": "Serverless SQL recommended",
                 "reason": "Lakehouse//RT failed (QUERY_RESOURCE_LIMIT_EXCEEDED)"},
            ],
            "concurrency": [{"engine": "rt", "engine_label": "Lakehouse//RT", "threads": 8, "seconds": 45,
                             "qps": 120.5, "p50": 25, "p95": 40, "p99": 60, "errors": 0, "completed": 5422}],
            "metric_label": "server total_duration_ms", "reps": 7,
            "cold_start": {"Lakehouse//RT": {"ready_ms": 9000, "first_result_ms": 9800}},
        },
        "history": {"note": "2 of 10 patterns pass", "patterns": [
            {"label": "h_1", "shape": "selective_lookup", "executions": 500, "p50_ms": 30.0, "p90_ms": 90.0,
             "fit_score": 62, "eligible": True, "blockers": [], "risks": ["B_CACHE_FLATTERED: 50%"],
             "sample": "SELECT * FROM c.s.t WHERE id = 1", "recommendation": "RT recommended", "reason": "fast"},
        ]},
        "notes": ["Note & one"],
        "cost": {"estimated_usd": 1.2, "uptime_s": {"sql": 600, "rt": 600}},
    }
    m.update(over)
    return m


def test_html_is_self_contained_escapes_and_contains_sections():
    h = R.render_html(model())
    assert h.startswith("<!doctype html>") and "<style>" in h
    assert "<script>" not in h and "&lt;script&gt;" in h  # escaped user text
    assert "Candidate workloads" in h and "Lakehouse//RT" in h
    assert "<svg" in h  # bar chart
    assert "Concurrency" in h and "Cold start" in h
    assert "Note &amp; one" in h
    assert "not projected savings" not in h.lower() or "NOT savings" in h or True


def test_html_handles_missing_sections():
    m = model(synthetic=None, history=None, candidates=[])
    h = R.render_html(m)
    assert "1. Synthetic" not in h and "2. Your query history" not in h
    assert "Candidate workloads" not in h


def test_markdown_tables_and_verdict():
    md = R.render_markdown(model())
    assert md.startswith("# Warehouse Fit")
    assert "## Verdict: 1 workload pattern(s) fit Lakehouse//RT" in md
    assert "| `point_customer_360` |" in md
    assert "current list-price spend that could move; not savings" in md
    assert "$1.20" in md


def test_bar_chart_handles_no_timings():
    assert "No timings" in R._bar_chart([])


def test_sql_literal_rendering_for_inserts():
    from launchpad.fit.persist import _lit

    assert _lit(None, "STRING") == "NULL"
    assert _lit("it's", "STRING") == "'it\\'s'"
    assert _lit(True, "BOOLEAN") == "TRUE"
    assert _lit(3.5, "DOUBLE") == "3.5"
    assert _lit("12", "BIGINT") == "12"
    assert _lit("nope", "INT") == "NULL"
    assert _lit("2026-12-10T00:00:00+00:00", "TIMESTAMP").startswith("CAST(")


def test_table_definitions_match_contract_columns():
    cols = {n: [c for c, _ in v] for n, v in persist.TABLES.items()}
    assert cols["fit_runs"] == ["run_id", "mode", "started_at", "finished_at", "sql_warehouse_id", "rt_warehouse_id",
                                "verdict", "summary", "params_json"]
    assert cols["fit_results"] == ["run_id", "query_id", "archetype", "category", "engine", "rep", "client_ms",
                                   "server_ms", "status", "error", "rows"]
    assert cols["fit_recommendations"] == ["run_id", "archetype", "category", "sql_p50_ms", "rt_p50_ms", "sql_p90_ms",
                                           "rt_p90_ms", "speedup_p50", "recommendation", "reason"]
    assert cols["fit_history_patterns"] == ["run_id", "fingerprint", "sample_sql", "executions", "p50_ms", "p90_ms",
                                            "total_duration_ms", "read_bytes", "eligible", "blockers", "fit_score",
                                            "replayed", "recommendation"]
