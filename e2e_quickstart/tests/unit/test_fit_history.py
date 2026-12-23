"""Warehouse Fit: history aggregation, pattern eligibility, replay selection, spend allocation, SQL builders."""

from launchpad.fit import history as H
from launchpad.fit import sqltext as q


def row(txt, n=1, total=1000, durs=None, reads=None, tables=None, wh=("w1",), apps=("Databricks SQL Connector for Python",),
        drivers=("Databricks SQL Connector for Python 4.3.1",), users=("alice@example.com",), cache=0, genie=0, job=0,
        txt_len=None):
    durs = durs if durs is not None else [total // n] * n
    return {
        "txt": txt, "txt_len": txt_len or len(txt), "n": n, "total_ms": total,
        "durations": durs, "reads": reads or [1_000_000] * n, "cache_hits": cache, "warehouses": list(wh),
        "apps": list(apps), "drivers": list(drivers), "users": list(users), "tables": tables or [],
        "genie": genie, "job": job, "first_seen": "2026-12-01", "last_seen": "2026-12-09",
    }


TYPES = {
    "c.s.orders": ("MANAGED", "DELTA"),
    "c.s.ext": ("EXTERNAL", "DELTA"),
    "c.s.csvt": ("MANAGED", "CSV"),
}


def test_same_shape_texts_merge_into_one_pattern_with_combined_stats():
    rows = [
        row("SELECT * FROM c.s.orders WHERE id = 1", n=3, total=300, durs=[100, 100, 100], tables=["c.s.orders"]),
        row("select *  from c.s.orders where id = 22 -- x", n=2, total=600, durs=[300, 300], tables=["c.s.orders"]),
    ]
    ps = H.build_patterns(rows, table_types=TYPES)
    assert len(ps) == 1
    p = ps[0]
    assert p.executions == 5 and p.total_ms == 900
    assert p.eligible and p.all_tables_managed is True
    assert p.p50_ms == 100
    assert p.replay_ok is True


def test_external_table_makes_pattern_ineligible_with_blocker():
    rows = [row("SELECT * FROM c.s.ext", tables=["c.s.ext"])]
    p = H.build_patterns(rows, table_types=TYPES)[0]
    assert not p.eligible
    assert any("EXTERNAL_TABLE" in b for b in p.blockers)


def test_unresolved_tables_are_reported_not_treated_as_managed():
    rows = [row("SELECT * FROM c.s.mystery", tables=["c.s.mystery"])]
    p = H.build_patterns(rows, table_types=TYPES)[0]
    assert p.eligible  # no blocker, but unknown
    assert p.unresolved_tables == ["c.s.mystery"]
    assert p.all_tables_managed is None


def test_system_and_information_schema_texts_are_excluded_by_sql_builder_not_here_but_block_if_present():
    rows = [row("SELECT * FROM system.query.history LIMIT 5", tables=[])]
    p = H.build_patterns(rows, table_types=TYPES)[0]
    assert not p.eligible and any("SYSTEM_TABLE" in b for b in p.blockers)


def test_genie_and_job_callers_block():
    p = H.build_patterns([row("SELECT * FROM c.s.orders", genie=1, tables=["c.s.orders"])], table_types=TYPES)[0]
    assert any("CALLER_GENIE" in b for b in p.blockers)
    p2 = H.build_patterns([row("SELECT * FROM c.s.orders", job=1, tables=["c.s.orders"])], table_types=TYPES)[0]
    assert any("CALLER_SQL_JOB_TASK" in b for b in p2.blockers)


def test_cache_and_runtime_risks_flow_into_patterns():
    rows = [row("SELECT * FROM c.s.orders", n=10, cache=8, durs=[200_000] * 10, tables=["c.s.orders"])]
    p = H.build_patterns(rows, table_types=TYPES)[0]
    assert any("B_CACHE_FLATTERED" in x for x in p.risks)
    assert any("B_RUNTIME_2MIN" in x for x in p.risks)


def test_truncated_statement_text_is_not_replayable():
    rows = [row("SELECT a FROM c.s.orders WHERE x = 'abc", txt_len=9000, tables=["c.s.orders"])]
    p = H.build_patterns(rows, table_types=TYPES)[0]
    assert p.replay_ok is False and "truncated" in p.replay_reason


def test_replay_selection_ranks_by_frequency_times_duration_and_applies_limits():
    rows = [
        row("SELECT 1 FROM c.s.orders WHERE a = 1", n=1000, total=1000 * 50, durs=[50] * 5, tables=["c.s.orders"]),
        row("SELECT 2 FROM c.s.orders WHERE b = 1", n=10, total=10 * 4000, durs=[4000] * 5, tables=["c.s.orders"]),
        row("SELECT 3 FROM c.s.ext", n=5000, total=5000, durs=[1] * 5, tables=["c.s.ext"]),  # blocked
        row("SELECT 4 FROM c.s.orders", n=3, total=3 * 90_000, durs=[90_000] * 3, tables=["c.s.orders"]),  # >60s
        row("INSERT INTO c.e2e_quickstart_s.orders VALUES (1)", n=1, total=5, tables=[]),  # not a SELECT, replay-unsafe
    ]
    ps = H.build_patterns(rows, table_types=TYPES)
    sel = H.select_for_replay(ps, max_patterns=10)
    labels = [p.sample_sql for p in sel]
    assert labels[0].startswith("SELECT 1") and labels[1].startswith("SELECT 2")
    assert all("c.s.ext" not in x for x in labels)
    assert all(not x.startswith("SELECT 4") for x in labels)
    assert len(H.select_for_replay(ps, max_patterns=1)) == 1


def test_spend_is_allocated_by_share_of_execution_time():
    rows = [row("SELECT 1 FROM c.s.orders WHERE a=1", total=750, tables=["c.s.orders"]),
            row("SELECT 2 FROM c.s.orders GROUP BY x", total=250, tables=["c.s.orders"])]
    ps = H.build_patterns(rows, table_types=TYPES)
    alloc = H.allocate_spend(ps, {"w1": 40.0, "other": 999.0}, source_wh=["w1"])
    assert round(sum(alloc.values()), 6) == 40.0
    shares = sorted(alloc.values())
    assert round(shares[1] / shares[0], 6) == 3.0


def test_sql_builders_exclude_own_traffic_and_system_queries():
    s = H.patterns_sql("123", 14, ["w1", "w2"])
    assert "system.query.history" in s and "NOT (statement_text LIKE '%launchpad:%'" in s
    assert "compute.warehouse_id IN ('w1', 'w2')" in s
    assert "INTERVAL 14 DAYS" in s
    assert "system.access.table_lineage" in s
    t = H.table_types_sql(["a.b.c", "x'y.z.w"])
    assert "IN ('a.b.c', 'x''y.z.w')" in t
    assert "usage_metadata.warehouse_id" in H.usage_sql("123", 14)
    assert "external_language = 'PYTHON'" in H.udf_sql()


def test_fingerprint_label_and_pattern_rows_round_trip():
    p = H.build_patterns([row("SELECT * FROM c.s.orders WHERE id = 5", tables=["c.s.orders"])], table_types=TYPES)[0]
    assert p.label == "h_" + q.fingerprint("SELECT * FROM c.s.orders WHERE id = 5")[:8]
    assert H.pattern_rows([p])[0]["fingerprint"] == p.fingerprint


def test_no_table_statements_are_never_selected_for_replay():
    rows = [row("SELECT 1", n=5000, total=5000 * 80, durs=[80] * 5, tables=[]),
            row("SELECT * FROM c.s.orders WHERE id = 1", n=10, total=10 * 300, durs=[300] * 5, tables=["c.s.orders"])]
    sel = H.select_for_replay(H.build_patterns(rows, table_types=TYPES), max_patterns=5)
    assert [p.sample_sql for p in sel] == ["SELECT * FROM c.s.orders WHERE id = 1"]
