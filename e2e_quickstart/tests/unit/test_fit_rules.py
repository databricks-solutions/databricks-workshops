"""Warehouse Fit: Lakehouse//RT compatibility rules (Layer A, B, C helpers).

Source of rules: "Lakehouse//RT compatibility rules — Databricks field guidance" (see rt_rules.CITATION).
"""

import pytest

from launchpad.fit import rt_rules as r


def codes(sql, **kw):
    return [b.code for b in r.static_blockers(sql, **kw)]


# --- statement type / scripting -----------------------------------------------------------------------------
@pytest.mark.parametrize("sql", [
    "INSERT INTO t SELECT 1",
    "UPDATE t SET a = 1",
    "DELETE FROM t",
    "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
    "CREATE TABLE t AS SELECT 1",
    "OPTIMIZE t",
    "VACUUM t",
    "ANALYZE TABLE t COMPUTE STATISTICS",
    "REFRESH TABLE t",
    "GRANT SELECT ON t TO u",
    "BEGIN SELECT 1; END",
    "DECLARE VARIABLE v INT",
    "EXECUTE IMMEDIATE 'select 1'",
    "USE CATALOG IDENTIFIER('c')",
])
def test_non_select_statements_are_blocked(sql):
    assert "NON_SELECT_STATEMENT" in codes(sql) or "SCRIPTING" in codes(sql)


def test_write_after_cte_is_blocked():
    assert "WRITE_AFTER_CTE" in codes("WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x")


def test_multi_statement_is_blocked():
    assert "MULTI_STATEMENT" in codes("SELECT 1; SELECT 2")


def test_column_named_begin_or_end_does_not_trigger_scripting():
    assert "SCRIPTING" not in codes("SELECT begin, end, begin_ts FROM t")
    assert "SCRIPTING" not in codes("SELECT CASE WHEN a THEN 1 END AS end_flag FROM t")
    assert r.static_blockers("SELECT begin FROM t") == []


def test_keywords_used_as_identifiers_are_fine():
    for sql in ("SELECT comment, cache, set_id, update_ts FROM t",
                "SELECT last_update FROM t WHERE reset = 1"):
        assert r.static_blockers(sql) == [], sql


def test_statement_inside_string_is_not_a_statement():
    assert r.static_blockers("SELECT 'DELETE FROM t' AS note") == []


# --- system tables / functions ------------------------------------------------------------------------------
def test_system_tables_blocked_but_information_schema_allowed():
    assert "SYSTEM_TABLE" in codes("SELECT * FROM system.query.history")
    assert "SYSTEM_TABLE" in codes("SELECT * FROM `system`.`billing`.`usage`")
    assert codes("SELECT * FROM system.information_schema.tables") == []
    assert codes("DESCRIBE TABLE system.billing.usage") == ["NON_SELECT_STATEMENT"]  # metadata, not a system read
    assert codes("SELECT hll_sketch_agg(a) FROM t") == []
    assert codes("SHOW TABLES IN a.b") == ["NON_SELECT_STATEMENT"]


def test_ai_functions_python_udfs_version_xml_spatial():
    assert "AI_FUNCTION" in codes("SELECT ai_analyze_sentiment(x) FROM t")
    assert "AI_FUNCTION" in codes("SELECT AI_CLASSIFY(x, ['a']) FROM t")
    assert "UNSUPPORTED_FUNCTION" in codes("SELECT version() FROM t")
    assert "UNSUPPORTED_FUNCTION" in codes("SELECT xpath_string(x, '/a') FROM t")
    assert "UNSUPPORTED_FUNCTION" in codes("SELECT st_buffer(g, 1) FROM t")
    assert "UNSUPPORTED_FUNCTION" in codes("SELECT h3_tessellateaswkb(g, 5) FROM t")
    assert codes("SELECT h3_pointash3(p, 5) FROM t") == []  # H3 point-to-cell is fine
    assert codes("SELECT versions FROM t") == []


def test_python_udf_detected_by_registered_name():
    assert "PYTHON_UDF" in codes("SELECT my_udf(a) FROM t", udf_names={"my_udf"})
    assert codes("SELECT my_udf_b(a) FROM t", udf_names={"my_udf"}) == []
    assert codes("SELECT x.my_udf(a) FROM t", udf_names={"my_udf"}) == []  # qualified name not matched by the bare rule


def test_java_regex_only_inside_string_literals():
    assert "JAVA_REGEX" in codes(r"SELECT regexp_extract(c, '\\bfoo\\b', 0) FROM t")
    assert "JAVA_REGEX" in codes(r"SELECT c FROM t WHERE c RLIKE '\\p{L}+'")
    assert codes("SELECT b, bb FROM t WHERE b = 'bb'") == []
    assert codes(r"SELECT regexp_extract(c, '\\d+', 0) FROM t") == []


def test_raw_path_tables_blocked():
    assert "NON_MANAGED_TABLE" in codes("SELECT * FROM delta.`/mnt/x`")
    assert "NON_MANAGED_TABLE" not in codes("SELECT * FROM deltas_table")


def test_caller_rules():
    assert "CALLER_GENIE" in codes("SELECT 1", client_application="Databricks SQL Genie Space")
    assert "CALLER_GENIE" in codes("SELECT 1", genie_space=True)
    assert "CALLER_SQL_JOB_TASK" in codes("SELECT 1", sql_job_task=True)
    assert "CALLER_DRIVER" in codes("SELECT 1", client_driver="Simba Spark ODBC Driver")
    assert "CALLER_DRIVER" not in codes("SELECT 1", client_driver="Databricks ODBC Driver (OSS)")
    assert codes("SELECT 1", client_application="Databricks SQL Connector for Python") == []


# --- table types ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, ttype, fmt, code", [
    ("c.s.t", "MANAGED", "DELTA", None),
    ("c.s.t", "MANAGED", "ICEBERG", None),
    ("c.s.v", "VIEW", "UNKNOWN_DATA_SOURCE_FORMAT", None),
    ("c.s.mv", "MATERIALIZED_VIEW", "UNKNOWN_DATA_SOURCE_FORMAT", None),
    ("c.s.st", "STREAMING_TABLE", "UNKNOWN_DATA_SOURCE_FORMAT", None),
    ("c.s.mvw", "METRIC_VIEW", "UNKNOWN_DATA_SOURCE_FORMAT", None),
    ("c.s.e", "EXTERNAL", "DELTA", "EXTERNAL_TABLE"),
    ("c.s.f", "FOREIGN", "POSTGRESQL_FORMAT", "FOREIGN_TABLE"),
    ("c.s.lb", "FOREIGN", "LAKEBASE_FORMAT", None),
    ("c.s.csv", "MANAGED", "CSV", "RAW_FORMAT_TABLE"),
    ("system.query.history", "MANAGED", "DELTA", "SYSTEM_TABLE"),
    ("hive_metastore.s.t", "MANAGED", "DELTA", "HMS_TABLE"),
    ("c.s.shared", "DELTASHARING", "DELTASHARING", "DELTA_SHARING"),
])
def test_table_blockers(name, ttype, fmt, code):
    got = [b.code for b in r.table_blockers(name, ttype, fmt)]
    assert (got == [code]) if code else (got == [])


def test_unknown_table_metadata_is_not_a_blocker():
    assert r.table_blockers("c.s.t", None, None) == []
    assert r.is_managed_known(None) is False
    assert r.is_managed_known("MANAGED") is True


# --- Layer B / C helpers ----------------------------------------------------------------------------------
def test_layer_b_risks():
    risks = r.layer_b_risks(p90_ms=130_000, cache_pct=55, sql_text="SELECT MEASURE(x) FROM m JOIN d ON 1=1")
    joined = " ".join(risks)
    assert "B_RUNTIME_2MIN" in joined and "B_CACHE_FLATTERED" in joined and "B_METRIC_VIEW_JOIN" in joined
    assert r.layer_b_risks(p90_ms=500, cache_pct=0, sql_text="select 1") == []


def test_connector_version_gate():
    assert r.connector_version("Databricks SQL Connector for Python 4.0.5") == "4.0.5"
    assert r.connector_version("Databricks JDBC Driver") is None
    risks = r.layer_b_risks(p90_ms=1, cache_pct=0, sql_text="select 1", python_connector_version="4.0.5")
    assert any("B_CONNECTOR" in x for x in risks)
    assert r.layer_b_risks(p90_ms=1, cache_pct=0, sql_text="select 1", python_connector_version="4.3.0") == []


@pytest.mark.parametrize("sql, shape", [
    ("SELECT region, MEASURE(Revenue) FROM mv GROUP BY region", "metric_view"),
    ("SELECT a, sum(a) OVER (PARTITION BY b) FROM t", "window"),
    ("SELECT * FROM a JOIN b ON a.id = b.id", "join"),
    ("SELECT d, sum(x) FROM t GROUP BY d", "aggregate"),
    ("SELECT * FROM t WHERE id = 1 LIMIT 1", "selective_lookup"),
    ("SELECT * FROM t", "scan"),
])
def test_shape_of(sql, shape):
    assert r.shape_of(sql) == shape


def test_event_log_table_function_is_unsupported_on_rt():
    assert "UNSUPPORTED_FUNCTION" in codes("SELECT * FROM event_log(TABLE(c.s.pipe))")
