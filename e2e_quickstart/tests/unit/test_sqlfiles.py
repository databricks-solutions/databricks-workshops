"""Unit tests for launchpad.sqlfiles (statement splitting and rendering)."""

from pathlib import Path

from launchpad import sqlfiles


def test_splits_simple_statements():
    out = sqlfiles.split_statements("SELECT 1; SELECT 2;\n")
    assert out == ["SELECT 1", "SELECT 2"]


def test_does_not_split_inside_dollar_quotes():
    sql = "CREATE VIEW v WITH METRICS LANGUAGE YAML AS $$\nsource: a.b\nmeasures:\n  - expr: SUM(x); y\n$$;\nSELECT 1;"
    out = sqlfiles.split_statements(sql)
    assert len(out) == 2
    assert "SUM(x); y" in out[0]
    assert out[1] == "SELECT 1"


def test_does_not_split_inside_quotes_or_identifiers():
    sql = "SELECT 'a;b', \"c;d\", `e;f` FROM t; SELECT 'it''s; fine';"
    out = sqlfiles.split_statements(sql)
    assert out == ["SELECT 'a;b', \"c;d\", `e;f` FROM t", "SELECT 'it''s; fine'"]


def test_escaped_quote_with_backslash():
    out = sqlfiles.split_statements("SELECT 'a\\';b'; SELECT 2")
    assert out == ["SELECT 'a\\';b'", "SELECT 2"]


def test_comments_are_ignored_for_semicolons():
    sql = "-- header; not a statement\nSELECT 1; /* block; comment */ SELECT 2;"
    out = sqlfiles.split_statements(sql)
    assert out[0].strip().endswith("SELECT 1")
    assert out[1].strip().startswith("/* block; comment */") or out[1].strip() == "/* block; comment */ SELECT 2"
    assert len(out) == 2


def test_comment_only_chunks_are_dropped():
    out = sqlfiles.split_statements("-- just a comment\n;\nSELECT 1;")
    assert out == ["SELECT 1"]


def test_render_applies_placeholders(tmp_path: Path):
    f = tmp_path / "x.sql"
    f.write_text("CREATE VIEW {catalog}.{schema}.v AS SELECT '{{literal}}' AS c;\nSELECT 2;", encoding="utf-8")
    out = sqlfiles.render(f, catalog="c1", schema="e2e_quickstart_s1")
    assert out[0] == "CREATE VIEW c1.e2e_quickstart_s1.v AS SELECT '{literal}' AS c"
    assert out[1] == "SELECT 2"


def test_render_repo_governance_and_metric_view_files():
    root = Path(__file__).resolve().parents[2] / "src" / "sql"
    for path in ["governance/bootstrap_tables.sql", "governance/pii_masks.sql", "metric_views/mv_lakeshore_sales.sql"]:
        stmts = sqlfiles.render(root / path, catalog="cat", schema="e2e_quickstart_sch")
        assert stmts, path
        assert all("{catalog}" not in s and "{schema}" not in s for s in stmts), path
    mv = sqlfiles.render(root / "metric_views/mv_lakeshore_sales.sql", catalog="cat", schema="e2e_quickstart_sch")
    assert len(mv) == 1 and "CREATE OR REPLACE VIEW cat.e2e_quickstart_sch.mv_lakeshore_sales" in mv[0]
    assert "source: cat.e2e_quickstart_sch.gold_sales_lines" in mv[0]
