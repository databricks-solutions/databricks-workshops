"""Warehouse Fit: SQL text handling (comments, literals, fingerprints, replay gate)."""

import pytest

from launchpad.fit import sqltext as q


def test_strip_comments_keeps_strings_intact():
    sql = "SELECT '-- not a comment', /* block */ x -- trailing\nFROM t"
    out = q.strip_comments(sql)
    assert "'-- not a comment'" in out
    assert "block" not in out
    assert "trailing" not in out
    assert "FROM t" in out


def test_strip_comments_handles_escaped_quotes():
    sql = "SELECT 'it''s -- fine', 'a\\'b -- also fine' FROM t"
    assert "fine" in q.strip_comments(sql)
    assert "also fine" in q.strip_comments(sql)


def test_fingerprint_ignores_literals_case_whitespace_and_comments():
    a = q.fingerprint("select * from t where a=1 and b='x' -- hi")
    b = q.fingerprint("SELECT *   FROM t\nWHERE a = 22 AND b = 'zz' /* nocache */")
    assert a == b


def test_fingerprint_distinguishes_shapes():
    assert q.fingerprint("select a from t where x = 1") != q.fingerprint("select a from t where y = 1")
    assert q.fingerprint("select a from t") != q.fingerprint("select a from u")


def test_in_lists_of_any_length_share_a_fingerprint():
    assert q.fingerprint("select * from t where id in (1,2,3)") == q.fingerprint("select * from t where id in (9)")


def test_backtick_identifiers_are_case_insensitive_but_not_literal_replaced():
    n = q.normalize("SELECT `My Col` FROM `Cat`.`Sch`.`Tbl` WHERE n = 5")
    assert "`my col`" in n and "`cat`.`sch`.`tbl`" in n and "n=?" in n


def test_leading_keyword_and_single_statement():
    assert q.leading_keyword("  /* c */ WITH x AS (select 1) select * from x") == "with"
    assert q.leading_keyword("(select 1)") == "select"
    assert q.is_single_statement("select 1;")
    assert not q.is_single_statement("select 1; select 2")
    assert q.is_single_statement("select ';' as semi")  # semicolon inside a literal is fine


@pytest.mark.parametrize(
    "sql, ok",
    [
        ("select * from t", True),
        ("WITH x AS (select 1) select * from x", True),
        ("/* c */ select 1", True),
        ("insert into t select 1", False),
        ("select 1; drop table t", False),
        ("select * from t where x = :param", False),
        ("select * from t where x = ?", False),
        ("select begin, end from t", True),
        ("select * from t where x = 'SHOW TABLES'", True),
        ("", False),
    ],
)
def test_is_replay_safe_gate(sql, ok):
    assert q.is_replay_safe(sql)[0] is ok


def test_replay_gate_rejects_our_own_marked_statement_and_long_text():
    marked = q.with_nocache_marker("select 1", "abc")
    assert q.is_replay_safe(marked) == (False, "launchpad-owned statement")
    assert q.is_replay_safe("select " + "1," * 20000 + "1")[0] is False


def test_nocache_marker_is_a_comment_and_is_stripped_by_fingerprint():
    marked = q.with_nocache_marker("select * from t", "k1")
    assert marked.startswith("/* launchpad:fit k1 */")
    assert q.fingerprint(marked) == q.fingerprint("select * from t")
