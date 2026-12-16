"""Unit tests for the pure (no-network) helpers in launchpad.lakebase."""

from launchpad import lakebase, naming


def test_resource_names_follow_contract_6_3():
    assert lakebase.branch_name("e2e-quickstart-db") == "projects/e2e-quickstart-db/branches/production"
    assert lakebase.endpoint_name("e2e-quickstart-db") == (
        "projects/e2e-quickstart-db/branches/production/endpoints/primary")
    assert lakebase.database_resource("e2e-quickstart-db") == (
        "projects/e2e-quickstart-db/branches/production/databases/databricks-postgres")


def test_default_database_is_the_builtin_one():
    # CONTRACTS 6.3: database `databricks_postgres` (built-in), not a custom `launchpad` database.
    assert naming.LAKEBASE_DATABASE == "databricks_postgres"


def test_synced_table_resource_is_top_level():
    assert lakebase.synced_table_resource("my_catalog.lpdev.gold_customer_360_lakebase") == (
        "synced_tables/my_catalog.lpdev.gold_customer_360_lakebase")


def test_pg_table_name():
    assert lakebase.pg_table_name("launchpad", "gold_customer_360_lakebase") == "launchpad.gold_customer_360_lakebase"


def test_ddl_is_idempotent_and_covers_both_app_tables():
    stmts = lakebase.ddl_statements()
    joined = "\n".join(stmts)
    # the tables live in Postgres's default schema (public): no schema DDL, unqualified names
    assert "SCHEMA" not in joined.upper() and "ops." not in joined
    assert joined.count("CREATE TABLE IF NOT EXISTS") == 2 and len(stmts) == 2
    assert "CREATE TABLE IF NOT EXISTS app_orders (" in joined and "CREATE TABLE IF NOT EXISTS inventory (" in joined
    assert "PRIMARY KEY (store_id, product_id)" in joined
    assert "NUMERIC(12, 2)" in joined and "TIMESTAMPTZ" in joined


def test_inventory_on_hand_is_deterministic_and_bounded():
    vals = [lakebase.inventory_on_hand(s, p) for s in ("S001", "S002") for p in ("P00001", "P00002", "P00003")]
    assert all(0 <= v <= 200 for v in vals)
    assert vals == [lakebase.inventory_on_hand(s, p) for s in ("S001", "S002") for p in ("P00001", "P00002", "P00003")]
    assert len(set(vals)) > 1


def test_inventory_rows_cover_every_store_product_pair():
    rows = lakebase.inventory_rows(["S001", "S002", "S003"], ["P1", "P2"])
    assert len(rows) == 6
    assert {(r[0], r[1]) for r in rows} == {(s, p) for s in ("S001", "S002", "S003") for p in ("P1", "P2")}
    assert all(r[3] == 0 for r in rows)


def test_app_grants_are_limited_to_the_two_app_tables():
    stmts = lakebase.app_grant_statements("app-sp", "e2e_quickstart_launchpad")
    assert stmts[0] == 'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE app_orders, inventory TO "app-sp"'
    assert not any("ALL TABLES IN SCHEMA public" in x or "SCHEMA ops" in x for x in stmts)
    assert 'GRANT USAGE ON SCHEMA "e2e_quickstart_launchpad" TO "app-sp"' in stmts
