"""Offline tests for the SQL gate (api.router.valid_sql). No database, no API keys —
this locks in the guarantee that only single read-only SELECTs over allow-listed
tables ever reach run_sql (which additionally executes on a read-only connection
with a statement timeout).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.router import valid_sql


def test_accepts_plain_select():
    assert valid_sql("SELECT address FROM buildings")


def test_accepts_join_over_allowlisted_tables():
    assert valid_sql(
        "SELECT b.address, s.price FROM buildings b "
        "JOIN r_sales s ON s.bbl = b.bbl ORDER BY s.price DESC"
    )


def test_accepts_trailing_semicolon_only():
    assert valid_sql("SELECT address FROM buildings;")


def test_rejects_non_select():
    assert not valid_sql("UPDATE buildings SET address = 'x'")
    assert not valid_sql("DELETE FROM r_sales")
    assert not valid_sql("DROP TABLE buildings")


def test_rejects_stacked_statements():
    assert not valid_sql("SELECT 1; DROP TABLE buildings")


def test_rejects_write_keywords_anywhere():
    # a CTE that hides a write still trips the forbidden-keyword gate
    assert not valid_sql(
        "WITH x AS (DELETE FROM r_sales RETURNING *) SELECT * FROM x"
    )
    assert not valid_sql("SELECT * INTO evil FROM buildings")


def test_rejects_tables_outside_allowlist():
    assert not valid_sql("SELECT * FROM users")
    assert not valid_sql("SELECT tablename FROM pg_catalog")
    assert not valid_sql(
        "SELECT b.address FROM buildings b JOIN secret_table s ON s.id = b.id"
    )


def test_case_insensitive():
    assert valid_sql("select address from BUILDINGS")
    assert not valid_sql("Insert Into buildings VALUES (1)")
