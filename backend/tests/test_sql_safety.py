"""Tests for read-only SQL validation."""
import pytest

from backend.tools.query_dataset import validate_readonly_sql


def test_accepts_simple_select():
    assert validate_readonly_sql("SELECT * FROM dataset") == "SELECT * FROM dataset"


def test_accepts_with_cte():
    sql = "WITH t AS (SELECT region FROM dataset) SELECT region FROM t"
    assert validate_readonly_sql(sql) == sql


def test_accepts_select_with_semicolon_in_string():
    sql = "SELECT ';' AS punct FROM dataset"
    assert validate_readonly_sql(sql) == sql


def test_accepts_select_with_forbidden_word_in_string():
    sql = "SELECT 'drop' AS word FROM dataset"
    assert validate_readonly_sql(sql) == sql


def test_accepts_select_with_forbidden_word_in_comment():
    sql = "SELECT /* drop */ * FROM dataset"
    assert validate_readonly_sql(sql) == sql


def test_accepts_select_with_leading_comment():
    sql = "-- comment\nSELECT * FROM dataset"
    assert validate_readonly_sql(sql) == sql


def test_rejects_insert():
    with pytest.raises(ValueError, match="not allowed"):
        validate_readonly_sql("INSERT INTO dataset VALUES (1)")


def test_rejects_update():
    with pytest.raises(ValueError, match="not allowed"):
        validate_readonly_sql("UPDATE dataset SET sales = 0")


def test_rejects_drop():
    with pytest.raises(ValueError, match="not allowed"):
        validate_readonly_sql("DROP TABLE dataset")


def test_rejects_select_into():
    with pytest.raises(ValueError, match="not allowed"):
        validate_readonly_sql("SELECT * INTO backup FROM dataset")


def test_rejects_multiple_statements():
    with pytest.raises(ValueError, match="single SQL statement"):
        validate_readonly_sql("SELECT * FROM dataset; DROP TABLE dataset")


def test_rejects_non_select_first_keyword():
    with pytest.raises(ValueError, match="read-only"):
        validate_readonly_sql("DELETE FROM dataset")
