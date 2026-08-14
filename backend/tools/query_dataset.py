"""Tool: query_dataset (read-only SQL over the uploaded DataFrame via DuckDB)."""
from __future__ import annotations

import re
from typing import Any

import duckdb
from pydantic import BaseModel, Field

from ..data.store import store
from .base import json_safe, make_tool

# Keywords that indicate a statement may mutate data or the database.
_FORBIDDEN_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "attach",
    "detach",
    "copy",
    "export",
    "import",
    "replace",
    "truncate",
    "merge",
    "vacuum",
    "call",
    "prepare",
    "execute",
    "grant",
    "revoke",
    "into",
}

_ALLOWED_FIRST_KEYWORDS = {"select", "with", "values", "explain", "describe", "show", "pragma"}


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Replace string literals and comments with spaces for safety checks."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    while i < n:
        ch = sql[i]
        if in_block_comment:
            if ch == "*" and i + 1 < n and sql[i + 1] == "/":
                in_block_comment = False
                out.append("  ")
                i += 2
            else:
                out.append(" ")
                i += 1
            continue
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append(ch)
            else:
                out.append(" ")
            i += 1
            continue
        if in_single:
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    out.append("  ")
                    i += 2
                    continue
                in_single = False
                out.append(" ")
            else:
                out.append(" ")
            i += 1
            continue
        if in_double:
            if ch == '"':
                if i + 1 < n and sql[i + 1] == '"':
                    out.append("  ")
                    i += 2
                    continue
                in_double = False
                out.append(" ")
            else:
                out.append(" ")
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            in_block_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "'":
            in_single = True
            out.append(" ")
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class QueryDatasetArgs(BaseModel):
    dataset_id: str = Field(description="ID of the uploaded dataset")
    sql: str = Field(description="Read-only SQL SELECT query. Only one statement is allowed.")


def validate_readonly_sql(sql: str) -> str:
    """Return the normalized SQL if it is a safe read-only query, else raise ValueError."""
    if not sql or not sql.strip():
        raise ValueError("SQL query must not be empty")
    stripped = sql.strip().rstrip(";").strip()
    cleaned = _strip_sql_literals_and_comments(stripped)
    if ";" in cleaned:
        raise ValueError("Only a single SQL statement is allowed")
    first_word = cleaned.split(None, 1)[0].lower() if cleaned.split() else ""
    lowered = cleaned.lower()
    if first_word not in _ALLOWED_FIRST_KEYWORDS:
        for keyword in _FORBIDDEN_KEYWORDS:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                raise ValueError(
                    f"Only read-only queries are allowed; SQL keyword '{keyword}' is not allowed in read-only mode"
                )
        raise ValueError("Only read-only queries (SELECT/WITH/VALUES/EXPLAIN/DESCRIBE/SHOW/PRAGMA) are allowed")
    for keyword in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}\b", lowered):
            raise ValueError(
                f"Only read-only queries are allowed; SQL keyword '{keyword}' is not allowed in read-only mode"
            )
    return stripped


def query_dataset(dataset_id: str, sql: str) -> dict[str, Any]:
    safe_sql = validate_readonly_sql(sql)
    dataset = store.get(dataset_id)
    conn = duckdb.connect(database=":memory:")
    try:
        # Keep the query sandboxed to the uploaded in-memory table when possible.
        try:
            conn.execute("SET enable_external_access=false")
        except Exception:  # pragma: no cover - optional DuckDB setting
            pass
        conn.register("dataset", dataset.dataframe)
        result_df = conn.execute(safe_sql).fetchdf()
    finally:
        conn.close()

    rows = result_df.to_dict(orient="records")
    return {
        "columns": [str(c) for c in result_df.columns],
        "rows": json_safe(rows),
        "row_count": len(rows),
        "sql": safe_sql,
    }


query_dataset_tool = make_tool(
    name="query_dataset",
    description=(
        "Run a read-only SQL query against the uploaded dataset using DuckDB. "
        "The table name is 'dataset'. Use standard SQL. Modification statements are rejected."
    ),
    args_schema=QueryDatasetArgs,
    func=query_dataset,
)
