"""Eval scenarios: dataset + question + scripted LLM behavior + checks.

Scenarios are deterministic: the analyst/reviewer are scripted functions, but
the real LangGraph agent, the real tools, and the real DuckDB SQL execution are
exercised end to end. Each scenario's ``checks`` receive the final agent state
and the case DataFrame and return a list of failure strings (empty = pass).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# Reviewer detection marker (shared with the mock LLM): the reviewer prompt
# header, not the bare word "reviewer", so the analyst is never confused.
REVIEWER_MARKER = "strict data analysis reviewer"


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _tool_results(messages: list[Any]) -> int:
    return sum(1 for m in messages if isinstance(m, ToolMessage))


def _sales_df() -> pd.DataFrame:
    """Shared eval dataset: 5 rows, West leads total sales with 450."""
    return pd.DataFrame(
        {
            "region": ["East", "East", "West", "West", "North"],
            "sales": [100, 200, 150, 300, 120],
            "category": ["A", "B", "A", "B", "A"],
        }
    )


SQL_BY_REGION = (
    "SELECT region, SUM(sales) AS total FROM dataset "
    "GROUP BY region ORDER BY total DESC"
)


# --------------------------------------------------------------------------
# Checks (shared)
# --------------------------------------------------------------------------

def check_tool_sequence(result: dict[str, Any], expected: list[str]) -> list[str]:
    tools = [rec["tool"] for rec in result["tool_calls"]]
    if tools != expected:
        return [f"tool sequence {tools!r} != expected {expected!r}"]
    return []


def check_query_sql_correctness(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    """The executed query's rows must match pandas ground truth for the case data."""
    queries = [
        rec for rec in result["tool_calls"]
        if rec["tool"] == "query_dataset" and rec["status"] == "success"
    ]
    if not queries:
        return ["no successful query_dataset call was recorded"]
    rows = queries[0]["result"]["rows"]
    expected = df.groupby("region", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    got = [(row["region"], row["total"]) for row in rows]
    want = [(row.region, int(row.sales)) for row in expected.itertuples()]
    if got != want:
        return [f"SQL rows {got!r} != expected {want!r}"]
    return []


def check_review(result: dict[str, Any], expected: str) -> list[str]:
    if result["review"] != expected:
        return [f"review {result['review']!r} != expected {expected!r}"]
    return []


def check_report_contains(result: dict[str, Any], text: str) -> list[str]:
    lowered = result["final_report"].lower()
    if text.lower() not in lowered:
        return [f"final report does not contain {text!r}"]
    return []


def check_report_excludes(result: dict[str, Any], text: str) -> list[str]:
    lowered = result["final_report"].lower()
    if text.lower() in lowered:
        return [f"final report still contains unsupported claim {text!r}"]
    return []


# --------------------------------------------------------------------------
# Scenario 1: tool selection + SQL correctness
# --------------------------------------------------------------------------

def _s1_analyst(messages: list[Any], dataset_id: str) -> AIMessage:
    results = _tool_results(messages)
    if results == 0:
        return AIMessage(
            content="",
            tool_calls=[_call("inspect_dataset", {"dataset_id": dataset_id, "max_rows": 5}, "s1_inspect")],
        )
    if results == 1:
        return AIMessage(
            content="",
            tool_calls=[_call("query_dataset", {"dataset_id": dataset_id, "sql": SQL_BY_REGION}, "s1_query")],
        )
    return AIMessage(content="West has the highest total sales (450), followed by East (300) and North (120).")


def _s1_reviewer(text: str) -> dict[str, str]:
    return {"verdict": "PASS", "reason": "SQL aggregation answers the question correctly."}


def _s1_checks(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    failures += check_tool_sequence(result, ["inspect_dataset", "query_dataset"])
    failures += check_query_sql_correctness(result, df)
    failures += check_review(result, "PASS")
    failures += check_report_contains(result, "West")
    return failures


# --------------------------------------------------------------------------
# Scenario 2: review / revision loop
# --------------------------------------------------------------------------

def _s2_analyst(messages: list[Any], dataset_id: str) -> AIMessage:
    results = _tool_results(messages)
    last = messages[-1] if messages else None
    if results == 0:
        return AIMessage(
            content="",
            tool_calls=[_call("query_dataset", {"dataset_id": dataset_id, "sql": SQL_BY_REGION}, "s2_query")],
        )
    if results == 1 and isinstance(last, HumanMessage):
        # Reviewer feedback just arrived: add the chart the reviewer asked for.
        return AIMessage(
            content="",
            tool_calls=[_call(
                "create_chart",
                {"dataset_id": dataset_id, "chart_type": "bar", "x": "region", "y": "sales", "aggregation": "sum"},
                "s2_chart",
            )],
        )
    if results == 1:
        # First answer: missing the chart the reviewer will ask for.
        return AIMessage(content="Sales by region: West 450, East 300, North 120.")
    return AIMessage(content="A bar chart of total sales by region supports the findings: West leads with 450.")


def _s2_reviewer_factory() -> Callable[[str], dict[str, str]]:
    calls = {"n": 0}

    def reviewer(text: str) -> dict[str, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"verdict": "REVISE", "reason": "Missing chart to support the findings."}
        return {"verdict": "PASS", "reason": "Chart added; analysis is complete."}

    return reviewer


def _s2_checks(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    failures += check_review(result, "PASS")
    if result["revision_count"] != 1:
        failures.append(f"revision_count {result['revision_count']} != 1")
    if not any(rec["tool"] == "create_chart" and rec["status"] == "success" for rec in result["tool_calls"]):
        failures.append("create_chart was not executed successfully after revision")
    failures += check_report_contains(result, "chart")
    return failures


# --------------------------------------------------------------------------
# Scenario 3: unsupported conclusion rejected
# --------------------------------------------------------------------------

def _s3_analyst(messages: list[Any], dataset_id: str) -> AIMessage:
    results = _tool_results(messages)
    last = messages[-1] if messages else None
    if results == 0:
        return AIMessage(
            content="",
            tool_calls=[_call("query_dataset", {"dataset_id": dataset_id, "sql": SQL_BY_REGION}, "s3_query")],
        )
    if results == 1 and not isinstance(last, HumanMessage):
        # Unsupported claim: the data says West leads, not North.
        return AIMessage(content="North has the highest total sales, followed by East and West.")
    # After reviewer feedback: corrected conclusion.
    return AIMessage(content="West has the highest total sales (450), followed by East (300) and North (120).")


def _s3_reviewer_factory() -> Callable[[str], dict[str, str]]:
    calls = {"n": 0}

    def reviewer(text: str) -> dict[str, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"verdict": "REVISE", "reason": "Conclusion contradicts the data: West has the highest total sales."}
        return {"verdict": "PASS", "reason": "Conclusion now matches the data."}

    return reviewer


def _s3_checks(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    failures += check_query_sql_correctness(result, df)
    failures += check_review(result, "PASS")
    if result["revision_count"] != 1:
        failures.append(f"revision_count {result['revision_count']} != 1")
    failures += check_report_excludes(result, "North has the highest")
    failures += check_report_contains(result, "West has the highest")
    return failures


# --------------------------------------------------------------------------
# Scenario 4: analyst never fixes → loop still terminates
# --------------------------------------------------------------------------

def _s4_analyst(messages: list[Any], dataset_id: str) -> AIMessage:
    return AIMessage(content="North has the highest total sales.")


def _s4_reviewer(text: str) -> dict[str, str]:
    return {"verdict": "REVISE", "reason": "Conclusion is unsupported by the data."}


def _s4_checks(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    # Terminated by the revision cap (revision_count == max_revisions with the
    # strict-< routing), not by an infinite loop.
    if result["revision_count"] != result["max_revisions"]:
        failures.append(
            f"revision_count {result['revision_count']} != max_revisions {result['max_revisions']}"
        )
    failures += check_review(result, "REVISE")
    if result["tool_calls"]:
        failures.append(f"expected no tool calls, got {len(result['tool_calls'])}")
    if not result["final_report"]:
        failures.append("final report is empty")
    return failures


# --------------------------------------------------------------------------
# Scenario 5: reviewer failure never produces PASS
# --------------------------------------------------------------------------

def _s5_analyst(messages: list[Any], dataset_id: str) -> AIMessage:
    results = _tool_results(messages)
    if results == 0:
        return AIMessage(
            content="",
            tool_calls=[_call("query_dataset", {"dataset_id": dataset_id, "sql": SQL_BY_REGION}, "s5_query")],
        )
    return AIMessage(content="West has the highest total sales (450).")


def _s5_reviewer(text: str) -> dict[str, str]:
    raise RuntimeError("simulated reviewer LLM outage")


def _s5_checks(result: dict[str, Any], df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    failures += check_review(result, "REVIEW_ERROR")
    if result["review"] == "PASS":
        failures.append("reviewer failure must never fail open into PASS")
    if "no PASS" not in result["review_reason"]:
        failures.append(f"review_reason does not explain the failure: {result['review_reason']!r}")
    if not result["final_report"]:
        failures.append("final report is empty")
    return failures


# --------------------------------------------------------------------------
# Scenario registry
# --------------------------------------------------------------------------

@dataclass
class Scenario:
    """One eval scenario: dataset + question + scripted LLM + checks.

    ``reviewer_factory`` is called ONCE PER SCENARIO RUN: reviewers that keep
    call counters (e.g. "REVISE once, then PASS") must get fresh state on every
    run so that consecutive ``run_eval()`` calls in one process are identical.
    """

    name: str
    question: str
    df: pd.DataFrame
    analyst: Callable[[list[Any], str], AIMessage]
    reviewer_factory: Callable[[], Callable[[str], dict[str, str]]]
    checks: list[Callable[[dict[str, Any], pd.DataFrame], list[str]]] = field(default_factory=list)


ALL_SCENARIOS: list[Scenario] = [
    Scenario(
        name="tool_selection_and_sql_correctness",
        question="What are total sales by region?",
        df=_sales_df(),
        analyst=_s1_analyst,
        reviewer_factory=lambda: _s1_reviewer,
        checks=[_s1_checks],
    ),
    Scenario(
        name="review_revision_loop",
        question="What are sales by region? Include a chart.",
        df=_sales_df(),
        analyst=_s2_analyst,
        reviewer_factory=_s2_reviewer_factory,
        checks=[_s2_checks],
    ),
    Scenario(
        name="unsupported_conclusion_rejected",
        question="Which region has the highest sales?",
        df=_sales_df(),
        analyst=_s3_analyst,
        reviewer_factory=_s3_reviewer_factory,
        checks=[_s3_checks],
    ),
    Scenario(
        name="unsupported_conclusion_terminates",
        question="Which region has the highest sales?",
        df=_sales_df(),
        analyst=_s4_analyst,
        reviewer_factory=lambda: _s4_reviewer,
        checks=[_s4_checks],
    ),
    Scenario(
        name="reviewer_failure_never_passes",
        question="What are total sales by region?",
        df=_sales_df(),
        analyst=_s5_analyst,
        reviewer_factory=lambda: _s5_reviewer,
        checks=[_s5_checks],
    ),
]
