"""Tests: the reviewer must never fail open into PASS (V1.1 requirement 1).

Covers LLM-absent, LLM-crash, malformed structured output, and routing of the
explicit REVIEW_ERROR state.
"""
import pandas as pd
import pytest
from langchain_core.messages import AIMessage

import backend.agent.nodes as nodes
from backend.agent.graph import run_agent
from backend.agent.nodes import route_after_review
from backend.data.store import store

REVIEWER_MARKER = "strict data analysis reviewer"


def _tool_call(dataset_id: str, call_id: str = "call_1") -> dict:
    return {
        "name": "inspect_dataset",
        "args": {"dataset_id": dataset_id, "max_rows": 5},
        "id": call_id,
        "type": "tool_call",
    }


class FailingReviewerLLM:
    """Well-behaved analyst; reviewer always crashes."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0

    def invoke(self, messages):
        text = "\n".join(getattr(m, "content", "") or "" for m in messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if REVIEWER_MARKER in text.lower():
            raise RuntimeError("simulated LLM outage during review")
        self.analyst_calls += 1
        if self.analyst_calls == 1:
            return AIMessage(content="", tool_calls=[_tool_call(self.dataset_id)])
        return AIMessage(content="The dataset shows expected patterns.")

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self


class GarbageVerdictLLM:
    """Reviewer returns a verdict outside PASS/REVISE."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0

    def invoke(self, messages):
        text = "\n".join(getattr(m, "content", "") or "" for m in messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if REVIEWER_MARKER in text.lower():
            return {"verdict": "MAYBE", "reason": "not sure"}
        self.analyst_calls += 1
        if self.analyst_calls == 1:
            return AIMessage(content="", tool_calls=[_tool_call(self.dataset_id)])
        return AIMessage(content="The dataset shows expected patterns.")

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self


@pytest.fixture()
def sample_dataset():
    df = pd.DataFrame(
        {
            "region": ["East", "West", "East", "West"],
            "sales": [10, 20, 30, 40],
        }
    )
    dataset = store.save_dataframe(df, "review_error_sample.csv")
    yield dataset.dataset_id
    store._datasets.clear()


def test_reviewer_llm_failure_never_produces_pass(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: FailingReviewerLLM(sample_dataset))
    result = run_agent("What are sales by region?", sample_dataset)

    assert result["review"] == "REVIEW_ERROR"
    assert result["review"] != "PASS"
    assert "no PASS" in result["review_reason"]
    assert "failed" in result["review_reason"].lower() or "outage" in result["review_reason"].lower()
    # The workflow still terminates with a report; no revision loop was started.
    assert result["revision_count"] == 0
    assert result["final_report"]


def test_reviewer_invalid_verdict_never_produces_pass(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: GarbageVerdictLLM(sample_dataset))
    result = run_agent("What are sales by region?", sample_dataset)

    assert result["review"] == "REVIEW_ERROR"
    assert result["review"] != "PASS"
    assert "Invalid reviewer verdict" in result["review_reason"]


def test_reviewer_without_llm_never_produces_pass(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: None)
    result = run_agent("What are sales by region?", sample_dataset)

    assert result["review"] == "REVIEW_ERROR"
    assert result["review"] != "PASS"
    assert "not configured" in result["review_reason"]
    assert result["final_report"]


def test_review_error_routes_to_final_not_analyst():
    assert (
        route_after_review({"review": "REVIEW_ERROR", "revision_count": 0, "max_revisions": 2})
        == "final"
    )
    # And it never loops forever: repeated REVIEW_ERROR states do not re-enter analyst.
    assert (
        route_after_review({"review": "REVIEW_ERROR", "revision_count": 99, "max_revisions": 2})
        == "final"
    )
