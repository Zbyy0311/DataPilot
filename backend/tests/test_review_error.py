"""Tests: the reviewer must never fail open into PASS (V1.1 requirement 1).

Covers LLM-absent, LLM-crash, malformed structured output, and routing of the
explicit REVIEW_ERROR state, plus the serialization-boundary remediation:
no API/SSE/report boundary may default a missing review outcome to PASS.
"""
import json

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

import backend.agent.nodes as nodes
from backend.agent.graph import run_agent
from backend.agent.nodes import final_node, resolve_review_outcome, route_after_review
from backend.data.store import store
from backend.main import _analyze_events, build_analyze_response
from backend.schemas import AnalyzeResponse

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
    # The original malformed verdict must be preserved in the reason (LOW).
    assert "MAYBE" in result["review_reason"]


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


# ---------------------------------------------------------------------------
# MEDIUM-1: serialization boundaries must not default missing review to PASS
# ---------------------------------------------------------------------------

def test_analyze_response_schema_has_no_default_review():
    with pytest.raises(ValidationError):
        AnalyzeResponse(
            question="q",
            dataset_id="d",
            profile="",
            plan="",
            analysis="",
            review_reason="",
            final_report="",
        )


def test_resolve_review_outcome_never_defaults_to_pass():
    review, reason = resolve_review_outcome({})
    assert review == "REVIEW_ERROR"
    assert reason and "no PASS" in reason

    review, reason = resolve_review_outcome({"review": "MAYBE", "review_reason": "hmm"})
    assert review == "REVIEW_ERROR"
    assert "no PASS" in reason

    # Explicit PASS survives; explicit REVIEW_ERROR without reason gets one.
    assert resolve_review_outcome({"review": "PASS"})[0] == "PASS"
    review, reason = resolve_review_outcome({"review": "REVIEW_ERROR"})
    assert review == "REVIEW_ERROR"
    assert reason


def test_build_analyze_response_missing_review_is_review_error():
    response = build_analyze_response(
        "q", "d", {"analysis": "a", "final_report": "r"}, thread_id="t"
    )
    assert response.review == "REVIEW_ERROR"
    assert response.review != "PASS"
    assert "no PASS" in response.review_reason


def test_build_analyze_response_invalid_review_is_review_error():
    response = build_analyze_response(
        "q", "d", {"review": "MAYBE", "review_reason": "hmm", "final_report": "r"}
    )
    assert response.review == "REVIEW_ERROR"
    assert response.review != "PASS"


def test_sse_reviewer_update_without_review_is_review_error(monkeypatch):
    """A reviewer node update that lacks a valid review outcome must not
    serialize as PASS in the SSE stream."""

    def fake_stream(question, dataset_id, thread_id=None):
        yield {"reviewer": {}}

    monkeypatch.setattr("backend.main.stream_agent", fake_stream)
    events = list(_analyze_events("q", "d", None))
    parsed = []
    for event in events:
        assert event.startswith("data: ")
        parsed.append(json.loads(event[len("data: "):]))

    reviews = [e for e in parsed if e["type"] == "review"]
    assert len(reviews) == 1
    assert reviews[0]["review"] == "REVIEW_ERROR"
    assert reviews[0]["review"] != "PASS"
    assert "no PASS" in reviews[0]["reason"]

    done = [e for e in parsed if e["type"] == "done"]
    assert len(done) == 1
    assert done[0]["payload"]["review"] == "REVIEW_ERROR"


def test_final_node_missing_review_never_defaults_pass(monkeypatch):
    # No-LLM report path.
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: None)
    report = final_node({"analysis": "some analysis"})["final_report"]
    assert "Review: REVIEW_ERROR" in report
    assert "Review: PASS" not in report

    # LLM path: the FINAL_PROMPT must carry REVIEW_ERROR, not PASS.
    captured = {}

    class CapturingLLM:
        def invoke(self, messages):
            captured["text"] = "\n".join(getattr(m, "content", "") or "" for m in messages)
            return AIMessage(content="final report")

    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: CapturingLLM())
    final_node({"question": "q", "profile": "p", "analysis": "a"})
    assert "Review: REVIEW_ERROR" in captured["text"]
    assert "Review: PASS" not in captured["text"]
