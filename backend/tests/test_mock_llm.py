"""Tests for the deterministic mock LLM demo/CI mode."""
import pandas as pd
import pytest

import backend.agent.nodes as nodes
from backend.agent.graph import run_agent
from backend.agent.mock_llm import MockLLM, get_mock_llm
from backend.data.store import store


@pytest.fixture()
def sample_dataset():
    df = pd.DataFrame(
        {
            "region": ["East", "East", "West", "West", "North"],
            "sales": [100, 200, 150, 300, 120],
            "category": ["A", "B", "A", "B", "A"],
        }
    )
    dataset = store.save_dataframe(df, "mock_sample.csv")
    yield dataset.dataset_id
    store._datasets.clear()


def test_mock_llm_interface_matches_nodes_usage():
    mock = MockLLM()
    assert mock.bind_tools([]) is mock
    assert mock.with_structured_output(dict) is mock


def test_run_agent_with_mock_llm_runs_full_workflow(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", get_mock_llm)
    # No singleton reset needed: mock script state is scoped per run (run_id).

    result = run_agent("What are sales by region?", sample_dataset)

    tools_used = [rec["tool"] for rec in result["tool_calls"]]
    assert tools_used == [
        "inspect_dataset",
        "query_dataset",
        "calculate_statistics",
        "get_dimension_values",
        "create_chart",
    ]
    assert all(rec["status"] == "success" for rec in result["tool_calls"])

    # Reviewer exercised the REVISE loop once, then PASSed.
    assert result["review"] == "PASS"
    assert result["revision_count"] == 1
    assert "Need a chart" in result["review_reason"] or "complete and supported" in result["review_reason"]

    assert result["final_report"]
    assert "West" in result["final_report"] or "sales" in result["final_report"].lower()

    # The chart tool produced an ECharts option the frontend can render.
    chart_results = [rec["result"] for rec in result["tool_calls"] if rec["tool"] == "create_chart"]
    assert len(chart_results) == 1
    assert chart_results[0]["chart_type"] == "bar"
    assert "series" in chart_results[0]["option"]


def test_two_consecutive_mock_runs_are_independent(sample_dataset, monkeypatch):
    """The mock LLM singleton must not leak script state across runs.

    Regression test for V1.1: two consecutive independent analyses on the same
    dataset must behave identically — same tool script, same REVISE-once review
    — even though the MockLLM is a process-wide singleton.
    """
    monkeypatch.setattr(nodes, "get_llm", get_mock_llm)

    result1 = run_agent("What are sales by region?", sample_dataset)
    result2 = run_agent("What are sales by region?", sample_dataset)

    expected_tools = [
        "inspect_dataset",
        "query_dataset",
        "calculate_statistics",
        "get_dimension_values",
        "create_chart",
    ]
    assert [rec["tool"] for rec in result1["tool_calls"]] == expected_tools
    assert [rec["tool"] for rec in result2["tool_calls"]] == expected_tools

    # Each run must exercise the REVISE loop exactly once and converge to PASS.
    assert result1["review"] == "PASS"
    assert result2["review"] == "PASS"
    assert result1["revision_count"] == 1
    assert result2["revision_count"] == 1
    assert "complete and supported" in result1["review_reason"]
    assert "complete and supported" in result2["review_reason"]

    # No cross-run contamination in reports or tool traces (duration_ms is
    # timing-dependent and legitimately differs between runs).
    assert "West" in result1["final_report"]
    assert "West" in result2["final_report"]
    assert [
        {k: rec[k] for k in ("tool", "args", "status", "sequence", "call_id")}
        for rec in result1["tool_calls"]
    ] == [
        {k: rec[k] for k in ("tool", "args", "status", "sequence", "call_id")}
        for rec in result2["tool_calls"]
    ]


def test_mock_run_scoped_state_isolated_between_threads(sample_dataset, monkeypatch):
    """Interleaved runs on the same dataset get independent script state."""
    monkeypatch.setattr(nodes, "get_llm", get_mock_llm)

    result1 = run_agent("What are sales by region?", sample_dataset, thread_id="mock-run-a")
    result2 = run_agent("What are sales by region?", sample_dataset, thread_id="mock-run-b")

    assert [rec["tool"] for rec in result1["tool_calls"]] == [
        rec["tool"] for rec in result2["tool_calls"]
    ]
    assert result1["revision_count"] == 1
    assert result2["revision_count"] == 1


def test_same_thread_id_consecutive_mock_runs_are_independent(sample_dataset, monkeypatch):
    """MEDIUM-2 regression: reusing a completed thread_id for a new fresh run
    must not inherit the previous run's mock reviewer state (run_id is fresh
    per fresh run). Both runs must REVISE once and converge to PASS."""
    monkeypatch.setattr(nodes, "get_llm", get_mock_llm)

    result1 = run_agent("What are sales by region?", sample_dataset, thread_id="mock-reuse")
    result2 = run_agent("What are sales by region?", sample_dataset, thread_id="mock-reuse")

    assert result1["run_id"] != result2["run_id"]
    assert result1["revision_count"] == 1
    assert result2["revision_count"] == 1
    assert result1["review"] == "PASS"
    assert result2["review"] == "PASS"
    assert [rec["tool"] for rec in result1["tool_calls"]] == [
        rec["tool"] for rec in result2["tool_calls"]
    ]
