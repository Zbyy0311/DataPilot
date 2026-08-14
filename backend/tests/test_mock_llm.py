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
    # Fresh singleton per test to reset the internal step counters.
    get_mock_llm()._analyst_step = 0
    get_mock_llm()._review_calls = 0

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
