"""Tests for the core LangGraph workflow."""
import pandas as pd
import pytest
from langchain_core.messages import AIMessage

import backend.agent.nodes as nodes
from backend.agent.graph import build_graph, run_agent
from backend.agent.nodes import ReviewVerdict, route_after_review, should_continue
from backend.data.store import store


class FakeLLM:
    """A small scripted LLM that exercises the analyst↔tools loop."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0

    def invoke(self, messages):
        text = "\n".join(
            getattr(message, "content", "") or "" for message in messages
        )
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect dataset\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if "reviewer" in text.lower() or "evaluate" in text.lower():
            return ReviewVerdict(verdict="PASS", reason="Analysis is sufficient")

        self.analyst_calls += 1
        if self.analyst_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_dataset",
                        "args": {"dataset_id": self.dataset_id, "max_rows": 5},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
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
    dataset = store.save_dataframe(df, "graph_sample.csv")
    yield dataset.dataset_id
    store._datasets.clear()


def test_build_graph_has_expected_nodes():
    graph = build_graph()
    nodes_in_graph = set(graph.get_graph().nodes.keys())
    assert {"profile_dataset", "planner", "analyst", "tools", "reviewer", "final"} <= nodes_in_graph


def test_should_continue_routes_to_tools_when_tool_calls_present():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "inspect_dataset", "args": {}, "id": "1", "type": "tool_call"}],
            )
        ]
    }
    assert should_continue(state) == "tools"


def test_should_continue_routes_to_reviewer_when_no_tool_calls():
    state = {"messages": [AIMessage(content="done")]}
    assert should_continue(state) == "reviewer"


def test_route_after_review_allows_revise_until_max():
    assert route_after_review({"review": "REVISE", "revision_count": 1, "max_revisions": 2}) == "analyst"
    assert route_after_review({"review": "REVISE", "revision_count": 3, "max_revisions": 2}) == "final"
    assert route_after_review({"review": "PASS", "revision_count": 0, "max_revisions": 2}) == "final"


def test_run_agent_with_fake_llm(sample_dataset, monkeypatch):
    fake_llm = FakeLLM(sample_dataset)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: fake_llm)
    result = run_agent("What are sales by region?", sample_dataset)
    assert result["review"] == "PASS"
    assert result["final_report"]
    assert any(rec["tool"] == "inspect_dataset" for rec in result["tool_calls"])
    assert len(result["tool_calls"]) == 1
