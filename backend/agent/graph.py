"""LangGraph workflow: profile → planner → analyst ↔ tools → reviewer → final."""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from ..config import get_max_revisions
from .nodes import (
    analyst_node,
    final_node,
    planner_node,
    profile_node,
    reviewer_node,
    route_after_review,
    should_continue,
    tools_node,
)
from .state import AgentState


def build_graph():
    """Build and compile the DataPilot LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # Note: node names must not collide with state keys (LangGraph >= 0.2 enforces this).
    workflow.add_node("profile_dataset", profile_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("tools", tools_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("final", final_node)

    workflow.set_entry_point("profile_dataset")
    workflow.add_edge("profile_dataset", "planner")
    workflow.add_edge("planner", "analyst")
    workflow.add_conditional_edges(
        "analyst",
        should_continue,
        {
            "tools": "tools",
            "reviewer": "reviewer",
        },
    )
    workflow.add_edge("tools", "analyst")
    workflow.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "analyst": "analyst",
            "final": "final",
        },
    )
    workflow.add_edge("final", END)

    return workflow.compile()


def _initial_state(question: str, dataset_id: str) -> dict:
    return {
        "question": question,
        "dataset_id": dataset_id,
        "profile": "",
        "plan": "",
        "analysis": "",
        "review": "",
        "review_reason": "",
        "final_report": "",
        "tool_calls": [],
        "revision_count": 0,
        "max_revisions": get_max_revisions(),
        "messages": [],
    }


def run_agent(question: str, dataset_id: str) -> dict:
    graph = build_graph()
    return graph.invoke(_initial_state(question, dataset_id))


def stream_agent(question: str, dataset_id: str):
    """Yield super-step updates (``{node_name: state_update}``) from the graph.

    Use for live progress: each item is the partial state returned by one node,
    e.g. ``{"tools": {"tool_calls": [...]}}``. Since the state schema has no
    reducers, every node returns the full value for the keys it touches, so a
    consumer can simply accumulate the updates.
    """
    graph = build_graph()
    yield from graph.stream(_initial_state(question, dataset_id), stream_mode="updates")
