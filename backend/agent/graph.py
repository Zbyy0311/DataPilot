"""LangGraph workflow: profile → planner → analyst ↔ tools → reviewer → final.

V1.1: the graph is compiled with an ``InMemorySaver`` checkpointer and runs are
keyed by ``thread_id``, so every super-step is checkpointed and an interrupted
run can be resumed from its last checkpoint. ``run_id`` is generated fresh for
every fresh run (never derived from ``thread_id``) and scopes per-run state
such as the mock LLM's reviewer counters; resume keeps the checkpoint's
original run_id.
"""
from __future__ import annotations

import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from ..config import get_max_iterations, get_max_revisions, get_max_tool_calls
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

# Shared in-memory checkpointer. Module-level on purpose: the compiled graph is
# recreated per run, but checkpoints must survive across runs, so the saver is
# a single process-wide instance (thread-safe in langgraph-checkpoint >= 2.x).
_checkpointer = InMemorySaver()


def get_checkpointer() -> InMemorySaver:
    """Return the shared in-memory checkpointer (V1.1 checkpoint/resume)."""
    return _checkpointer


def build_graph():
    """Build and compile the DataPilot LangGraph workflow with a checkpointer."""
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

    return workflow.compile(checkpointer=_checkpointer)


def _initial_state(question: str, dataset_id: str, thread_id: str | None = None) -> dict:
    # run_id is ALWAYS fresh per fresh run: it scopes per-run state (e.g. the
    # mock LLM's reviewer counters), so reusing a thread_id for a new analysis
    # must never inherit state from the previous run. Resume keeps the
    # checkpoint's original run_id untouched (it lives in the state).
    run_id = uuid.uuid4().hex
    return {
        "question": question,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "thread_id": thread_id or run_id,
        "profile": "",
        "plan": "",
        "analysis": "",
        "review": "",
        "review_reason": "",
        "final_report": "",
        "tool_calls": [],
        "revision_count": 0,
        "max_revisions": get_max_revisions(),
        "max_tool_calls": get_max_tool_calls(),
        "max_iterations": get_max_iterations(),
        "messages": [],
    }


def _config(thread_id: str) -> dict:
    """LangGraph invoke config: thread id for the checkpointer + hard recursion cap."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_max_iterations(),
    }


def run_agent(question: str, dataset_id: str, thread_id: str | None = None) -> dict:
    """Run a fresh analysis on a checkpointed thread.

    A non-None input always starts a new run: with an explicit ``thread_id`` it
    (re)starts on that thread; without one a fresh thread id is generated.
    """
    thread_id = thread_id or uuid.uuid4().hex
    graph = build_graph()
    return graph.invoke(_initial_state(question, dataset_id, thread_id), config=_config(thread_id))


def stream_agent(question: str, dataset_id: str, thread_id: str | None = None):
    """Yield super-step updates (``{node_name: state_update}``) from a fresh run.

    Use for live progress: each item is the partial state returned by one node,
    e.g. ``{"tools": {"tool_calls": [...]}}``. Since the state schema has no
    reducers, every node returns the full value for the keys it touches, so a
    consumer can simply accumulate the updates.
    """
    thread_id = thread_id or uuid.uuid4().hex
    graph = build_graph()
    yield from graph.stream(
        _initial_state(question, dataset_id, thread_id),
        config=_config(thread_id),
        stream_mode="updates",
    )


def resume_agent(thread_id: str) -> dict:
    """Resume a checkpointed thread from its last checkpoint (V1.1).

    Raises ``EmptyInputError`` if the thread has no checkpoint yet; a completed
    thread resumes as a no-op returning its final state.
    """
    graph = build_graph()
    return graph.invoke(None, config=_config(thread_id))


def stream_resume_agent(thread_id: str):
    """Yield super-step updates for the remaining steps of a checkpointed thread."""
    graph = build_graph()
    yield from graph.stream(None, config=_config(thread_id), stream_mode="updates")


def get_thread_snapshot(thread_id: str) -> dict | None:
    """Return the checkpoint snapshot for a thread, or None if it never ran."""
    graph = build_graph()
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.values:
        return None
    return {
        "thread_id": thread_id,
        "completed": not snapshot.next,
        "next_nodes": list(snapshot.next),
        "state": snapshot.values,
    }
