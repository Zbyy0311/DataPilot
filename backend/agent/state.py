"""LangGraph agent state definition."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

# Review outcomes. REVIEW_ERROR is an explicit non-PASS state used whenever the
# reviewer cannot produce a verdict (LLM unavailable, structured-output failure,
# invalid verdict): the agent must never fail open into PASS.
ReviewOutcome = Literal["PASS", "REVISE", "REVIEW_ERROR"]


class AgentState(TypedDict, total=False):
    question: str
    dataset_id: str
    # Fresh per run (never reused): scopes per-run state such as mock LLM
    # reviewer counters. Resume keeps the checkpoint's original run_id.
    run_id: str
    # Checkpointer thread id; may be shared by consecutive fresh runs.
    thread_id: str
    profile: str
    plan: str
    analysis: str
    review: ReviewOutcome
    review_reason: str
    final_report: str
    # Cumulative, execution-ordered tool trace with tracing metadata
    # (call_id / sequence / duration_ms / error).
    tool_calls: list[dict[str, Any]]
    revision_count: int
    max_revisions: int
    max_tool_calls: int
    max_iterations: int
    messages: list[Any]
