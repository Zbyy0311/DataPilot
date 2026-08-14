"""LangGraph agent state definition."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    dataset_id: str
    profile: str
    plan: str
    analysis: str
    review: str
    review_reason: str
    final_report: str
    tool_calls: list[dict[str, Any]]
    revision_count: int
    max_revisions: int
    messages: list[Any]
