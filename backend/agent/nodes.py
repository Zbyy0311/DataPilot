"""LangGraph node implementations for DataPilot."""
from __future__ import annotations

import json
import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ..config import (
    get_llm_api_key,
    get_llm_base_url,
    get_llm_model,
    get_max_revisions,
    get_max_tool_calls,
    get_mock_llm_enabled,
)
from ..data.store import store
from ..tools.registry import TOOL_MAP, get_tools
from .mock_llm import get_mock_llm
from .prompts import (
    ANALYST_SYSTEM_PROMPT,
    FINAL_PROMPT,
    PLANNER_PROMPT,
    PROFILE_PROMPT,
    REVIEWER_PROMPT,
)
from .state import AgentState


def get_llm(run_id: str | None = None) -> ChatOpenAI | None:
    """Return the configured LLM, or None when no LLM is available.

    When ``DATAPILOT_MOCK_LLM`` is enabled, returns the deterministic mock LLM
    so the whole workflow (tools, charts, revision loop) can run without a key.
    ``run_id`` scopes per-run mock state (see ``agent.mock_llm``).
    """
    if get_mock_llm_enabled():
        return get_mock_llm(run_id)  # type: ignore[return-value]  # MockLLM mimics the interface
    api_key = get_llm_api_key()
    if not api_key:
        return None
    kwargs: dict[str, Any] = {
        "model": get_llm_model(),
        "api_key": api_key,
        "temperature": 0,
    }
    base_url = get_llm_base_url()
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def profile_node(state: AgentState) -> dict[str, Any]:
    dataset_id = state["dataset_id"]
    preview = store.preview(dataset_id, limit=5)
    lines = [
        f"Dataset: {preview.name}",
        f"Dataset ID: {preview.dataset_id}",
        f"Rows: {preview.row_count}, Columns: {preview.column_count}",
        "Columns:",
    ]
    for col in preview.columns:
        lines.append(f"- {col.name} ({col.dtype}, missing={col.missing}, unique={col.unique})")
    lines.append("Preview rows:")
    lines.append(json.dumps(preview.rows, ensure_ascii=False, default=str)[:2000])
    profile = "\n".join(lines)
    llm = get_llm()
    if llm is not None:
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=PROFILE_PROMPT.format(preview=profile)),
                    HumanMessage(content="Profile this dataset."),
                ]
            )
            profile = response.content if isinstance(response.content, str) else profile
        except Exception:
            # If the LLM call fails, fall back to the deterministic profile.
            pass
    return {"profile": profile}


def planner_node(state: AgentState) -> dict[str, Any]:
    default_plan = (
        "1. Inspect the dataset structure.\n"
        "2. Run targeted SQL queries and statistics to answer the question.\n"
        "3. Create one or more charts if useful.\n"
        "4. Summarize findings into a final report."
    )
    llm = get_llm()
    if llm is None:
        return {"plan": default_plan}

    try:
        response = llm.invoke(
            [
                SystemMessage(content=PLANNER_PROMPT.format(question=state["question"], profile=state["profile"])),
                HumanMessage(content="Create the plan."),
            ]
        )
        plan = response.content if isinstance(response.content, str) else default_plan
    except Exception:
        plan = default_plan
    return {"plan": plan}


def analyst_node(state: AgentState) -> dict[str, Any]:
    llm = get_llm(state.get("run_id"))
    if llm is None:
        return {
            "analysis": (
                "LLM is not configured. Set OPENAI_API_KEY to enable the autonomous analyst. "
                "The workflow structure is ready."
            ),
            "messages": [],
        }

    messages = list(state.get("messages") or [])
    if not messages:
        tool_descriptions = "\n".join(
            f"- {tool.name}: {tool.description}" for tool in get_tools()
        )
        messages = [
            SystemMessage(
                content=ANALYST_SYSTEM_PROMPT.format(
                    tool_descriptions=tool_descriptions,
                    profile=state["profile"],
                    dataset_id=state["dataset_id"],
                    plan=state.get("plan", ""),
                    question=state["question"],
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    try:
        bind_tools = getattr(llm, "bind_tools", None)
        model = bind_tools(tools=get_tools()) if bind_tools else llm
        response = model.invoke(messages)
    except Exception as exc:  # noqa: BLE001 - keep workflow alive on LLM errors
        error_message = f"Analysis failed: {exc}"
        return {
            "messages": messages + [AIMessage(content=error_message)],
            "analysis": error_message,
        }
    update: dict[str, Any] = {"messages": messages + [response]}
    if not getattr(response, "tool_calls", None):
        update["analysis"] = response.content if isinstance(response.content, str) else str(response.content)
    return update


def tools_node(state: AgentState) -> dict[str, Any]:
    messages = list(state.get("messages") or [])
    last_message = messages[-1]
    if not isinstance(last_message, AIMessage) or not getattr(last_message, "tool_calls", None):
        return {"messages": messages}

    new_messages = list(messages)
    records = list(state.get("tool_calls") or [])
    max_tool_calls = state.get("max_tool_calls", get_max_tool_calls())
    for tool_call in last_message.tool_calls:
        name = tool_call.get("name", "")
        args = tool_call.get("args", {}) or {}
        call_id = tool_call.get("id") or f"call_{len(records) + 1}"
        sequence = len(records) + 1
        started = time.perf_counter()
        if len(records) >= max_tool_calls:
            # Anti-infinite-loop guard: never execute beyond the cap. The
            # record is still appended (as an error) so the message flow stays
            # consistent and the reviewer sees the abort reason.
            result = {
                "error": (
                    f"Tool call limit reached ({max_tool_calls}); further tool "
                    "execution aborted to prevent an infinite loop"
                )
            }
            status = "error"
        else:
            tool = TOOL_MAP.get(name)
            if tool is None:
                result = {"error": f"Unknown tool: {name}"}
                status = "error"
            else:
                try:
                    result = tool.invoke(args)
                    status = "success"
                except Exception as exc:  # noqa: BLE001 - keep agent alive on tool errors
                    result = {"error": str(exc)}
                    status = "error"
        duration_ms = int((time.perf_counter() - started) * 1000)
        error = str(result.get("error")) if isinstance(result, dict) and result.get("error") else None
        records.append(
            {
                "tool": name,
                "args": args,
                "status": status,
                "result": result,
                "call_id": call_id,
                "sequence": sequence,
                "duration_ms": duration_ms,
                "error": error,
            }
        )
        new_messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=call_id,
            )
        )
    return {"messages": new_messages, "tool_calls": records}


class ReviewVerdict(BaseModel):
    verdict: Literal["PASS", "REVISE"]
    reason: str = Field(description="Reason for the review decision")


VALID_REVIEW_OUTCOMES = {"PASS", "REVISE", "REVIEW_ERROR"}


def resolve_review_outcome(state: dict[str, Any]) -> tuple[str, str]:
    """Return ``(review, reason)`` from agent state — never defaulting to PASS.

    Serialization-boundary guard (V1.1 remediation): a missing or invalid
    review outcome resolves to REVIEW_ERROR with an explanatory reason. Only an
    explicit PASS in the state may serialize as PASS.
    """
    review = state.get("review")
    reason = state.get("review_reason") or ""
    if review in VALID_REVIEW_OUTCOMES:
        if review == "REVIEW_ERROR" and not reason:
            reason = "No review reason recorded; no PASS is issued without review."
        return review, reason
    if review is None:
        return "REVIEW_ERROR", reason or "Review outcome missing from agent state; no PASS is issued."
    if reason:
        return "REVIEW_ERROR", (
            f"Invalid review outcome {review!r}; no PASS is issued. Original reason: {reason}"
        )
    return "REVIEW_ERROR", f"Invalid review outcome {review!r}; no PASS is issued."


def reviewer_node(state: AgentState) -> dict[str, Any]:
    llm = get_llm(state.get("run_id"))
    if llm is None:
        # No fail-open: without a reviewer LLM we cannot verify the analysis,
        # so the explicit REVIEW_ERROR state is returned instead of PASS.
        return {
            "review": "REVIEW_ERROR",
            "review_reason": "Reviewer LLM is not configured; no PASS is issued without review.",
            "revision_count": state.get("revision_count", 0),
        }

    tool_calls_text = json.dumps(state.get("tool_calls") or [], ensure_ascii=False, default=str)
    prompt = REVIEWER_PROMPT.format(
        question=state["question"],
        profile=state["profile"],
        analysis=state.get("analysis", ""),
        tool_calls=tool_calls_text,
    )
    try:
        structured_llm = llm.with_structured_output(ReviewVerdict)
        verdict = structured_llm.invoke([HumanMessage(content=prompt)])
        if isinstance(verdict, dict):
            review = verdict.get("verdict")
            reason = verdict.get("reason", "")
        else:
            review = verdict.verdict
            reason = verdict.reason
        if review not in {"PASS", "REVISE"}:
            raw_verdict = review
            review = "REVIEW_ERROR"
            reason = (
                f"Invalid reviewer verdict {raw_verdict!r}; no PASS is issued on malformed output."
            )
    except Exception as exc:  # noqa: BLE001 - reviewer failure must never fail open
        review = "REVIEW_ERROR"
        reason = f"Reviewer LLM call failed ({exc}); no PASS is issued on reviewer failure."

    revision_count = state.get("revision_count", 0)
    update: dict[str, Any] = {
        "review": review,
        "review_reason": reason,
        "revision_count": revision_count,
    }
    if review == "REVISE":
        revision_count += 1
        update["revision_count"] = revision_count
        messages = list(state.get("messages") or [])
        messages.append(
            HumanMessage(
                content=f"Reviewer feedback: {reason}. Please revise your analysis if needed."
            )
        )
        update["messages"] = messages
    return update


def final_node(state: AgentState) -> dict[str, Any]:
    llm = get_llm()
    analysis = state.get("analysis", "")
    # No default PASS: a missing/invalid review outcome must surface as
    # REVIEW_ERROR in the report path as well.
    review, review_reason = resolve_review_outcome(state)
    if llm is None:
        tool_summary = "\n".join(
            f"- {rec['tool']} -> {rec['status']}" for rec in state.get("tool_calls") or []
        )
        report = (
            f"## Analysis\n{analysis}\n\n"
            f"## Tool calls\n{tool_summary or 'None'}\n\n"
            f"Review: {review} - {review_reason}"
        )
        return {"final_report": report}

    try:
        response = llm.invoke(
            [
                SystemMessage(
                    content=FINAL_PROMPT.format(
                        question=state["question"],
                        profile=state["profile"],
                        analysis=analysis,
                        review=review,
                        review_reason=review_reason,
                    )
                ),
                HumanMessage(content="Write the final report."),
            ]
        )
        report = response.content if isinstance(response.content, str) else analysis
    except Exception:
        report = analysis or "Final report could not be generated."
    return {"final_report": report}


def should_continue(state: AgentState) -> str:
    messages = state.get("messages") or []
    if messages and getattr(messages[-1], "tool_calls", None):
        # Anti-infinite-loop guard: once the tool call cap is reached, stop
        # executing tools and force review even if the analyst asks for more.
        if len(state.get("tool_calls") or []) >= state.get("max_tool_calls", get_max_tool_calls()):
            return "reviewer"
        return "tools"
    return "reviewer"


def route_after_review(state: AgentState) -> str:
    # REVISE loops back only while revision_count < max_revisions; PASS and
    # REVIEW_ERROR (reviewer failure) both terminate at final — a failed
    # reviewer can never produce PASS and never loops forever.
    if state.get("review") == "REVISE" and state.get("revision_count", 0) < state.get("max_revisions", get_max_revisions()):
        return "analyst"
    return "final"
