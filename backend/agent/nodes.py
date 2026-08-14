"""LangGraph node implementations for DataPilot."""
from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ..config import (
    get_llm_api_key,
    get_llm_base_url,
    get_llm_model,
    get_max_revisions,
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


def get_llm() -> ChatOpenAI | None:
    """Return the configured LLM, or None when no LLM is available.

    When ``DATAPILOT_MOCK_LLM`` is enabled, returns the deterministic mock LLM
    so the whole workflow (tools, charts, revision loop) can run without a key.
    """
    if get_mock_llm_enabled():
        return get_mock_llm()  # type: ignore[return-value]  # MockLLM mimics the interface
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
    llm = get_llm()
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
    for tool_call in last_message.tool_calls:
        name = tool_call.get("name", "")
        args = tool_call.get("args", {}) or {}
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
        records.append(
            {
                "tool": name,
                "args": args,
                "status": status,
                "result": result,
            }
        )
        new_messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=tool_call.get("id") or f"call_{len(records)}",
            )
        )
    return {"messages": new_messages, "tool_calls": records}


class ReviewVerdict(BaseModel):
    verdict: Literal["PASS", "REVISE"]
    reason: str = Field(description="Reason for the review decision")


def reviewer_node(state: AgentState) -> dict[str, Any]:
    llm = get_llm()
    if llm is None:
        return {
            "review": "PASS",
            "review_reason": "No LLM configured; automatic pass.",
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
            review = verdict["verdict"]
            reason = verdict["reason"]
        else:
            review = verdict.verdict
            reason = verdict.reason
    except Exception:
        review = "PASS"
        reason = "Reviewer LLM call failed; automatic pass."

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
    if llm is None:
        tool_summary = "\n".join(
            f"- {rec['tool']} -> {rec['status']}" for rec in state.get("tool_calls") or []
        )
        report = (
            f"## Analysis\n{analysis}\n\n"
            f"## Tool calls\n{tool_summary or 'None'}\n\n"
            f"Review: {state.get('review', 'PASS')} - {state.get('review_reason', '')}"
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
                        review=state.get("review", "PASS"),
                        review_reason=state.get("review_reason", ""),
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
        return "tools"
    return "reviewer"


def route_after_review(state: AgentState) -> str:
    if state.get("review") == "REVISE" and state.get("revision_count", 0) <= state.get("max_revisions", get_max_revisions()):
        return "analyst"
    return "final"
