"""Tests: anti-infinite-loop limits, tool trace metadata, checkpoint/resume.

V1.1 requirements 3, 4 and 5:
- explicit max tool-call cap terminates a runaway analyst;
- tool records carry call_id / sequence / duration_ms / error;
- InMemorySaver checkpointer with thread_id: snapshots, resume after a
  mid-run interruption, restart-on-same-thread, and thread isolation.
"""
import pandas as pd
import pytest
from langchain_core.messages import AIMessage

import backend.agent.nodes as nodes
from backend.agent.graph import (
    get_thread_snapshot,
    resume_agent,
    run_agent,
)
from backend.agent.mock_llm import get_mock_llm
from backend.data.store import store

REVIEWER_MARKER = "strict data analysis reviewer"


class FatalInterrupt(BaseException):
    """Simulates a hard mid-run interruption (not caught by node error handlers)."""


def _tool_call(dataset_id: str, name: str = "inspect_dataset", call_id: str = "call_x") -> dict:
    return {"name": name, "args": {"dataset_id": dataset_id, "max_rows": 5}, "id": call_id, "type": "tool_call"}


class LoopLLM:
    """Analyst that always requests more tools — must be stopped by the cap."""

    def __init__(self, dataset_id: str, calls_per_turn: int = 3):
        self.dataset_id = dataset_id
        self.calls_per_turn = calls_per_turn

    def invoke(self, messages):
        text = "\n".join(getattr(m, "content", "") or "" for m in messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if REVIEWER_MARKER in text.lower():
            return {"verdict": "PASS", "reason": "Sufficient"}
        return AIMessage(
            content="",
            tool_calls=[_tool_call(self.dataset_id, call_id=f"loop_{i}") for i in range(self.calls_per_turn)],
        )

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self


class CrashingLLM:
    """Analyst that hard-crashes on a given call, then behaves normally."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0
        self.crash_on_call = 3  # set to None to disable

    def invoke(self, messages):
        text = "\n".join(getattr(m, "content", "") or "" for m in messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if REVIEWER_MARKER in text.lower():
            return {"verdict": "PASS", "reason": "Sufficient"}
        self.analyst_calls += 1
        if self.crash_on_call is not None and self.analyst_calls == self.crash_on_call:
            raise FatalInterrupt("simulated hard crash mid-run")
        if self.analyst_calls == 1:
            return AIMessage(content="", tool_calls=[_tool_call(self.dataset_id, call_id="crash_1")])
        return AIMessage(
            content="",
            tool_calls=[_tool_call(self.dataset_id, name="query_dataset", call_id="crash_2")],
        )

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
    dataset = store.save_dataframe(df, "reliability_sample.csv")
    yield dataset.dataset_id
    store._datasets.clear()


# ---------------------------------------------------------------------------
# Requirement 3: max tool-call / iteration limit
# ---------------------------------------------------------------------------

def test_tool_call_limit_stops_runaway_analyst(sample_dataset, monkeypatch):
    monkeypatch.setenv("DATAPILOT_MAX_TOOL_CALLS", "5")
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: LoopLLM(sample_dataset, calls_per_turn=3))

    result = run_agent("What are sales by region?", sample_dataset)

    records = result["tool_calls"]
    # 5 executed, then the remaining call of the crossing batch is aborted.
    assert len(records) == 6
    executed = [r for r in records if r["status"] == "success"]
    aborted = [r for r in records if r["status"] == "error"]
    assert len(executed) == 5
    assert len(aborted) == 1
    assert aborted[0]["error"] and "limit" in aborted[0]["error"]
    # The run still terminates cleanly with a review and a report.
    assert result["review"] == "PASS"
    assert result["final_report"]


def test_loop_terminates_with_default_cap(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: LoopLLM(sample_dataset, calls_per_turn=2))
    result = run_agent("What are sales by region?", sample_dataset)
    assert len(result["tool_calls"]) == 20  # default DATAPILOT_MAX_TOOL_CALLS
    assert result["review"] == "PASS"


# ---------------------------------------------------------------------------
# Requirement 4: tool trace metadata
# ---------------------------------------------------------------------------

def test_tool_trace_has_call_id_sequence_duration_error(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", get_mock_llm)
    result = run_agent("What are sales by region?", sample_dataset)

    records = result["tool_calls"]
    assert len(records) == 5
    for index, rec in enumerate(records):
        assert rec["call_id"], f"record {index} missing call_id"
        assert rec["sequence"] == index + 1
        assert isinstance(rec["duration_ms"], int) and rec["duration_ms"] >= 0
        assert rec["status"] == "success"
        assert rec["error"] is None
    assert [rec["sequence"] for rec in records] == list(range(1, 6))


def test_tool_trace_error_record_carries_error_message(sample_dataset, monkeypatch):
    class BadToolLLM:
        def __init__(self, dataset_id: str):
            self.dataset_id = dataset_id
            self.analyst_calls = 0

        def invoke(self, messages):
            text = "\n".join(getattr(m, "content", "") or "" for m in messages)
            if "Profile this dataset" in text:
                return AIMessage(content="p")
            if "Create the plan" in text:
                return AIMessage(content="plan")
            if "Write the final report" in text:
                return AIMessage(content="report")
            if REVIEWER_MARKER in text.lower():
                return {"verdict": "PASS", "reason": "ok"}
            self.analyst_calls += 1
            if self.analyst_calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "no_such_tool",
                            "args": {},
                            "id": "bad_call",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="done")

        def with_structured_output(self, schema):
            return self

        def bind_tools(self, tools):
            return self

    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: BadToolLLM(sample_dataset))
    result = run_agent("What are sales by region?", sample_dataset)

    record = result["tool_calls"][0]
    assert record["status"] == "error"
    assert record["error"] and "Unknown tool" in record["error"]
    assert record["call_id"] == "bad_call"
    assert record["sequence"] == 1


# ---------------------------------------------------------------------------
# Requirement 5: checkpointer / thread_id / resume
# ---------------------------------------------------------------------------

def test_run_agent_returns_thread_id_and_snapshot(sample_dataset, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: CrashingLLM(sample_dataset))
    result = run_agent("What are sales by region?", sample_dataset, thread_id="thread-ok")

    assert result["thread_id"] == "thread-ok"
    snapshot = get_thread_snapshot("thread-ok")
    assert snapshot is not None
    assert snapshot["thread_id"] == "thread-ok"
    assert snapshot["completed"] is True
    assert snapshot["next_nodes"] == []
    assert snapshot["state"]["question"] == "What are sales by region?"


def test_resume_after_mid_run_interruption(sample_dataset, monkeypatch):
    llm = CrashingLLM(sample_dataset)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: llm)

    with pytest.raises(FatalInterrupt):
        run_agent("What are sales by region?", sample_dataset, thread_id="thread-crash")

    # The interrupted thread keeps its checkpoint with work still pending.
    snapshot = get_thread_snapshot("thread-crash")
    assert snapshot is not None
    assert snapshot["completed"] is False
    assert "analyst" in snapshot["next_nodes"] or "tools" in snapshot["next_nodes"]
    assert len(snapshot["state"].get("tool_calls") or []) == 2  # inspect + query ran

    # Resume from the checkpoint: the run completes without redoing earlier work.
    llm.crash_on_call = None
    result = resume_agent("thread-crash")
    assert result["review"] == "PASS"
    assert result["final_report"]
    assert len(result["tool_calls"]) >= 2

    snapshot_after = get_thread_snapshot("thread-crash")
    assert snapshot_after["completed"] is True


def test_same_thread_id_restarts_fresh_run(sample_dataset, monkeypatch):
    llm = CrashingLLM(sample_dataset)
    llm.crash_on_call = None
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: llm)

    run_agent("first question", sample_dataset, thread_id="thread-restart")
    result = run_agent("second question", sample_dataset, thread_id="thread-restart")

    assert result["question"] == "second question"
    snapshot = get_thread_snapshot("thread-restart")
    assert snapshot["state"]["question"] == "second question"


def test_threads_are_isolated(sample_dataset, monkeypatch):
    llm = CrashingLLM(sample_dataset)
    llm.crash_on_call = None
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: llm)

    run_agent("question A", sample_dataset, thread_id="thread-a")
    run_agent("question B", sample_dataset, thread_id="thread-b")

    assert get_thread_snapshot("thread-a")["state"]["question"] == "question A"
    assert get_thread_snapshot("thread-b")["state"]["question"] == "question B"


def test_unknown_thread_has_no_snapshot_and_cannot_resume():
    assert get_thread_snapshot("does-not-exist") is None
    with pytest.raises(Exception):
        resume_agent("does-not-exist")


# ---------------------------------------------------------------------------
# MEDIUM-2: thread_id and run_id are separate
# ---------------------------------------------------------------------------

def test_fresh_runs_on_same_thread_get_new_run_ids(sample_dataset, monkeypatch):
    """run_id is per-run state scope: reusing a thread_id for a new analysis
    must generate a fresh run_id instead of inheriting the previous one."""
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: CrashingLLM(sample_dataset))

    result1 = run_agent("What are sales by region?", sample_dataset, thread_id="shared-thread")
    result2 = run_agent("What are sales by region?", sample_dataset, thread_id="shared-thread")

    assert result1["thread_id"] == result2["thread_id"] == "shared-thread"
    assert result1["run_id"] != result2["run_id"]


def test_resume_keeps_checkpoint_run_id(sample_dataset, monkeypatch):
    """Resume must continue the original run's identity (run_id), not mint a
    new one: mock reviewer state keyed by run_id stays coherent across resume."""
    llm = CrashingLLM(sample_dataset)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: llm)

    with pytest.raises(FatalInterrupt):
        run_agent("What are sales by region?", sample_dataset, thread_id="thread-runid")

    snapshot = get_thread_snapshot("thread-runid")
    assert snapshot is not None
    original_run_id = snapshot["state"]["run_id"]
    assert original_run_id

    llm.crash_on_call = None
    result = resume_agent("thread-runid")
    assert result["run_id"] == original_run_id
