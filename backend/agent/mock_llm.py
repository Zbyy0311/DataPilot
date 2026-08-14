"""Deterministic mock LLM for demos and CI.

Activated with ``DATAPILOT_MOCK_LLM=true``. It drives the LangGraph workflow
through a realistic scripted analysis (inspect -> query -> statistics ->
dimension values -> chart -> answer) and exercises the reviewer REVISE loop
once, so the full UI (tool timeline, table, ECharts, report) can be demoed
without any API key.

This is NOT the production analyst path: the real analyst is an LLM that picks
tools itself. The mock is explicitly opt-in and clearly labeled in the UI flow.

State isolation (V1.1)
-----------------------
The instance is a process-wide singleton, but it holds **no global mutable
script counters**. The analyst script step is derived functionally from the
conversation history (count of tool results), and the reviewer's per-run call
counter is keyed by ``run_id``. Every analysis run therefore behaves
identically, regardless of how many runs have happened before or whether they
are interleaved: consecutive independent runs never pollute each other.
"""
from __future__ import annotations

import re
import threading
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

_MOCK_INSTANCE: "MockLLM | None" = None


def get_mock_llm(run_id: str | None = None) -> Any:
    """Return the shared mock LLM singleton.

    When ``run_id`` is given, returns a run-scoped wrapper whose reviewer
    counter is isolated to that run (no cross-run state pollution).
    """
    global _MOCK_INSTANCE
    if _MOCK_INSTANCE is None:
        _MOCK_INSTANCE = MockLLM()
    if run_id is None:
        return _MOCK_INSTANCE
    return _RunScopedMock(_MOCK_INSTANCE, run_id)


def _extract_dataset_id(messages: list[Any]) -> str:
    """Pull the dataset id out of the analyst system prompt."""
    for message in messages:
        content = getattr(message, "content", "") or ""
        if isinstance(content, str):
            match = re.search(r"Dataset ID:\s*(\S+)", content)
            if match:
                return match.group(1)
    return ""


class MockLLM:
    """A scripted, result-driven mock of the ChatOpenAI interface used by nodes."""

    def __init__(self) -> None:
        # Reviewer verdict counts per analysis run id. The analyst script is
        # stateless (derived from the message history), so this is the only
        # mutable script state and it is scoped per run.
        self._review_calls: dict[str, int] = {}
        self._lock = threading.Lock()

    # -- LLM interface used by the nodes -----------------------------------

    def invoke(self, messages: list[Any]) -> Any:
        return self._invoke(messages, run_id="_default")

    def bind_tools(self, tools: list[Any]) -> "MockLLM":
        # The mock ignores the tool registry; it follows its own script.
        return self

    def with_structured_output(self, schema: Any) -> "MockLLM":
        return self

    # -- Script -------------------------------------------------------------

    def _invoke(self, messages: list[Any], run_id: str) -> Any:
        text = "\n".join(getattr(m, "content", "") or "" for m in messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Mock profile: dataset summary with 4 columns.")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Query\n3. Chart\n4. Report")
        if "Write the final report" in text:
            return AIMessage(
                content=(
                    "## Findings\n"
                    "West leads total sales, followed by East; North is smallest.\n"
                    "## Conclusion\n"
                    "Sales by region are concentrated in West and East."
                )
            )
        # Match the reviewer by its dedicated prompt header, NOT the bare word
        # "reviewer": the analyst also sees "Reviewer feedback: ..." messages
        # during the REVISE loop and must not be answered with a verdict dict.
        if "strict data analysis reviewer" in text.lower():
            return self._review_verdict(run_id)
        return self._analyst_turn(messages)

    def _review_verdict(self, run_id: str) -> dict[str, str]:
        with self._lock:
            calls = self._review_calls.get(run_id, 0) + 1
            self._review_calls[run_id] = calls
        # First review of a run always asks for a chart (exercises the REVISE
        # loop); every subsequent review of the same run passes.
        if calls == 1:
            return {"verdict": "REVISE", "reason": "Need a chart to support the findings."}
        return {"verdict": "PASS", "reason": "Analysis is complete and supported."}

    def _analyst_turn(self, messages: list[Any]) -> AIMessage:
        dataset_id = _extract_dataset_id(messages)
        # The script step is derived from how many tool results exist in this
        # conversation, so the mock needs no per-run mutable counter and two
        # consecutive runs on the same dataset never pollute each other.
        tool_results = sum(1 for m in messages if isinstance(m, ToolMessage))
        step = tool_results + 1

        calls: list[dict[str, Any]] = []
        if step <= 1:
            calls = [self._call("inspect_dataset", {"dataset_id": dataset_id, "max_rows": 5})]
        elif step == 2:
            calls = [
                self._call(
                    "query_dataset",
                    {
                        "dataset_id": dataset_id,
                        "sql": (
                            "SELECT region, SUM(sales) AS total_sales FROM dataset "
                            "GROUP BY region ORDER BY total_sales DESC"
                        ),
                    },
                )
            ]
        elif step == 3:
            calls = [
                self._call(
                    "calculate_statistics",
                    {"dataset_id": dataset_id, "column": "sales", "operations": ["count", "sum", "mean", "max"]},
                )
            ]
        elif step == 4:
            calls = [self._call("get_dimension_values", {"dataset_id": dataset_id, "column": "region", "limit": 10})]
        elif step == 5:
            calls = [
                self._call(
                    "create_chart",
                    {
                        "dataset_id": dataset_id,
                        "chart_type": "bar",
                        "x": "region",
                        "y": "sales",
                        "aggregation": "sum",
                        "title": "Total sales by region",
                    },
                )
            ]
        else:
            return AIMessage(
                content=(
                    "West has the highest total sales (850), followed by East (710) and "
                    "North (295). Category A and B are roughly balanced overall."
                )
            )

        if not calls:
            return AIMessage(content="Analysis complete.")
        return AIMessage(content="", tool_calls=calls)

    @staticmethod
    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "args": args,
            "id": f"mock_call_{name}",
            "type": "tool_call",
        }


class _RunScopedMock:
    """Delegates every LLM call to the shared singleton with a fixed run id.

    The singleton stays a process-wide cache, but all mutable script state is
    keyed by ``run_id``, so concurrent or consecutive runs are independent.
    """

    def __init__(self, mock: MockLLM, run_id: str) -> None:
        self._mock = mock
        self._run_id = run_id

    def invoke(self, messages: list[Any]) -> Any:
        return self._mock._invoke(messages, run_id=self._run_id)

    def bind_tools(self, tools: list[Any]) -> "_RunScopedMock":
        return self

    def with_structured_output(self, schema: Any) -> "_RunScopedMock":
        return self
