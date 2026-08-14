"""Deterministic mock LLM for demos and CI.

Activated with ``DATAPILOT_MOCK_LLM=true``. It drives the LangGraph workflow
through a realistic scripted analysis (inspect -> query -> statistics ->
dimension values -> chart -> answer) and exercises the reviewer REVISE loop
once, so the full UI (tool timeline, table, ECharts, report) can be demoed
without any API key.

This is NOT the production analyst path: the real analyst is an LLM that picks
tools itself. The mock is explicitly opt-in and clearly labeled in the UI flow.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage

_MOCK_INSTANCE: "MockLLM | None" = None


def get_mock_llm() -> "MockLLM":
    """Return the shared mock LLM singleton (per process)."""
    global _MOCK_INSTANCE
    if _MOCK_INSTANCE is None:
        _MOCK_INSTANCE = MockLLM()
    return _MOCK_INSTANCE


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
        self._analyst_step = 0
        self._review_calls = 0

    # -- LLM interface used by the nodes -----------------------------------

    def invoke(self, messages: list[Any]) -> Any:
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
            return self._review_verdict()
        return self._analyst_turn(messages)

    def bind_tools(self, tools: list[Any]) -> "MockLLM":
        # The mock ignores the tool registry; it follows its own script.
        return self

    def with_structured_output(self, schema: Any) -> "MockLLM":
        return self

    # -- Script -------------------------------------------------------------

    def _review_verdict(self) -> dict[str, str]:
        self._review_calls += 1
        if self._review_calls == 1:
            return {"verdict": "REVISE", "reason": "Need a chart to support the findings."}
        return {"verdict": "PASS", "reason": "Analysis is complete and supported."}

    def _analyst_turn(self, messages: list[Any]) -> AIMessage:
        dataset_id = _extract_dataset_id(messages)
        # Build the tool call for the current step. The step advances only when
        # the previous tool result has been consumed (i.e. the last message is
        # not a ToolMessage waiting for a follow-up).
        last = messages[-1] if messages else None
        from langchain_core.messages import ToolMessage

        if isinstance(last, ToolMessage):
            # A tool result just arrived: use it to decide the next step.
            self._analyst_step += 1
            content = last.content or ""
            if "row_count" in content and "region" in content and self._analyst_step == 1:
                self._analyst_step = 2  # inspected -> query
            elif "total_sales" in content:
                self._analyst_step = 3  # queried -> statistics
            elif '"column": "sales"' in content:
                self._analyst_step = 4  # statistics -> dimension values
            elif '"column": "region"' in content and '"values"' in content:
                self._analyst_step = 5  # dimension values -> chart
            elif "chart_type" in content:
                self._analyst_step = 6  # chart done -> final answer
        else:
            self._analyst_step = max(self._analyst_step, 1)

        step = self._analyst_step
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
