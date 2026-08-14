"""Eval runner: drives the real agent with scripted LLMs and reports results.

The runner fixes the agent limits (``DATAPILOT_MAX_REVISIONS`` /
``DATAPILOT_MAX_TOOL_CALLS``) to the defaults for the duration of the run so
results are deterministic regardless of the host environment.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import pandas as pd
from langchain_core.messages import AIMessage

from backend.agent import nodes
from backend.agent.graph import run_agent
from backend.data.store import store

from .cases import ALL_SCENARIOS, REVIEWER_MARKER, Scenario


def _joined(messages: list[Any]) -> str:
    return "\n".join(getattr(m, "content", "") or "" for m in messages)


def _analysis_from_final_prompt(text: str) -> str:
    """The scripted final report echoes the analysis carried in FINAL_PROMPT."""
    import re

    match = re.search(r"Analysis:\n(.*?)\nReview:", text, re.DOTALL)
    return match.group(1).strip() if match else "Eval final report."


class ScriptedLLM:
    """Deterministic LLM driving the real agent for one scenario run."""

    def __init__(
        self,
        dataset_id: str,
        analyst: Callable[[list[Any], str], AIMessage],
        reviewer: Callable[[str], dict[str, str]],
    ) -> None:
        self.dataset_id = dataset_id
        self.analyst = analyst
        self.reviewer = reviewer

    def invoke(self, messages: list[Any]) -> Any:
        text = _joined(messages)
        if "Profile this dataset" in text:
            return AIMessage(content="Eval profile: dataset summary.")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect\n2. Query\n3. Report")
        if "Write the final report" in text:
            return AIMessage(content=_analysis_from_final_prompt(text))
        if REVIEWER_MARKER in text.lower():
            return self.reviewer(text)
        return self.analyst(messages, self.dataset_id)

    def bind_tools(self, tools: list[Any]) -> "ScriptedLLM":
        return self

    def with_structured_output(self, schema: Any) -> "ScriptedLLM":
        return self


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    failures: list[str]
    duration_ms: int


@contextmanager
def _default_limits() -> Iterator[None]:
    """Pin agent limits to their defaults so eval results are reproducible."""
    keys = ("DATAPILOT_MAX_REVISIONS", "DATAPILOT_MAX_TOOL_CALLS")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ["DATAPILOT_MAX_REVISIONS"] = "2"
    os.environ["DATAPILOT_MAX_TOOL_CALLS"] = "20"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_scenario(scenario: Scenario) -> ScenarioResult:
    """Run one scenario end to end and return its result."""
    import time

    failures: list[str] = []
    started = time.perf_counter()
    dataset = store.save_dataframe(scenario.df, f"eval_{scenario.name}.csv")
    original_get_llm = nodes.get_llm
    result: dict[str, Any] | None = None
    try:
        # Fresh reviewer per run: counter-based reviewers (REVISE once, then
        # PASS) must not leak state across scenarios or across run_eval() calls.
        llm = ScriptedLLM(dataset.dataset_id, scenario.analyst, scenario.reviewer_factory())
        nodes.get_llm = lambda run_id=None: llm
        result = run_agent(scenario.question, dataset.dataset_id)
    except Exception as exc:  # noqa: BLE001 - a crashing run is a failed scenario
        failures.append(f"agent run crashed: {exc!r}")
    finally:
        nodes.get_llm = original_get_llm
        store._datasets.clear()
    duration_ms = int((time.perf_counter() - started) * 1000)

    if result is not None:
        for check in scenario.checks:
            failures.extend(check(result, scenario.df))
    return ScenarioResult(scenario.name, not failures, failures, duration_ms)


def run_eval(scenarios: list[Scenario] | None = None) -> list[ScenarioResult]:
    """Run the full eval suite and return per-scenario results."""
    scenarios = scenarios or ALL_SCENARIOS
    with _default_limits():
        results = [run_scenario(scenario) for scenario in scenarios]
    return results


def format_report(results: list[ScenarioResult]) -> str:
    lines = ["DataPilot V1.1 eval report"]
    lines.append("-" * 60)
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(f"[{status}] {result.name} ({result.duration_ms}ms)")
        for failure in result.failures:
            lines.append(f"      - {failure}")
    lines.append("-" * 60)
    passed = sum(1 for r in results if r.passed)
    lines.append(f"{passed}/{len(results)} scenarios passed")
    return "\n".join(lines)
