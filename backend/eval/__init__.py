"""Minimal eval suite for DataPilot V1.1 (see ``backend/eval/README`` usage).

Coverage areas (requirement 6):
- tool selection: the agent picks the expected tools in the expected order;
- SQL / result correctness: query_dataset rows match ground truth computed from
  the case dataset;
- review / revision: the reviewer REVISE loop runs and converges to PASS;
- unsupported conclusion: conclusions contradicting the data are rejected, and
  the run terminates even when the analyst never fixes them.
- reviewer failure: a failing reviewer produces REVIEW_ERROR, never PASS.
"""
from __future__ import annotations

from .cases import ALL_SCENARIOS, Scenario
from .runner import ScenarioResult, run_eval, run_scenario

__all__ = [
    "ALL_SCENARIOS",
    "Scenario",
    "ScenarioResult",
    "run_eval",
    "run_scenario",
]
