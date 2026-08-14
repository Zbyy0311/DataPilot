"""Run the V1.1 eval suite inside pytest (requirement 6).

The suite itself lives in ``backend/eval`` and covers tool selection, SQL/result
correctness, review/revision, and unsupported-conclusion scenarios.
"""
from backend.eval.runner import run_eval


def test_eval_suite_all_scenarios_pass():
    results = run_eval()
    failures = [result for result in results if not result.passed]
    detail = "\n".join(
        f"  [{result.name}] {failure}" for result in failures for failure in result.failures
    )
    assert not failures, f"Eval suite failures:\n{detail}"
    assert len(results) >= 4, "eval suite must cover at least 4 scenarios"
