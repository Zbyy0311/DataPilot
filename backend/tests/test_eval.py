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


def test_run_eval_twice_in_same_process_is_deterministic():
    """LOW regression: reviewer state must be created fresh per scenario run,
    so two consecutive run_eval() calls in one process both pass."""
    first = run_eval()
    second = run_eval()

    assert all(result.passed for result in first), [
        (result.name, result.failures) for result in first if not result.passed
    ]
    assert all(result.passed for result in second), [
        (result.name, result.failures) for result in second if not result.passed
    ]
    assert [result.name for result in first] == [result.name for result in second]
