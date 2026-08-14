"""CLI entry point for the DataPilot V1.1 eval suite.

Usage:
    python -m backend.eval.run_eval

Exits 0 when every scenario passes, 1 otherwise.
"""
from __future__ import annotations

from .runner import format_report, run_eval


def main() -> int:
    results = run_eval()
    print(format_report(results))
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
