"""Tool: calculate_statistics."""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from ..data.store import store
from .base import json_safe, make_tool

Operation = Literal[
    "count", "nunique", "mean", "median", "min", "max", "std", "sum", "missing"
]


class CalculateStatisticsArgs(BaseModel):
    dataset_id: str = Field(description="ID of the uploaded dataset")
    column: str = Field(description="Column name to analyze")
    operations: list[Operation] = Field(
        default_factory=lambda: ["count", "nunique", "mean", "median", "min", "max", "std", "sum", "missing"],
        description="Statistics to calculate",
    )


def calculate_statistics(dataset_id: str, column: str, operations: list[Operation]) -> dict:
    dataset = store.get(dataset_id)
    if column not in dataset.dataframe.columns:
        raise KeyError(f"Column '{column}' not found in dataset")
    series = dataset.dataframe[column]
    result: dict = {"column": column, "dtype": str(series.dtype)}
    for op in operations:
        try:
            if op == "count":
                value = int(series.count())
            elif op == "nunique":
                value = int(series.nunique(dropna=True))
            elif op == "mean":
                value = float(series.mean()) if pd.api.types.is_numeric_dtype(series) else None
            elif op == "median":
                value = float(series.median()) if pd.api.types.is_numeric_dtype(series) else None
            elif op == "min":
                value = series.min()
            elif op == "max":
                value = series.max()
            elif op == "std":
                value = float(series.std()) if pd.api.types.is_numeric_dtype(series) else None
            elif op == "sum":
                value = float(series.sum()) if pd.api.types.is_numeric_dtype(series) else None
            elif op == "missing":
                value = int(series.isna().sum())
            else:  # pragma: no cover - Literal prevents this at validation time
                value = None
            result[op] = json_safe(value)
        except Exception as exc:  # keep tool robust; a failed statistic should not kill the agent
            result[op] = {"error": str(exc)}
    return result


calculate_statistics_tool = make_tool(
    name="calculate_statistics",
    description=(
        "Calculate descriptive statistics for a column: count, nunique, mean, median, "
        "min, max, std, sum, missing."
    ),
    args_schema=CalculateStatisticsArgs,
    func=calculate_statistics,
)
