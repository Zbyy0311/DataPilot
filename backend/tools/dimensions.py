"""Tool: get_dimension_values."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..data.store import store
from .base import json_safe, make_tool


class GetDimensionValuesArgs(BaseModel):
    dataset_id: str = Field(description="ID of the uploaded dataset")
    column: str = Field(description="Categorical column to inspect")
    limit: int = Field(default=20, ge=1, le=500, description="Maximum number of unique values to return")


def get_dimension_values(dataset_id: str, column: str, limit: int = 20) -> dict:
    dataset = store.get(dataset_id)
    if column not in dataset.dataframe.columns:
        raise KeyError(f"Column '{column}' not found in dataset")
    series = dataset.dataframe[column].dropna()
    counts = series.value_counts().head(limit)
    values = [
        {"value": json_safe(index), "count": int(count)}
        for index, count in counts.items()
    ]
    return {
        "column": column,
        "total_unique": int(series.nunique()),
        "values": values,
        "limit": limit,
    }


get_dimension_values_tool = make_tool(
    name="get_dimension_values",
    description=(
        "Get the most frequent values of a categorical/dimension column. "
        "Useful for understanding groupings before creating charts or filters."
    ),
    args_schema=GetDimensionValuesArgs,
    func=get_dimension_values,
)
