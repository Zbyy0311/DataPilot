"""Tool: inspect_dataset."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..data.store import store
from .base import json_safe, make_tool


class InspectDatasetArgs(BaseModel):
    dataset_id: str = Field(description="ID of the uploaded dataset")
    max_rows: int = Field(default=10, ge=1, le=100, description="Number of preview rows to include")


def inspect_dataset(dataset_id: str, max_rows: int = 10) -> dict:
    preview = store.preview(dataset_id, limit=max_rows)
    return {
        "dataset_id": preview.dataset_id,
        "name": preview.name,
        "row_count": preview.row_count,
        "column_count": preview.column_count,
        "columns": [c.model_dump() for c in preview.columns],
        "rows": json_safe(preview.rows),
    }


inspect_dataset_tool = make_tool(
    name="inspect_dataset",
    description=(
        "Inspect the structure and a small preview of an uploaded dataset. "
        "Use this first to understand columns, dtypes, missing values, and sample rows."
    ),
    args_schema=InspectDatasetArgs,
    func=inspect_dataset,
)
