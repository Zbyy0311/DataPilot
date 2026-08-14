"""Shared Pydantic schemas for the DataPilot API."""
from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    missing: int
    unique: int | None = None


class DatasetPreview(BaseModel):
    dataset_id: str
    name: str
    row_count: int
    column_count: int
    columns: list[ColumnInfo]
    rows: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "error"] = "success"
    result: Any = None


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)


class AnalyzeResponse(BaseModel):
    question: str
    dataset_id: str
    profile: str
    plan: str
    analysis: str
    review: Literal["PASS", "REVISE"] = "PASS"
    review_reason: str = ""
    final_report: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    chart_options: list[dict[str, Any]] = Field(default_factory=list)
    table: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    datasets: int
