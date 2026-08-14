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
    """One executed tool call with full tracing metadata (V1.1)."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "error"] = "success"
    result: Any = None
    call_id: str = Field(default="", description="Tool call id from the LLM message")
    sequence: int = Field(default=0, description="1-based execution order within the run")
    duration_ms: int = Field(default=0, description="Execution time in milliseconds")
    error: str | None = Field(default=None, description="Error message when status is 'error'")


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, description="Resume/restart an existing checkpoint thread")


class AnalyzeResponse(BaseModel):
    question: str
    dataset_id: str
    thread_id: str = ""
    profile: str
    plan: str
    analysis: str
    # Required and explicit: there is NO default. A missing outcome must be
    # serialized as REVIEW_ERROR by the caller, never invented as PASS.
    review: Literal["PASS", "REVISE", "REVIEW_ERROR"]
    review_reason: str = ""
    final_report: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    chart_options: list[dict[str, Any]] = Field(default_factory=list)
    table: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    datasets: int


class ThreadSnapshot(BaseModel):
    """Checkpoint snapshot of an agent thread (V1.1 checkpoint/resume)."""

    thread_id: str
    completed: bool
    next_nodes: list[str]
    state: dict[str, Any]
