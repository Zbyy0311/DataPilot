"""Base helpers for DataPilot tools."""
from __future__ import annotations

import math
from typing import Any, Callable, TypeVar

import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def make_tool(
    name: str,
    description: str,
    args_schema: type[T],
    func: Callable[..., Any],
) -> StructuredTool:
    return StructuredTool.from_function(
        name=name,
        description=description,
        func=func,
        args_schema=args_schema,
    )


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy values into plain JSON-compatible Python values."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, pd.Series):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return [json_safe(row) for row in value.to_dict(orient="records")]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value
