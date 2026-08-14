"""Tool: create_chart."""
from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from ..data.store import store
from .base import json_safe, make_tool

ChartType = Literal["bar", "line", "pie", "scatter"]
Aggregation = Literal["count", "sum", "mean", "min", "max"]

# A readable categorical palette for chart series.
_PALETTE = [
    "#2563eb",
    "#16a34a",
    "#f59e0b",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#65a30d",
]


def _base_option(title: str) -> dict:
    return {
        "title": {
            "text": title,
            "left": "center",
            "textStyle": {"fontSize": 14, "fontWeight": 600},
        },
        "color": list(_PALETTE),
    }


def _axis_label_config(count: int) -> dict:
    """Rotate and de-overlap category labels when there are many of them."""
    return {
        "rotate": 45 if count > 8 else 0,
        "hideOverlap": True,
    }


def _round_num(value: Any) -> Any:
    """Round floats to 2 decimals so axis labels stay readable."""
    if isinstance(value, float):
        return round(value, 2)
    return value


class CreateChartArgs(BaseModel):
    dataset_id: str = Field(description="ID of the uploaded dataset")
    chart_type: ChartType = Field(description="Type of chart: bar, line, pie, scatter")
    x: str = Field(description="X-axis / dimension column")
    y: str | None = Field(default=None, description="Y-axis / measure column for bar, line, pie, scatter")
    aggregation: Aggregation = Field(default="count", description="Aggregation for y column")
    title: str = Field(default="", description="Optional chart title")


def _aggregate(df: pd.DataFrame, x: str, y: str | None, agg: Aggregation) -> pd.DataFrame:
    if y is None or agg == "count":
        return df.groupby(x, dropna=False, sort=False).size().reset_index(name="count")
    grouped = df.groupby(x, dropna=False, sort=False)[y]
    if agg == "sum":
        return grouped.sum().reset_index()
    if agg == "mean":
        return grouped.mean().reset_index()
    if agg == "min":
        return grouped.min().reset_index()
    if agg == "max":
        return grouped.max().reset_index()
    return grouped.count().reset_index(name="count")


def create_chart(
    dataset_id: str,
    chart_type: ChartType,
    x: str,
    y: str | None = None,
    aggregation: Aggregation = "count",
    title: str = "",
) -> dict:
    dataset = store.get(dataset_id)
    df = dataset.dataframe
    if x not in df.columns:
        raise KeyError(f"Column '{x}' not found in dataset")
    if y is not None and y not in df.columns:
        raise KeyError(f"Column '{y}' not found in dataset")

    title = title or f"{y or 'count'} by {x}"
    option: dict = _base_option(title)

    if chart_type == "pie":
        grouped = _aggregate(df, x, y, aggregation)
        value_col = y if y is not None and aggregation != "count" else ("count" if "count" in grouped.columns else y)
        data = [
            {"name": json_safe(row[x]), "value": _round_num(json_safe(row[value_col]))}
            for _, row in grouped.iterrows()
        ]
        option.update(
            {
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["38%", "62%"],
                        "center": ["50%", "56%"],
                        "data": data,
                        "label": {"formatter": "{b}\n{d}%"},
                        "itemStyle": {"borderColor": "#fff", "borderWidth": 2},
                    }
                ],
            }
        )
    elif chart_type == "scatter":
        scatter_df = df[[x] + ([y] if y else [])].dropna().head(1000)
        data = [
            [_round_num(json_safe(row[x])), _round_num(json_safe(row[y]))]
            if y
            else [json_safe(row[x]), 0]
            for _, row in scatter_df.iterrows()
        ]
        option.update(
            {
                "tooltip": {"trigger": "item"},
                "grid": {"left": 12, "right": 20, "top": 48, "bottom": 12, "containLabel": True},
                "xAxis": {
                    "type": "category",
                    "name": x,
                    "axisLabel": _axis_label_config(len(data)),
                },
                "yAxis": {"type": "value", "name": y or "count"},
                "series": [{"type": "scatter", "data": data, "symbolSize": 8}],
            }
        )
    else:
        grouped = _aggregate(df, x, y, aggregation)
        value_col = y if y is not None and aggregation != "count" else ("count" if "count" in grouped.columns else y)
        categories = [json_safe(v) for v in grouped[x].tolist()]
        values = [_round_num(json_safe(v)) for v in grouped[value_col].tolist()]
        zoom = len(categories) > 40
        option.update(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {
                    "left": 12,
                    "right": 20,
                    "top": 48,
                    "bottom": 44 if zoom else 12,
                    "containLabel": True,
                },
                "xAxis": {
                    "type": "category",
                    "data": categories,
                    "name": x,
                    "axisLabel": _axis_label_config(len(categories)),
                },
                "yAxis": {"type": "value", "name": value_col},
                "series": [
                    {
                        "type": chart_type,
                        "data": values,
                        "name": value_col,
                        "smooth": chart_type == "line",
                        "showSymbol": len(categories) <= 40,
                        "barMaxWidth": 36,
                    }
                ],
            }
        )
        if zoom:
            # Many categories: allow wheel/drag zoom and a slim bottom slider.
            option["dataZoom"] = [
                {"type": "inside"},
                {"type": "slider", "height": 16, "bottom": 8},
            ]

    return {"chart_type": chart_type, "title": title, "option": option}


create_chart_tool = make_tool(
    name="create_chart",
    description=(
        "Create an ECharts-compatible chart specification from the dataset. "
        "Supported types: bar, line, pie, scatter. Provide x (dimension) and optionally y (measure) with aggregation."
    ),
    args_schema=CreateChartArgs,
    func=create_chart,
)
