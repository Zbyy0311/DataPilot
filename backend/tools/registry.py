"""Central tool registry."""
from __future__ import annotations

from langchain_core.tools import BaseTool

from .charts import create_chart_tool
from .dimensions import get_dimension_values_tool
from .inspect_dataset import inspect_dataset_tool
from .query_dataset import query_dataset_tool
from .statistics import calculate_statistics_tool

ALL_TOOLS: list[BaseTool] = [
    inspect_dataset_tool,
    query_dataset_tool,
    calculate_statistics_tool,
    get_dimension_values_tool,
    create_chart_tool,
]

TOOL_MAP = {tool.name: tool for tool in ALL_TOOLS}


def get_tools() -> list[BaseTool]:
    return list(ALL_TOOLS)
