"""Tests for DataPilot data tools."""
import pandas as pd
import pytest

from backend.data.store import store
from backend.tools.charts import create_chart
from backend.tools.dimensions import get_dimension_values
from backend.tools.inspect_dataset import inspect_dataset
from backend.tools.query_dataset import query_dataset
from backend.tools.statistics import calculate_statistics


@pytest.fixture()
def sample_dataset():
    df = pd.DataFrame(
        {
            "region": ["East", "East", "West", "West", "North"],
            "sales": [100, 200, 150, 300, 120],
            "category": ["A", "B", "A", "B", "A"],
        }
    )
    dataset = store.save_dataframe(df, "sample.csv")
    yield dataset.dataset_id
    # Keep in-memory store isolated per test.
    store._datasets.clear()


def test_inspect_dataset(sample_dataset):
    result = inspect_dataset(sample_dataset, max_rows=3)
    assert result["row_count"] == 5
    assert result["column_count"] == 3
    assert len(result["rows"]) == 3
    assert {c["name"] for c in result["columns"]} == {"region", "sales", "category"}


def test_query_dataset_readonly(sample_dataset):
    result = query_dataset(sample_dataset, "SELECT region, SUM(sales) AS total FROM dataset GROUP BY region ORDER BY total DESC")
    assert result["row_count"] == 3
    assert result["columns"] == ["region", "total"]
    assert result["rows"][0]["region"] == "West"


def test_query_dataset_rejects_modification(sample_dataset):
    with pytest.raises(ValueError, match="not allowed"):
        query_dataset(sample_dataset, "DROP TABLE dataset")


def test_calculate_statistics(sample_dataset):
    result = calculate_statistics(sample_dataset, "sales", ["count", "sum", "mean", "max"])
    assert result["count"] == 5
    assert result["sum"] == 870
    assert result["mean"] == 174
    assert result["max"] == 300


def test_get_dimension_values(sample_dataset):
    result = get_dimension_values(sample_dataset, "region", limit=10)
    assert result["total_unique"] == 3
    values = {item["value"]: item["count"] for item in result["values"]}
    assert values["East"] == 2
    assert values["West"] == 2


def test_create_chart(sample_dataset):
    result = create_chart(sample_dataset, "bar", x="region", y="sales", aggregation="sum")
    assert result["chart_type"] == "bar"
    assert result["option"]["xAxis"]["data"] == ["East", "West", "North"]
    assert result["option"]["series"][0]["data"] == [300, 450, 120]
    # Readability defaults: label de-overlap, tooltip, grid margins, palette.
    assert result["option"]["tooltip"]["trigger"] == "axis"
    assert result["option"]["grid"]["containLabel"] is True
    assert result["option"]["color"]


def test_create_chart_rounds_float_values():
    df = pd.DataFrame(
        {
            "region": ["A", "A", "B"],
            "sales": [10.111, 20.222, 5.555],
        }
    )
    dataset = store.save_dataframe(df, "rounding.csv")
    try:
        result = create_chart(dataset.dataset_id, "bar", x="region", y="sales", aggregation="sum")
        values = result["option"]["series"][0]["data"]
        # 10.111 + 20.222 = 30.333000000000002 in float; chart values round to 2dp.
        # (round(5.555, 2) -> 5.55 because 5.555 is stored as 5.55499...)
        assert values == [30.33, 5.55]
        assert all(not isinstance(v, float) or len(str(v).split(".")[1]) <= 2 for v in values)
    finally:
        store._datasets.clear()


def test_create_chart_many_categories_adds_zoom_and_rotation():
    df = pd.DataFrame(
        {
            "date": [f"2024-01-{day:02d}" for day in range(1, 29)] * 2,
            "sales": range(56),
        }
    )
    dataset = store.save_dataframe(df, "many_categories.csv")
    try:
        result = create_chart(dataset.dataset_id, "line", x="date", y="sales", aggregation="sum")
        option = result["option"]
        assert option["xAxis"]["axisLabel"]["rotate"] == 45
        assert option["xAxis"]["axisLabel"]["hideOverlap"] is True
        assert "dataZoom" not in option  # 56 categories > 40 → zoom enabled below

        df_big = pd.DataFrame(
            {"date": [f"2024-{day:03d}" for day in range(1, 121)], "sales": range(120)}
        )
        big = store.save_dataframe(df_big, "zoom_categories.csv")
        zoomed = create_chart(big.dataset_id, "line", x="date", y="sales", aggregation="sum")
        assert any(z.get("type") == "slider" for z in zoomed["option"]["dataZoom"])
        assert zoomed["option"]["grid"]["bottom"] == 44
    finally:
        store._datasets.clear()
