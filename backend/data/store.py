"""In-memory dataset storage with upload/preview helpers."""
from __future__ import annotations

import io
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from ..schemas import ColumnInfo, DatasetPreview
from ..tools.base import json_safe


class DatasetNotFoundError(KeyError):
    pass


@dataclass
class Dataset:
    dataset_id: str
    name: str
    dataframe: pd.DataFrame
    uploaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class DatasetStore:
    """Simple thread-safe in-memory store. Suitable for a local V1 demo."""

    def __init__(self) -> None:
        self._datasets: dict[str, Dataset] = {}
        self._lock = threading.RLock()

    def save_dataframe(self, dataframe: pd.DataFrame, name: str) -> Dataset:
        dataset_id = uuid.uuid4().hex[:12]
        dataset = Dataset(
            dataset_id=dataset_id,
            name=name,
            dataframe=dataframe.copy(),
        )
        with self._lock:
            self._datasets[dataset_id] = dataset
        return dataset

    def upload(self, filename: str, file_obj: BinaryIO) -> Dataset:
        suffix = Path(filename).suffix.lower()
        if suffix == ".csv":
            # Try UTF-8 (with BOM handling) first, fall back to common encodings for local files.
            raw = file_obj.read()
            for encoding in ("utf-8-sig", "utf-8", "gbk", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Unable to decode CSV file with supported encodings")
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(file_obj)
        else:
            raise ValueError("Unsupported file type. Please upload CSV or XLSX.")

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")
        # Normalize column names to strings so downstream tools behave consistently.
        df.columns = [str(c) for c in df.columns]
        return self.save_dataframe(df, filename)

    def get(self, dataset_id: str) -> Dataset:
        with self._lock:
            dataset = self._datasets.get(dataset_id)
        if dataset is None:
            raise DatasetNotFoundError(f"Dataset {dataset_id!r} not found")
        return dataset

    def preview(self, dataset_id: str, limit: int = 50) -> DatasetPreview:
        dataset = self.get(dataset_id)
        df = dataset.dataframe
        columns = []
        for col in df.columns:
            series = df[col]
            missing = int(series.isna().sum())
            try:
                unique = int(series.nunique(dropna=True))
            except TypeError:
                unique = None
            columns.append(
                ColumnInfo(
                    name=str(col),
                    dtype=str(series.dtype),
                    missing=missing,
                    unique=unique,
                )
            )
        rows = json_safe(df.head(limit).where(pd.notnull(df), None).to_dict(orient="records"))
        return DatasetPreview(
            dataset_id=dataset.dataset_id,
            name=dataset.name,
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            columns=columns,
            rows=rows,
        )

    def list_count(self) -> int:
        with self._lock:
            return len(self._datasets)


store = DatasetStore()
