"""Unit tests for dataset loading and preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import chronological_split, clean_dataset


def test_dataset_loading_and_inspection() -> None:
    df = load_dataset(DEFAULT_DATASET_PATH)
    assert len(df) > 100
    report = inspect_dataset(df)
    assert report["n_rows"] == len(df)
    assert report["n_cols"] == len(df.columns)
    assert isinstance(report["missing_table"], pd.DataFrame)


def test_missing_dataset_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset("data/does_not_exist_123.csv")


def test_clean_dataset_handles_missing_and_duplicates() -> None:
    raw = load_dataset(DEFAULT_DATASET_PATH)
    cleaned, log = clean_dataset(raw)
    assert cleaned.duplicated().sum() == 0
    assert cleaned.isna().sum().sum() == 0
    assert log["rows_after"] <= log["rows_before"]


def test_chronological_split_preserves_order() -> None:
    raw = load_dataset(DEFAULT_DATASET_PATH)
    cleaned, _ = clean_dataset(raw)
    train_df, test_df = chronological_split(cleaned, test_size=0.2, date_col="date")
    assert len(train_df) + len(test_df) == len(cleaned)
    assert train_df["date"].max() <= test_df["date"].min()
