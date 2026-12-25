"""
Dataset Loading and Inspection Module for FloodShield 360°.

Automatically inspects any supplied CSV dataset (such as a Jakarta climate
and flood dataset) without assuming fixed column names. Detects dates,
environmental features, geographic coordinates, station info, target variables,
missing values, duplicates, and whether the data is tagged as synthetic demo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "flood_dataset.csv"

# Candidate column name aliases for flexible dataset detection
COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "datetime", "timestamp", "time", "tgl", "tanggal"],
    "rainfall": ["rainfall_mm", "rainfall", "rr", "rain", "precipitation", "curah_hujan"],
    "temperature": ["temperature_c", "temperature", "tavg", "temp", "tx", "tn"],
    "humidity": ["humidity_pct", "humidity", "rh_avg", "rh", "kelembaban"],
    "wind_speed": ["wind_speed_ms", "wind_speed", "ff_avg", "ff_x", "wind"],
    "pressure": ["pressure_hpa", "pressure", "mslp", "slp"],
    "river_level": ["river_level_m", "river_level", "water_level", "tma"],
    "river_discharge": ["river_discharge_m3s", "river_discharge", "discharge", "debit"],
    "latitude": ["latitude", "lat", "y_coord"],
    "longitude": ["longitude", "lon", "lng", "long", "x_coord"],
    "station_id": ["station_id", "id_station", "kode_stasiun", "station_code"],
    "station_name": ["station_name", "name_station", "nama_stasiun", "station", "location"],
    "flood_target": [
        "flood_occurred",
        "flood",
        "is_flood",
        "banjir",
        "flood_label",
        "flood_event",
        "target",
    ],
}


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """
    Map canonical FloodShield feature roles to actual columns in `df`.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loaded dataset.

    Returns
    -------
    dict[str, str | None]
        Mapping from canonical role name to matched column name (or None).
    """
    lower_map = {col.strip().lower(): col for col in df.columns}
    detected: dict[str, str | None] = {}

    for role, aliases in COLUMN_ALIASES.items():
        matched: str | None = None
        for alias in aliases:
            if alias in lower_map:
                matched = lower_map[alias]
                break
        if matched is None:
            # Soft substring fallback for common naming variations
            for alias in aliases:
                for low_col, orig_col in lower_map.items():
                    if alias in low_col and orig_col not in detected.values():
                        matched = orig_col
                        break
                if matched is not None:
                    break
        detected[role] = matched

    return detected


def is_synthetic_dataset(df: pd.DataFrame) -> bool:
    """Return True if the dataset explicitly identifies itself as synthetic."""
    for col in df.columns:
        if col.strip().lower() in {"data_source", "source", "is_synthetic"}:
            values = df[col].astype(str).str.upper().unique()
            if any("SYNTHETIC" in v or "DEMO" in v or v == "TRUE" for v in values):
                return True
    return False


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """
    Load the flood dataset from CSV.

    Parameters
    ----------
    path : str | Path | None
        Optional custom CSV path. Defaults to `data/flood_dataset.csv`.

    Returns
    -------
    pd.DataFrame
        Loaded raw DataFrame.

    Raises
    ------
    FileNotFoundError
        If the target CSV file does not exist.
    ValueError
        If the CSV file is empty.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATASET_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Place a flood CSV file at data/flood_dataset.csv or run "
            "'python src/generate_demo_dataset.py' to create a clearly labeled "
            "SYNTHETIC_DEMO dataset."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset at '{csv_path}' is empty.")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Generate a comprehensive dataset quality and schema inspection report.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or cleaned DataFrame.

    Returns
    -------
    dict[str, Any]
        Structured inspection report covering shape, schema, missing values,
        duplicates, summary statistics, target availability, and data source.
    """
    detected = detect_columns(df)
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(len(df), 1) * 100.0).round(2)

    missing_table = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing_count": [int(missing_counts[c]) for c in df.columns],
            "missing_pct": [float(missing_pct[c]) for c in df.columns],
            "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    summary_stats = (
        df[numeric_cols].describe().T.round(3) if numeric_cols else pd.DataFrame()
    )

    duplicate_count = int(df.duplicated().sum())
    target_col = detected.get("flood_target")
    has_target = target_col is not None and target_col in df.columns
    target_info: dict[str, Any] = {
        "available": has_target,
        "column": target_col,
        "unique_classes": [],
        "class_distribution": {},
        "is_binary": False,
    }
    if has_target and target_col is not None:
        vc = df[target_col].dropna().value_counts().sort_index()
        target_info["unique_classes"] = [str(k) for k in vc.index.tolist()]
        target_info["class_distribution"] = {str(k): int(v) for k, v in vc.items()}
        target_info["is_binary"] = len(vc) == 2

    date_col = detected.get("date")
    date_range: tuple[str, str] | None = None
    if date_col and date_col in df.columns:
        parsed = pd.to_datetime(df[date_col], errors="coerce").dropna()
        if not parsed.empty:
            date_range = (str(parsed.min().date()), str(parsed.max().date()))

    has_geo = bool(detected.get("latitude") and detected.get("longitude"))
    synthetic_flag = is_synthetic_dataset(df)

    # Quality notes highlighting real limitations honestly
    quality_notes: list[str] = []
    if synthetic_flag:
        quality_notes.append(
            "SYNTHETIC_DEMO data detected: observations are artificially generated "
            "for demonstration and are NOT real historical flood records."
        )
    if duplicate_count > 0:
        quality_notes.append(f"Found {duplicate_count} duplicate row(s) to remove.")
    total_missing = int(missing_counts.sum())
    if total_missing > 0:
        quality_notes.append(f"Found {total_missing} missing cell(s) requiring imputation.")
    if not has_target:
        quality_notes.append(
            "No flood occurrence target column detected. Classification models "
            "cannot be trained without real or explicitly labeled targets."
        )
    if not has_geo:
        quality_notes.append(
            "Latitude/Longitude columns not found. Geographic map will fall back "
            "to an alternative non-spatial chart."
        )

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "detected_roles": detected,
        "missing_total": total_missing,
        "missing_table": missing_table,
        "duplicate_count": duplicate_count,
        "summary_stats": summary_stats,
        "target_info": target_info,
        "date_range": date_range,
        "has_geo": has_geo,
        "is_synthetic": synthetic_flag,
        "quality_notes": quality_notes,
    }
def clean_dataset(df):
    # Remove duplicate rows
    df = df.drop_duplicates().copy()

    # Fill missing numeric values
    numeric_columns = df.select_dtypes(include="number").columns

    for col in numeric_columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Fill missing text values
    categorical_columns = df.select_dtypes(include="object").columns

    for col in categorical_columns:
        if df[col].isna().any() and not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df