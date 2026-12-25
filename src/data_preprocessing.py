"""
Data Preprocessing and Feature Engineering Pipeline for FloodShield 360°.

Handles:
- Deduplication
- Datetime parsing and chronological sorting (prevents time-series leakage)
- Numeric coercion of environmental columns
- Missing-value imputation (median for numeric, mode for categorical)
- Conservative IQR outlier clipping (winsorization) so extreme but plausible
  storm spikes are retained without corrupting model training
- Calendar feature extraction (month, day_of_year, cyclical sin/cos encoding)
- Chronological train/test splitting helper
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.data_loader import detect_columns


def clean_dataset(
    df: pd.DataFrame,
    clip_outliers: bool = True,
    iqr_multiplier: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean raw flood dataset and record a transparent preprocessing log.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loaded dataset.
    clip_outliers : bool
        If True, clip extreme numeric outliers beyond `iqr_multiplier * IQR`.
    iqr_multiplier : float
        Multiplier for IQR fence (3.0 preserves real extreme rainfall events
        while guarding against sensor corruption errors).

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned DataFrame and dictionary detailing all cleaning actions taken.
    """
    cleaned = df.copy()
    detected = detect_columns(cleaned)
    log: dict[str, Any] = {
        "rows_before": int(len(cleaned)),
        "duplicates_removed": 0,
        "missing_imputed": {},
        "outliers_clipped": {},
        "detected_roles": detected,
        "date_sorted": False,
    }

    # 1. Remove exact duplicate rows
    dup_count = int(cleaned.duplicated().sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        log["duplicates_removed"] = dup_count

    # 2. Parse date column and sort chronologically
    date_col = detected.get("date")
    if date_col and date_col in cleaned.columns:
        cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")
        valid_dates = cleaned[date_col].notna().sum()
        if valid_dates > 0:
            cleaned = cleaned.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
            log["date_sorted"] = True

    # 3. Coerce numeric environmental columns
    numeric_roles = [
        "rainfall",
        "temperature",
        "humidity",
        "wind_speed",
        "pressure",
        "river_level",
        "river_discharge",
        "latitude",
        "longitude",
        "flood_target",
    ]
    for role in numeric_roles:
        col = detected.get(role)
        if col and col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 4. Impute missing values (median for numeric, mode for categorical)
    target_col = detected.get("flood_target")
    for col in cleaned.columns:
        if col == date_col:
            continue
        missing_n = int(cleaned[col].isna().sum())
        if missing_n == 0:
            continue
        if col == target_col:
            # Never fabricate missing target labels! Drop rows lacking a real target.
            cleaned = cleaned.dropna(subset=[col]).reset_index(drop=True)
            log["missing_imputed"][col] = f"dropped_{missing_n}_rows_missing_target"
        elif pd.api.types.is_numeric_dtype(cleaned[col]):
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)
            log["missing_imputed"][col] = f"median={median_val:.3f} ({missing_n} cells)"
        else:
            mode_series = cleaned[col].mode(dropna=True)
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "UNKNOWN"
            cleaned[col] = cleaned[col].fillna(fill_val)
            log["missing_imputed"][col] = f"mode='{fill_val}' ({missing_n} cells)"

    # 5. Ensure target is integer if binary/discrete
    if target_col and target_col in cleaned.columns:
        if cleaned[target_col].dropna().isin([0, 1, 0.0, 1.0]).all():
            cleaned[target_col] = cleaned[target_col].astype(int)

    # 6. Conservative outlier clipping on environmental numeric columns (not target/coords)
    skip_clip = {target_col, detected.get("latitude"), detected.get("longitude"), date_col}
    if clip_outliers:
        for col in cleaned.select_dtypes(include=[np.number]).columns:
            if col in skip_clip:
                continue
            q1 = cleaned[col].quantile(0.25)
            q3 = cleaned[col].quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            # Keep physical non-negative floor for rainfall, humidity, wind, discharge
            if col in {
                detected.get("rainfall"),
                detected.get("humidity"),
                detected.get("wind_speed"),
                detected.get("river_discharge"),
                detected.get("river_level"),
            }:
                lower = max(0.0, float(lower))
            out_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
            if out_count > 0:
                cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                log["outliers_clipped"][col] = {
                    "count": out_count,
                    "lower": round(float(lower), 3),
                    "upper": round(float(upper), 3),
                }

    # 7. Extract cyclical calendar features when date is available
    if date_col and date_col in cleaned.columns and pd.api.types.is_datetime64_any_dtype(cleaned[date_col]):
        cleaned["month"] = cleaned[date_col].dt.month
        cleaned["day_of_year"] = cleaned[date_col].dt.dayofyear
        cleaned["month_sin"] = np.sin(2 * np.pi * cleaned["month"] / 12.0)
        cleaned["month_cos"] = np.cos(2 * np.pi * cleaned["month"] / 12.0)

    log["rows_after"] = int(len(cleaned))
    return cleaned, log


def chronological_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    date_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame chronologically into train (earlier) and test (later) sets.

    Prevents future-to-past data leakage common with random splits on
    time-indexed environmental data.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.
    test_size : float
        Fraction of most-recent observations reserved for testing (0 < x < 1).
    date_col : str | None
        Optional date column to sort by prior to splitting.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        `(train_df, test_df)`
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5.")

    work = df.copy()
    if date_col and date_col in work.columns:
        work = work.sort_values(date_col).reset_index(drop=True)

    split_idx = int(round(len(work) * (1.0 - test_size)))
    split_idx = max(1, min(split_idx, len(work) - 1))
    return work.iloc[:split_idx].copy(), work.iloc[split_idx:].copy()


def get_feature_defaults(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    """Compute median default values for interactive dashboard sliders."""
    defaults: dict[str, float] = {}
    for col in feature_cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            defaults[col] = round(float(df[col].median()), 3)
        else:
            defaults[col] = 0.0
    return defaults


def get_feature_ranges(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, tuple[float, float]]:
    """Compute realistic (min, max) ranges from cleaned data for UI sliders."""
    ranges: dict[str, tuple[float, float]] = {}
    for col in feature_cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            col_min = float(df[col].min())
            col_max = float(df[col].max())
            if col_max <= col_min:
                col_max = col_min + 1.0
            ranges[col] = (round(col_min, 3), round(col_max, 3))
        else:
            ranges[col] = (0.0, 1.0)
    return ranges
