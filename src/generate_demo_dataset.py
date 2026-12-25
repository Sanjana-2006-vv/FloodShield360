"""
Synthetic Demonstration Dataset Generator for FloodShield 360°.

IMPORTANT NOTICE:
This module generates a CLEARLY LABELED SYNTHETIC demonstration dataset
modeled on typical tropical monsoon climate variables (inspired by the
structure of the Jakarta climate and flood dataset). It does NOT contain
real historical flood observations or official measurements.

Every row is tagged with `data_source = "SYNTHETIC_DEMO"`. Whenever a real
dataset (such as a Kaggle/BMKG Jakarta climate and flood CSV) is placed at
`data/flood_dataset.csv`, running `python train_models.py` will automatically
inspect and train on that real dataset instead.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_demo_dataset(
    output_path: str | Path = "data/flood_dataset.csv",
    n_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a multi-station daily climate and flood demonstration dataset.

    Parameters
    ----------
    output_path : str | Path
        Destination path for the generated CSV file.
    n_days : int
        Number of daily timestamps to generate per station.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated synthetic dataset (including a small number of realistic
        missing values and duplicate rows to exercise preprocessing).
    """
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2023-01-01")
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Five representative Jakarta-region monitoring points (labeled as DEMO)
    stations = [
        ("DEMO_STN_01", "Kemayoran Demo Point", -6.1558, 106.8400, 1.12, 1.00),
        ("DEMO_STN_02", "Tanjung Priok Demo Point", -6.1079, 106.8805, 1.25, 1.08),
        ("DEMO_STN_03", "Halim Demo Point", -6.2666, 106.8912, 1.05, 0.96),
        ("DEMO_STN_04", "Cengkareng Demo Point", -6.1256, 106.6559, 1.00, 0.98),
        ("DEMO_STN_05", "Manggarai Demo Point", -6.2102, 106.8501, 1.32, 1.12),
    ]

    records: list[dict] = []

    for station_id, station_name, lat, lon, flood_sensitivity, rain_factor in stations:
        day_of_year = dates.dayofyear.to_numpy()
        # Tropical monsoon cycle peaking around Jan-Feb and Nov-Dec
        monsoon_wave = 0.5 * (np.cos(2 * np.pi * (day_of_year - 25) / 365.0) + 1.0)
        seasonal_intensity = 0.35 + 1.15 * monsoon_wave

        temperature_c = (
            27.6
            - 1.6 * monsoon_wave
            + rng.normal(0, 0.9, size=n_days)
        )
        humidity_pct = np.clip(
            70.0 + 18.0 * monsoon_wave + rng.normal(0, 5.5, size=n_days),
            45.0,
            99.0,
        )
        wind_speed_ms = np.clip(
            2.1 + 1.4 * monsoon_wave + rng.gamma(2.0, 0.55, size=n_days),
            0.3,
            14.0,
        )
        pressure_hpa = (
            1011.5
            - 3.2 * monsoon_wave
            + rng.normal(0, 1.8, size=n_days)
        )

        # Rainfall driven by monsoon season, humidity, low pressure, and gamma bursts
        rain_base = (
            rain_factor
            * seasonal_intensity
            * (0.45 + 0.025 * np.maximum(humidity_pct - 62.0, 0.0))
            * (1.0 + 0.12 * np.maximum(1012.0 - pressure_hpa, 0.0))
        )
        # Dry days vs rainy days
        rain_prob = np.clip(0.22 + 0.55 * monsoon_wave, 0.1, 0.85)
        is_rainy = rng.random(n_days) < rain_prob
        raw_rain = rng.gamma(shape=1.6, scale=14.0, size=n_days) * rain_base
        rainfall_mm = np.where(is_rainy, np.clip(raw_rain, 0.0, 210.0), 0.0)

        # Cumulative 3-day rainfall drives river level and discharge
        rain_series = pd.Series(rainfall_mm)
        rain_3d = rain_series.rolling(window=3, min_periods=1).sum().to_numpy()
        rain_7d = rain_series.rolling(window=7, min_periods=1).sum().to_numpy()

        river_level_m = np.clip(
            1.4
            + 0.018 * rain_3d * flood_sensitivity
            + 0.005 * rain_7d
            + rng.normal(0, 0.22, size=n_days),
            0.8,
            7.5,
        )
        river_discharge_m3s = np.clip(
            45.0
            + 1.95 * rain_3d * flood_sensitivity
            + 0.72 * rain_7d
            + 26.0 * np.maximum(river_level_m - 1.5, 0.0)
            + rng.normal(0, 12.0, size=n_days),
            20.0,
            680.0,
        )

        # Probabilistic flood label driven by rainfall, cumulative rain, river state, humidity
        logit = (
            -6.1
            + 0.048 * rainfall_mm
            + 0.024 * rain_3d
            + 0.006 * river_discharge_m3s
            + 0.78 * (river_level_m - 2.2)
            + 0.032 * (humidity_pct - 75.0)
            + 0.55 * (flood_sensitivity - 1.0)
        )
        prob_flood = 1.0 / (1.0 + np.exp(-logit))
        flood_occurred = (rng.random(n_days) < prob_flood).astype(int)

        for i in range(n_days):
            records.append(
                {
                    "date": dates[i].strftime("%Y-%m-%d"),
                    "station_id": station_id,
                    "station_name": station_name,
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "temperature_c": round(float(temperature_c[i]), 2),
                    "humidity_pct": round(float(humidity_pct[i]), 2),
                    "wind_speed_ms": round(float(wind_speed_ms[i]), 2),
                    "pressure_hpa": round(float(pressure_hpa[i]), 2),
                    "rainfall_mm": round(float(rainfall_mm[i]), 2),
                    "river_level_m": round(float(river_level_m[i]), 2),
                    "river_discharge_m3s": round(float(river_discharge_m3s[i]), 2),
                    "flood_occurred": int(flood_occurred[i]),
                    "data_source": "SYNTHETIC_DEMO",
                }
            )

    df = pd.DataFrame(records)

    # Inject a small, realistic amount of missing values (~1.5% in select numeric cols)
    for col in ["temperature_c", "humidity_pct", "wind_speed_ms", "pressure_hpa", "rainfall_mm"]:
        missing_idx = rng.choice(df.index, size=max(1, int(0.015 * len(df))), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Inject a small number of duplicate rows to demonstrate deduplication
    dup_rows = df.sample(n=12, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


if __name__ == "__main__":
    out = generate_synthetic_demo_dataset()
    print(f"Generated SYNTHETIC_DEMO dataset: {out.shape[0]} rows, {out.shape[1]} columns.")
    print(f"Flood positive rate: {out['flood_occurred'].mean():.2%}")
