"""Unit tests for the What-If Flood Simulator."""

from __future__ import annotations

from src.data_loader import DEFAULT_DATASET_PATH, load_dataset
from src.data_preprocessing import clean_dataset
from src.model_manager import load_artifact
from src.simulator import build_preset_scenarios, run_simulation


def test_simulator_executes_trained_models() -> None:
    reg_bundle = load_artifact("regression")
    clf_bundle = load_artifact("classification")
    raw_df = load_dataset(DEFAULT_DATASET_PATH)
    cleaned_df, _ = clean_dataset(raw_df)

    all_feats = list(dict.fromkeys(clf_bundle["feature_cols"] + reg_bundle["feature_cols"]))
    presets = build_preset_scenarios(cleaned_df, all_feats)

    assert "Normal Weather" in presets
    assert "Heavy Rainfall" in presets
    assert "Heavy Rainfall with Elevated River Conditions" in presets

    res = run_simulation(
        presets["Normal Weather"],
        presets["Heavy Rainfall with Elevated River Conditions"],
        reg_bundle,
        clf_bundle,
    )
    assert res["is_hypothetical"] is True
    assert "classification" in res["baseline"]
    assert "classification" in res["modified"]
    assert "predicted_rainfall" in res["baseline"]
    assert "predicted_rainfall" in res["modified"]
