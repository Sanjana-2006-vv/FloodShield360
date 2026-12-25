"""Unit tests for Module A: Rainfall Prediction (Regression)."""

from __future__ import annotations

from src.model_manager import load_artifact, save_artifact
from src.regression import predict_rainfall


def test_regression_model_loaded_and_predicts() -> None:
    bundle = load_artifact("regression")
    assert bundle is not None
    assert "best_model" in bundle
    assert "metrics" in bundle
    assert "Linear Regression" in bundle["metrics"]
    assert "Random Forest Regressor" in bundle["metrics"]

    sample = {col: float(bundle["background_sample"][col].median()) for col in bundle["feature_cols"]}
    pred = predict_rainfall(bundle, sample)
    assert isinstance(pred, float)
    assert pred >= 0.0


def test_regression_save_and_load_roundtrip(tmp_path) -> None:
    bundle = load_artifact("regression")
    assert bundle is not None
    saved = save_artifact(bundle, "regression", models_dir=tmp_path)
    assert saved.exists()
    reloaded = load_artifact("regression", models_dir=tmp_path)
    assert reloaded is not None
    assert reloaded["best_model_name"] == bundle["best_model_name"]
