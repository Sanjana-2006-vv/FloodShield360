"""Unit tests for Module B: Flood-Risk Classification."""

from __future__ import annotations

from src.classification import predict_flood_risk
from src.model_manager import load_artifact


def test_classification_model_loaded_and_predicts() -> None:
    bundle = load_artifact("classification")
    assert bundle is not None
    assert "Logistic Regression" in bundle["metrics"]
    assert "Random Forest Classifier" in bundle["metrics"]
    assert bundle["is_binary"] is True

    sample = {col: float(bundle["background_sample"][col].median()) for col in bundle["feature_cols"]}
    res = predict_flood_risk(bundle, sample)
    assert res["predicted_class"] in (0, 1)
    assert 0.0 <= res["probability"] <= 1.0
    assert res["risk_category"] in {"Low", "Moderate", "High", "Critical"}
