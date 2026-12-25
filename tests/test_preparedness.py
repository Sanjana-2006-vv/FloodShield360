"""Unit tests for Community Readiness Score and safety recommendations."""

from __future__ import annotations

from src.preparedness import READINESS_ITEMS, calculate_readiness_score
from src.recommendations import get_recommendations, probability_to_risk_category


def test_readiness_score_all_empty() -> None:
    res = calculate_readiness_score({})
    assert res["score"] == 0.0
    assert res["completed_count"] == 0
    assert len(res["missing_items"]) == len(READINESS_ITEMS)


def test_readiness_score_all_complete() -> None:
    responses = {item["key"]: True for item in READINESS_ITEMS}
    res = calculate_readiness_score(responses)
    assert res["score"] == 100.0
    assert res["completed_count"] == len(READINESS_ITEMS)
    assert len(res["missing_items"]) == 0


def test_risk_category_thresholds() -> None:
    assert probability_to_risk_category(0.10) == "Low"
    assert probability_to_risk_category(0.35) == "Moderate"
    assert probability_to_risk_category(0.60) == "High"
    assert probability_to_risk_category(0.90) == "Critical"


def test_recommendations_include_disclaimer() -> None:
    for tier in ["Low", "Moderate", "High", "Critical"]:
        rec = get_recommendations(tier)
        assert len(rec["actions"]) >= 3
        assert "official" in rec["disclaimer"].lower()
