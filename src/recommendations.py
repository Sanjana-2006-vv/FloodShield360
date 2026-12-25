"""
Community Safety Recommendation Engine for FloodShield 360°.

Maps predicted flood risk categories (Low, Moderate, High, Critical) to clear,
responsible, actionable community safety guidance. Always emphasizes that
official local disaster-management authorities take priority over ML outputs.
"""

from __future__ import annotations

from typing import Any


RISK_THRESHOLDS = {
    "Low": (0.0, 0.25),
    "Moderate": (0.25, 0.50),
    "High": (0.50, 0.75),
    "Critical": (0.75, 1.01),
}

RISK_COLORS = {
    "Low": "#10b981",       # Emerald green
    "Moderate": "#f59e0b",  # Amber
    "High": "#f97316",      # Orange
    "Critical": "#ef4444",  # Red
}

OFFICIAL_DISCLAIMER = (
    "FloodShield 360° is an educational decision-support prototype and NOT an "
    "official flood-warning system. Official advisories from local disaster-"
    "management and meteorological authorities always take priority."
)


def probability_to_risk_category(probability: float) -> str:
    """
    Convert a binary flood probability into an illustrative severity tier.

    NOTE: The underlying classifier is trained on binary labels (0/1).
    These four tiers are documented probability thresholds for clearer
    communication—not a separately trained four-class model.
    """
    p = max(0.0, min(1.0, float(probability)))
    if p < 0.25:
        return "Low"
    if p < 0.50:
        return "Moderate"
    if p < 0.75:
        return "High"
    return "Critical"


def get_recommendations(risk_category: str) -> dict[str, Any]:
    """Return structured safety recommendations for a given risk tier."""
    tier = risk_category.capitalize()

    guidance: dict[str, dict[str, Any]] = {
        "Low": {
            "category": "Low",
            "color": RISK_COLORS["Low"],
            "headline": "Routine Monitoring",
            "summary": "Model indicates low flood likelihood under current input conditions.",
            "actions": [
                "Monitor regular weather updates from official meteorological sources.",
                "Keep emergency contact numbers saved and easily accessible.",
                "Check household drainage channels remain clear of debris.",
            ],
        },
        "Moderate": {
            "category": "Moderate",
            "color": RISK_COLORS["Moderate"],
            "headline": "Heightened Awareness & Preparation",
            "summary": "Elevated environmental signals suggest staying prepared for worsening weather.",
            "actions": [
                "Review your household or community emergency plan.",
                "Prepare essential supplies (drinking water, flashlight, first aid, power bank).",
                "Monitor official weather advisories and local water-level bulletins.",
                "Keep important documents in a waterproof pouch.",
            ],
        },
        "High": {
            "category": "High",
            "color": RISK_COLORS["High"],
            "headline": "Active Precaution & Evacuation Readiness",
            "summary": "Strong flood-risk indicators detected under these conditions.",
            "actions": [
                "Follow official weather warnings and municipal flood alerts closely.",
                "Avoid flood-prone roads, underpasses, and riverbanks.",
                "Prepare a go-bag for possible evacuation if authorities advise it.",
                "Move sensitive electronics and valuables to higher levels if safe to do so.",
            ],
        },
        "Critical": {
            "category": "Critical",
            "color": RISK_COLORS["Critical"],
            "headline": "Immediate Safety Priority",
            "summary": "Very high predicted flood probability. Prioritize personal safety.",
            "actions": [
                "Follow official evacuation instructions immediately if issued.",
                "Never walk, swim, or drive through floodwater.",
                "Disconnect main electrical power only if dry and safe to access.",
                "Contact emergency services if trapped or in immediate danger.",
            ],
        },
    }

    result = guidance.get(tier, guidance["Moderate"]).copy()
    result["disclaimer"] = OFFICIAL_DISCLAIMER
    return result
