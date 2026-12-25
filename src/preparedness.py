"""
Community Disaster Readiness Score Module for FloodShield 360°.

Provides a transparent, weighted preparedness checklist out of 100 points.
IMPORTANT: This score measures COMMUNITY PREPAREDNESS ONLY—it does NOT
measure flood probability or meteorological risk.
"""

from __future__ import annotations

from typing import Any


# Transparent checklist items summing to exactly 100 points
READINESS_ITEMS: list[dict[str, Any]] = [
    {
        "key": "emergency_contacts",
        "label": "Emergency contacts available",
        "description": "Local emergency numbers, hospitals, and family contacts are saved offline and printed.",
        "weight": 20,
        "tip": "Save local disaster-agency and ambulance numbers on paper inside your emergency kit.",
    },
    {
        "key": "emergency_supplies",
        "label": "Emergency supplies prepared",
        "description": "72-hour supply of water, dry food, flashlight, spare batteries, medicines, and first-aid kit.",
        "weight": 25,
        "tip": "Store at least 3 days of drinking water, basic medicine, and a charged power bank.",
    },
    {
        "key": "evacuation_plan",
        "label": "Evacuation plan available",
        "description": "Family or team knows safe high-ground routes and a predetermined meeting point.",
        "weight": 25,
        "tip": "Map at least two elevated evacuation routes away from low-lying flood channels.",
    },
    {
        "key": "documents_secured",
        "label": "Important documents secured",
        "description": "IDs, medical records, and property documents are backed up digitally and kept waterproof.",
        "weight": 15,
        "tip": "Place copies of key IDs and insurance papers inside a sealed waterproof folder.",
    },
    {
        "key": "shelter_info",
        "label": "Shelter information available",
        "description": "Locations and access details of official community shelters are verified.",
        "weight": 15,
        "tip": "Identify the nearest official municipal shelter and note its distance from home.",
    },
]


def calculate_readiness_score(responses: dict[str, bool]) -> dict[str, Any]:
    """
    Compute the transparent Community Disaster Readiness Score (0 to 100).

    Parameters
    ----------
    responses : dict[str, bool]
        Mapping of checklist item keys to True (completed) or False (missing).

    Returns
    -------
    dict[str, Any]
        Score breakdown including total score, level, completed items,
        missing items, and targeted improvement suggestions.
    """
    total_weight = sum(item["weight"] for item in READINESS_ITEMS)
    earned = 0
    completed: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    for item in READINESS_ITEMS:
        is_done = bool(responses.get(item["key"], False))
        if is_done:
            earned += item["weight"]
            completed.append(item)
        else:
            missing.append(item)

    score = round((earned / total_weight) * 100.0, 1) if total_weight > 0 else 0.0

    if score >= 85:
        level = "Well Prepared"
        color = "#10b981"
    elif score >= 60:
        level = "Moderately Prepared"
        color = "#f59e0b"
    elif score >= 35:
        level = "Needs Improvement"
        color = "#f97316"
    else:
        level = "Low Readiness"
        color = "#ef4444"

    suggestions = [item["tip"] for item in missing]

    return {
        "score": score,
        "max_score": 100.0,
        "level": level,
        "color": color,
        "completed_items": completed,
        "missing_items": missing,
        "completed_count": len(completed),
        "total_items": len(READINESS_ITEMS),
        "suggestions": suggestions,
        "note": "Measures community preparedness only — not flood probability.",
    }
