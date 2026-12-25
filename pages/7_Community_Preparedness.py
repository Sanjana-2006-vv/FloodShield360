"""Page 7: Community Preparedness & Disaster Readiness Score."""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.preparedness import READINESS_ITEMS, calculate_readiness_score
from src.recommendations import OFFICIAL_DISCLAIMER, RISK_COLORS, get_recommendations
from src.ui_theme import apply_theme, render_sidebar_brand


apply_theme("Community Preparedness", "🛟")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🛟 Community Preparedness & Safety Guide")
st.caption("Transparent Readiness Score (0–100) + Risk-Tier Safety Recommendations.")

st.markdown(
    f"""
    <div class="fs-notice">
        <strong>Important Distinction:</strong> The Readiness Score measures <b>household/community preparedness only</b>—it
        does <b>NOT</b> measure flood probability. {OFFICIAL_DISCLAIMER}
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Community Disaster Readiness Checklist")
    responses: dict[str, bool] = {}
    for item in READINESS_ITEMS:
        responses[item["key"]] = st.checkbox(
            f"**{item['label']}** ({item['weight']} pts)",
            value=False,
            help=item["description"],
            key=f"prep_{item['key']}",
        )
        st.caption(item["description"])

result = calculate_readiness_score(responses)

with right:
    st.subheader("Your Readiness Score")
    st.markdown(
        f"""
        <div class="fs-card" style="text-align:center; padding: 28px;">
            <div class="fs-card-title">Readiness Score</div>
            <div class="fs-card-value" style="font-size:3rem; color:{result['color']};">
                {result['score']:.0f} / 100
            </div>
            <div style="font-size:1.1rem; font-weight:600; color:{result['color']}; margin-top:6px;">
                {result['level']}
            </div>
            <div class="fs-card-sub">
                {result['completed_count']} of {result['total_items']} checklist items completed
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(result["score"] / 100.0)

    if result["missing_items"]:
        st.markdown("**Actionable Suggestions for Missing Items:**")
        for tip in result["suggestions"]:
            st.markdown(f"- {tip}")
    else:
        st.success("🎉 All checklist items are complete! Keep supplies refreshed periodically.")

st.divider()
st.subheader("Safety Recommendations by Risk Tier")
tier_tabs = st.tabs(["Low", "Moderate", "High", "Critical"])
for tab, tier in zip(tier_tabs, ["Low", "Moderate", "High", "Critical"]):
    with tab:
        rec = get_recommendations(tier)
        c = RISK_COLORS[tier]
        st.markdown(
            f'<span class="fs-badge" style="background:{c};">{tier.upper()} RISK</span> — **{rec["headline"]}**',
            unsafe_allow_html=True,
        )
        st.write(rec["summary"])
        for action in rec["actions"]:
            st.markdown(f"- {action}")
        st.caption(rec["disclaimer"])
