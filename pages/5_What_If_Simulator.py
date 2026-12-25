"""Page 5: What-If Flood Simulator (Main Project USP)."""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset, get_feature_ranges
from src.model_manager import load_artifact
from src.recommendations import RISK_COLORS, get_recommendations
from src.simulator import build_preset_scenarios, run_simulation
from src.ui_theme import apply_theme, metric_card, render_sidebar_brand
from src.visualizations import plot_scenario_comparison


apply_theme("What-If Simulator", "🎛️")
reg_bundle = load_artifact("regression")
clf_bundle = load_artifact("classification")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🎛️ What-If Flood Simulator (Core USP)")
st.caption(
    "Modify environmental conditions below to run live hypothetical scenarios through the "
    "ACTUAL trained ML models—no hardcoded rules."
)

if raw_df is None or (reg_bundle is None and clf_bundle is None):
    st.error("Trained models not found. Run `python train_models.py` first.")
    st.stop()

st.markdown(
    """
    <div class="fs-notice">
        <strong>Hypothetical Simulation Notice:</strong> Results below are simulated model outputs
        for user-chosen environmental scenarios, NOT real-time weather forecasts.
    </div>
    """,
    unsafe_allow_html=True,
)

cleaned_df, _ = clean_dataset(raw_df)
all_feats: list[str] = []
for b in [clf_bundle, reg_bundle]:
    if b is not None:
        for f in b["feature_cols"]:
            if f not in all_feats:
                all_feats.append(f)

presets = build_preset_scenarios(cleaned_df, all_feats)
ranges = get_feature_ranges(cleaned_df, all_feats)

# Preset selector
preset_name = st.selectbox(
    "Load Preset Scenario",
    list(presets.keys()),
    index=0,
)
selected_preset = presets[preset_name]
baseline_inputs = presets["Normal Weather"]

st.subheader("Adjust Environmental Parameters")
cols = st.columns(3)
modified_inputs: dict[str, float] = {}
for idx, feat in enumerate(all_feats):
    f_min, f_max = ranges[feat]
    default_val = float(max(f_min, min(f_max, selected_preset[feat])))
    with cols[idx % 3]:
        modified_inputs[feat] = st.slider(
            label=feat.replace("_", " ").title(),
            min_value=float(f_min),
            max_value=float(f_max),
            value=default_val,
            key=f"sim_{preset_name}_{feat}",
        )

sim = run_simulation(baseline_inputs, modified_inputs, reg_bundle, clf_bundle)

st.divider()
st.subheader("Scenario Comparison Results")

base_clf = sim["baseline"].get("classification")
mod_clf = sim["modified"].get("classification")
base_rain = sim["baseline"].get("predicted_rainfall")
mod_rain = sim["modified"].get("predicted_rainfall")

m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card(
        "Baseline Flood Prob",
        f"{base_clf['probability_pct']:.1f}%" if base_clf else "N/A",
        base_clf["risk_category"] if base_clf else "",
    )
with m2:
    delta_p = sim["deltas"].get("probability_delta_pct", 0.0)
    metric_card(
        "Simulated Flood Prob",
        f"{mod_clf['probability_pct']:.1f}%" if mod_clf else "N/A",
        f"Delta vs Baseline: {delta_p:+.1f}%",
    )
with m3:
    tier = mod_clf["risk_category"] if mod_clf else "N/A"
    color = RISK_COLORS.get(tier, "#38bdf8")
    st.markdown(
        f"""
        <div class="fs-card">
            <div class="fs-card-title">Simulated Risk Tier</div>
            <div class="fs-card-value" style="color:{color};">{tier}</div>
            <div class="fs-card-sub">Probability-band indicator</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m4:
    delta_r = sim["deltas"].get("rainfall_delta", 0.0)
    metric_card(
        "Predicted Rainfall",
        f"{mod_rain:.2f} mm" if mod_rain is not None else "N/A",
        f"Delta vs Baseline: {delta_r:+.2f} mm",
    )

st.plotly_chart(
    plot_scenario_comparison(
        base_clf["probability_pct"] if base_clf else 0.0,
        mod_clf["probability_pct"] if mod_clf else 0.0,
        base_rain,
        mod_rain,
    ),
    use_container_width=True,
)

if mod_clf:
    rec = get_recommendations(mod_clf["risk_category"])
    with st.expander(f"Community Safety Guidance for {rec['category']} Risk", expanded=True):
        for a in rec["actions"]:
            st.markdown(f"- {a}")
        st.caption(rec["disclaimer"])
