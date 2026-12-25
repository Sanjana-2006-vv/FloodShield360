"""Page 4: Explainable AI (XAI)."""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset, get_feature_defaults, get_feature_ranges
from src.explainable_ai import compute_global_importance, explain_single_prediction
from src.model_manager import load_artifact
from src.ui_theme import apply_theme, render_sidebar_brand
from src.visualizations import plot_feature_importance, plot_local_contributions


apply_theme("Explainable AI", "🧠")
reg_bundle = load_artifact("regression")
clf_bundle = load_artifact("classification")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🧠 Explainable AI (SHAP & Feature Attribution)")
st.caption("Understand which environmental factors drive predictions globally and for individual cases.")

if raw_df is None or (clf_bundle is None and reg_bundle is None):
    st.error("Trained models not found. Run `python train_models.py` first.")
    st.stop()

cleaned_df, _ = clean_dataset(raw_df)
task_options = []
if clf_bundle is not None:
    task_options.append("Flood-Risk Classification")
if reg_bundle is not None:
    task_options.append("Rainfall Regression")

selected_task = st.radio("Select Model to Explain", task_options, horizontal=True)
if selected_task == "Flood-Risk Classification":
    bundle = clf_bundle
    model_for_xai = bundle["best_base_model"]
    task_key = "classification"
else:
    bundle = reg_bundle
    model_for_xai = bundle["best_model"]
    task_key = "regression"

feat_cols = bundle["feature_cols"]
bg_sample = bundle["background_sample"]

with st.spinner("Computing global feature importance..."):
    global_exp = compute_global_importance(
        model_for_xai,
        bg_sample,
        feature_cols=feat_cols,
        task=task_key,
    )

st.success(f"**Explanation Method Used:** {global_exp['method']} — {global_exp['note']}")
st.plotly_chart(
    plot_feature_importance(global_exp["importances"], f"Global Feature Impact — {selected_task}"),
    use_container_width=True,
)

# Individual Prediction Explanation
st.divider()
st.subheader("Explain an Individual Observation")
defaults = get_feature_defaults(cleaned_df, feat_cols)
ranges = get_feature_ranges(cleaned_df, feat_cols)

cols = st.columns(3)
sample_inputs: dict[str, float] = {}
for idx, feat in enumerate(feat_cols):
    f_min, f_max = ranges[feat]
    with cols[idx % 3]:
        sample_inputs[feat] = st.slider(
            feat.replace("_", " ").title(),
            min_value=float(f_min),
            max_value=float(f_max),
            value=float(max(f_min, min(f_max, defaults[feat]))),
            key=f"xai_{task_key}_{feat}",
        )

local_exp = explain_single_prediction(
    model_for_xai,
    sample_inputs,
    bg_sample,
    feat_cols,
    task=task_key,
)

st.info(f"**Plain-Language Explanation ({local_exp['method']}):** {local_exp['summary_text']}")
st.plotly_chart(
    plot_local_contributions(local_exp["contributions"], "Per-Feature Contribution to This Prediction"),
    use_container_width=True,
)
