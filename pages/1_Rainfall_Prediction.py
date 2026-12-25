"""Page 1: Rainfall Prediction (Module A - Regression)."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset, get_feature_defaults, get_feature_ranges
from src.model_manager import load_artifact
from src.regression import predict_rainfall
from src.ui_theme import apply_theme, metric_card, render_sidebar_brand
from src.visualizations import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)


apply_theme("Rainfall Prediction", "🌧️")
reg_bundle = load_artifact("regression")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🌧️ Rainfall Prediction (Regression)")
st.caption("Module A — Linear Regression vs Random Forest Regressor using chronological validation.")

if reg_bundle is None or raw_df is None:
    st.error("Regression model artifact not found. Run `python train_models.py` first.")
    st.stop()

cleaned_df, _ = clean_dataset(raw_df)
feat_cols = reg_bundle["feature_cols"]
defaults = get_feature_defaults(cleaned_df, feat_cols)
ranges = get_feature_ranges(cleaned_df, feat_cols)

st.subheader("Interactive Rainfall Prediction")
with st.form("rainfall_form"):
    cols = st.columns(3)
    user_inputs: dict[str, float] = {}
    for idx, feat in enumerate(feat_cols):
        f_min, f_max = ranges[feat]
        with cols[idx % 3]:
            user_inputs[feat] = st.number_input(
                label=feat.replace("_", " ").title(),
                min_value=float(f_min),
                max_value=float(f_max),
                value=float(max(f_min, min(f_max, defaults[feat]))),
                step=round((f_max - f_min) / 100.0, 3) or 0.1,
            )
    submitted = st.form_submit_button("Predict Rainfall", type="primary")

pred_mm = predict_rainfall(reg_bundle, user_inputs)
best_name = reg_bundle["best_model_name"]
best_m = reg_bundle["metrics"][best_name]

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Predicted Rainfall", f"{pred_mm:.2f} mm", f"Model: {best_name}")
with c2:
    metric_card("Test MAE", f"{best_m['MAE']:.3f}", "Mean Absolute Error")
with c3:
    metric_card("Test RMSE", f"{best_m['RMSE']:.3f}", "Root Mean Squared Error")
with c4:
    metric_card("Test R²", f"{best_m['R2']:.3f}", f"{reg_bundle['split_strategy'].title()} split")

st.divider()
st.subheader("Model Evaluation & Diagnostics")
left, right = st.columns(2)
with left:
    st.plotly_chart(
        plot_actual_vs_predicted(reg_bundle["y_test"], reg_bundle["best_predictions"], best_name),
        use_container_width=True,
    )
with right:
    st.plotly_chart(
        plot_residuals(reg_bundle["best_predictions"], reg_bundle["residuals"]),
        use_container_width=True,
    )

comp_rows = [{"Model": name, **m} for name, m in reg_bundle["metrics"].items()]
comp_df = pd.DataFrame(comp_rows)

b1, b2 = st.columns(2)
with b1:
    st.plotly_chart(
        plot_model_comparison(comp_df, "Regression Model Comparison (MAE, RMSE, R²)"),
        use_container_width=True,
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
with b2:
    st.plotly_chart(
        plot_feature_importance(reg_bundle["feature_importances"], "Random Forest Feature Importance"),
        use_container_width=True,
    )
