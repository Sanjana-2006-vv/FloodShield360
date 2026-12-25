"""Page 2: Flood-Risk Classification (Module B)."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import predict_flood_risk
from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset, get_feature_defaults, get_feature_ranges
from src.model_manager import load_artifact
from src.recommendations import RISK_COLORS, get_recommendations
from src.ui_theme import apply_theme, metric_card, render_sidebar_brand
from src.visualizations import plot_confusion_matrix, plot_roc_curve


apply_theme("Flood Classification", "🚨")
clf_bundle = load_artifact("classification")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🚨 Flood-Risk Classification")
st.caption("Module B — Calibrated Logistic Regression vs Random Forest Classifier.")

if clf_bundle is None or raw_df is None:
    st.error("Classification model artifact not found. Run `python train_models.py` first.")
    st.stop()

st.info(f"**Methodology Note:** {clf_bundle['risk_tier_note']}")

cleaned_df, _ = clean_dataset(raw_df)
feat_cols = clf_bundle["feature_cols"]
defaults = get_feature_defaults(cleaned_df, feat_cols)
ranges = get_feature_ranges(cleaned_df, feat_cols)

st.subheader("Predict Flood Risk for Environmental Inputs")
with st.form("clf_form"):
    cols = st.columns(3)
    inputs: dict[str, float] = {}
    for idx, feat in enumerate(feat_cols):
        f_min, f_max = ranges[feat]
        with cols[idx % 3]:
            inputs[feat] = st.number_input(
                label=feat.replace("_", " ").title(),
                min_value=float(f_min),
                max_value=float(f_max),
                value=float(max(f_min, min(f_max, defaults[feat]))),
                step=round((f_max - f_min) / 100.0, 3) or 0.1,
            )
    st.form_submit_button("Estimate Flood Risk", type="primary")

res = predict_flood_risk(clf_bundle, inputs)
best_name = clf_bundle["best_model_name"]
best_m = clf_bundle["metrics"][best_name]
tier = res["risk_category"]
color = RISK_COLORS.get(tier, "#38bdf8")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Predicted Class", res["label"], f"Model: {best_name}")
with c2:
    metric_card("Calibrated Probability", f"{res['probability_pct']:.1f}%", "Binary class=1 probability")
with c3:
    st.markdown(
        f"""
        <div class="fs-card">
            <div class="fs-card-title">Illustrative Risk Tier</div>
            <div class="fs-card-value" style="color:{color};">{tier}</div>
            <div class="fs-card-sub">Probability threshold band</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    metric_card("Best Test F1 / AUC", f"{best_m['F1']:.3f}", f"ROC-AUC: {best_m['ROC_AUC']}")

# Safety recommendation summary
rec = get_recommendations(tier)
with st.expander(f"Recommended Safety Actions — {rec['headline']}", expanded=True):
    for action in rec["actions"]:
        st.markdown(f"- {action}")
    st.caption(rec["disclaimer"])

st.divider()
st.subheader("Validation Metrics, Confusion Matrix & ROC Curve")
table_rows = []
for name, m in clf_bundle["metrics"].items():
    table_rows.append(
        {
            "Model": name,
            "Accuracy": m["Accuracy"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1-Score": m["F1"],
            "ROC-AUC": m["ROC_AUC"],
            "Calibrated": "Yes" if m.get("calibrated") else "No",
        }
    )
st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

l, r = st.columns(2)
with l:
    st.plotly_chart(
        plot_confusion_matrix(best_m["confusion_matrix"], f"Confusion Matrix — {best_name}"),
        use_container_width=True,
    )
with r:
    st.plotly_chart(plot_roc_curve(clf_bundle["metrics"]), use_container_width=True)
