"""Page 8: Consolidated Model Performance Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.model_manager import load_all_artifacts
from src.ui_theme import apply_theme, render_sidebar_brand
from src.visualizations import (
    plot_confusion_matrix,
    plot_elbow_and_silhouette,
    plot_model_comparison,
    plot_roc_curve,
)


apply_theme("Model Performance", "📊")
artifacts = load_all_artifacts()
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("📊 Model Performance Summary")
st.caption("Consolidated evaluation across Regression, Classification, and Clustering modules.")

reg_b = artifacts.get("regression")
clf_b = artifacts.get("classification")
clu_b = artifacts.get("clustering")

t_reg, t_clf, t_clu = st.tabs([
    "Module A: Regression",
    "Module B: Classification",
    "Module C: Clustering",
])

with t_reg:
    if reg_b is None:
        st.warning("Regression model not trained yet. Run `python train_models.py`.")
    else:
        st.markdown(f"**Best Model:** `{reg_b['best_model_name']}` | **Split:** `{reg_b['split_strategy']}` "
                    f"(Train: {reg_b['train_size']}, Test: {reg_b['test_size']})")
        rows = [{"Model": name, **m} for name, m in reg_b["metrics"].items()]
        df_reg = pd.DataFrame(rows)
        st.dataframe(df_reg, use_container_width=True, hide_index=True)
        st.plotly_chart(
            plot_model_comparison(df_reg, "Regression Model Metrics Comparison"),
            use_container_width=True,
        )

with t_clf:
    if clf_b is None:
        st.warning("Classification model not trained yet. Run `python train_models.py`.")
    else:
        st.markdown(f"**Best Model:** `{clf_b['best_model_name']}` | **Split:** `{clf_b['split_strategy']}` "
                    f"(Train: {clf_b['train_size']}, Test: {clf_b['test_size']})")
        rows = []
        for name, m in clf_b["metrics"].items():
            rows.append({
                "Model": name,
                "Accuracy": m["Accuracy"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F1": m["F1"],
                "ROC-AUC": m["ROC_AUC"],
                "Calibrated": "Yes" if m.get("calibrated") else "No",
            })
        df_clf = pd.DataFrame(rows)
        st.dataframe(df_clf, use_container_width=True, hide_index=True)
        l, r = st.columns(2)
        with l:
            best_cm = clf_b["metrics"][clf_b["best_model_name"]]["confusion_matrix"]
            st.plotly_chart(
                plot_confusion_matrix(best_cm, f"Confusion Matrix — {clf_b['best_model_name']}"),
                use_container_width=True,
            )
        with r:
            st.plotly_chart(plot_roc_curve(clf_b["metrics"]), use_container_width=True)

with t_clu:
    if clu_b is None:
        st.warning("Clustering model not trained yet. Run `python train_models.py`.")
    else:
        st.markdown(
            f"**Selected Clusters (k):** `{clu_b['n_clusters']}` | "
            f"**Silhouette Score:** `{clu_b['silhouette_score']:.4f}`"
        )
        fig_e, fig_s = plot_elbow_and_silhouette(
            clu_b["k_values"], clu_b["inertias"], clu_b["silhouettes"]
        )
        l, r = st.columns(2)
        with l:
            st.plotly_chart(fig_e, use_container_width=True)
        with r:
            st.plotly_chart(fig_s, use_container_width=True)
