"""Page 3: Flood Vulnerability Clustering (Module C - K-Means)."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset
from src.model_manager import load_artifact
from src.ui_theme import apply_theme, metric_card, render_sidebar_brand
from src.visualizations import plot_cluster_scatter, plot_elbow_and_silhouette


apply_theme("Vulnerability Clustering", "🔬")
cluster_bundle = load_artifact("clustering")
raw_df = load_dataset(DEFAULT_DATASET_PATH) if DEFAULT_DATASET_PATH.exists() else None
report = inspect_dataset(raw_df) if raw_df is not None else None
render_sidebar_brand(is_synthetic=bool(report and report["is_synthetic"]))

st.title("🔬 Environmental Pattern & Vulnerability Clustering")
st.caption("Module C — Unsupervised K-Means clustering with StandardScaler, Elbow Method & Silhouette Score.")

if cluster_bundle is None or raw_df is None:
    st.error("Clustering artifact not found. Run `python train_models.py` first.")
    st.stop()

cleaned_df, _ = clean_dataset(raw_df)
feat_cols = cluster_bundle["feature_cols"]

c1, c2, c3 = st.columns(3)
with c1:
    metric_card("Selected Clusters (k)", str(cluster_bundle["n_clusters"]), "Chosen by Silhouette Score")
with c2:
    metric_card("Silhouette Score", f"{cluster_bundle['silhouette_score']:.3f}", "Range: -1 to +1")
with c3:
    metric_card("Features Used", str(len(feat_cols)), ", ".join(feat_cols[:3]) + "...")

st.info(
    "Cluster descriptions below are computed objectively from standardized cluster centroids. "
    "FloodShield 360° does **not** automatically assume a cluster is 'safe' or 'dangerous'."
)

# Elbow & Silhouette
fig_elbow, fig_sil = plot_elbow_and_silhouette(
    cluster_bundle["k_values"],
    cluster_bundle["inertias"],
    cluster_bundle["silhouettes"],
)
el, si = st.columns(2)
with el:
    st.plotly_chart(fig_elbow, use_container_width=True)
with si:
    st.plotly_chart(fig_sil, use_container_width=True)

# Interactive Cluster Scatter
st.subheader("Interactive Cluster Visualization")
sx, sy = st.columns(2)
with sx:
    x_axis = st.selectbox("X-Axis Feature", feat_cols, index=0)
with sy:
    y_axis = st.selectbox("Y-Axis Feature", feat_cols, index=min(1, len(feat_cols) - 1))

st.plotly_chart(
    plot_cluster_scatter(cleaned_df, cluster_bundle["labels"], x_axis, y_axis),
    use_container_width=True,
)

# Cluster Profiles
st.subheader("Cluster Characteristics & Distribution")
counts = cluster_bundle["cluster_counts"]
descs = cluster_bundle["cluster_descriptions"]
flood_rates = cluster_bundle.get("cluster_flood_rates_pct")

profile_rows = []
for cid in sorted(counts.keys()):
    row = {
        "Cluster": f"Cluster {cid}",
        "Observations": counts[cid],
        "Share (%)": round(counts[cid] / max(len(cleaned_df), 1) * 100.0, 1),
    }
    if flood_rates and cid in flood_rates:
        row["Observed Flood Rate (%)"] = flood_rates[cid]
    row["Objective Description"] = descs.get(cid, "")
    profile_rows.append(row)

st.dataframe(pd.DataFrame(profile_rows), use_container_width=True, hide_index=True)

with st.expander("Cluster Feature Means (Raw Units)"):
    st.dataframe(cluster_bundle["cluster_means"], use_container_width=True)
