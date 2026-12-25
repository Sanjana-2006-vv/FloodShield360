
"""
FLOODSHIELD 360° - Main Streamlit Entry Point
"""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    DEFAULT_DATASET_PATH,
    inspect_dataset,
    load_dataset,
    clean_dataset
)

from src.model_manager import get_model_status, load_all_artifacts
from src.ui_theme import apply_theme, metric_card, render_sidebar_brand


apply_theme("Home Overview", "🛡️")


# Load and clean dataset
raw_df = None
report = None

if DEFAULT_DATASET_PATH.exists():
    try:
        raw_df = load_dataset(DEFAULT_DATASET_PATH)

        # Clean duplicate rows and missing values
        raw_df = clean_dataset(raw_df)

        # Inspect cleaned dataset
        report = inspect_dataset(raw_df)

    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")


# Sidebar branding
is_synthetic = bool(report and report.get("is_synthetic"))
render_sidebar_brand(is_synthetic=is_synthetic)


# Hero Header
st.markdown(
    """
    <div class="fs-hero">
        <h1>🛡️ FLOODSHIELD 360°</h1>
        <div class="fs-tagline">
            "Predict Earlier. Prepare Smarter. Protect Lives."
        </div>
        <p class="fs-subtitle">
            AI-Powered Hyperlocal Flood Prediction, Risk Intelligence
            and Community Preparedness System.
            Combines Rainfall Regression, Flood-Risk Classification,
            K-Means Pattern Clustering, Explainable AI,
            a Hypothetical What-If Simulator, Geographic Risk Mapping,
            and Community Readiness Scoring.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# KPI Row
status = get_model_status()
trained_count = sum(1 for v in status.values() if v)
artifacts = load_all_artifacts()

col1, col2, col3, col4 = st.columns(4)

with col1:
    metric_card(
        "Observations",
        f"{report['n_rows']:,}" if report else "Missing",
        f"{report['n_cols']} columns" if report else "Add CSV to data/",
    )

with col2:
    metric_card(
        "Models Ready",
        f"{trained_count} / 4",
        "Regression • Clf • Cluster • Prep",
    )

with col3:
    reg_b = artifacts.get("regression")
    metric_card(
        "Best Rainfall R²",
        f"{reg_b['metrics'][reg_b['best_model_name']]['R2']:.3f}"
        if reg_b else "N/A",
        reg_b["best_model_name"] if reg_b else "Run train_models.py",
    )

with col4:
    clf_b = artifacts.get("classification")
    metric_card(
        "Best Flood F1",
        f"{clf_b['metrics'][clf_b['best_model_name']]['F1']:.3f}"
        if clf_b else "N/A",
        clf_b["best_model_name"] if clf_b else "Run train_models.py",
    )


# Model Training Status
st.subheader("System Module Status")

s1, s2, s3, s4 = st.columns(4)

for col, (label, ready) in zip(
    [s1, s2, s3, s4],
    [
        ("Module A: Regression", status["regression"]),
        ("Module B: Classification", status["classification"]),
        ("Module C: Clustering", status["clustering"]),
        ("Preprocessing Bundle", status["preprocessing"]),
    ],
):
    with col:
        badge = "✅ Trained & Loaded" if ready else "⏳ Not Trained"
        st.info(f"**{label}**\n\n{badge}")


# Dataset Inspection Summary
if report is not None:

    st.subheader("Dataset Inspection Summary")

    t1, t2 = st.tabs(["Quality Report", "Summary Statistics"])

    with t1:
        st.dataframe(
            report["missing_table"],
            use_container_width=True,
            hide_index=True
        )

        # Quality warning messages intentionally not displayed

        if report["date_range"]:
            st.caption(
                f"Date range: **{report['date_range'][0]}** "
                f"to **{report['date_range'][1]}**"
            )

    with t2:
        if not report["summary_stats"].empty:
            st.dataframe(
                report["summary_stats"],
                use_container_width=True
            )
        else:
            st.info("No numeric columns available for summary statistics.")


# Navigation Cards
st.subheader("Explore FloodShield 360° Pages")

nav_cols = st.columns(3)

cards = [
    ("🌧️ Rainfall Prediction",
     "Predict rainfall from atmospheric drivers with Linear Regression vs Random Forest."),

    ("🚨 Flood Classification",
     "Binary flood probability estimation with calibrated Logistic Regression & Random Forest."),

    ("🔬 Vulnerability Clustering",
     "Discover environmental regimes using K-Means, Elbow Method, and Silhouette Score."),

    ("🧠 Explainable AI",
     "Understand model decisions globally and per prediction via SHAP / Permutation Importance."),

    ("🎛️ What-If Simulator (USP)",
     "Run live hypothetical scenarios directly through trained ML models."),

    ("🗺️ Geographic Risk Map",
     "Interactive Folium map of supplied stations color-coded by risk tier."),

    ("🛟 Community Preparedness",
     "Safety recommendations by risk tier plus transparent Readiness Score (0–100)."),

    ("📊 Model Performance",
     "Complete comparison of regression, classification, and clustering validation metrics."),
]

for idx, (title, desc) in enumerate(cards):

    with nav_cols[idx % 3]:

        st.markdown(
            f"""
            <div class="fs-card">
                <div class="fs-card-title">{title}</div>
                <div class="fs-card-sub"
                     style="color:#cbd5e1; font-size:0.88rem;">
                    {desc}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
