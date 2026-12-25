"""
Interactive Plotly Visualizations for FloodShield 360°.

Provides consistent dark-navy and cyan-accented charts across all Streamlit
pages: Actual vs Predicted rainfall, Residual plots, Model comparison bars,
Confusion matrix heatmaps, ROC curves, Elbow/Silhouette plots, Cluster scatter,
and Explainable AI contribution charts.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


NAVY_BG = "#0a192f"
CARD_BG = "#112240"
CYAN = "#22d3ee"
TEAL = "#14b8a6"
AMBER = "#f59e0b"
ORANGE = "#f97316"
RED = "#ef4444"
TEXT = "#f8fafc"
MUTED = "#94a3b8"


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent FloodShield 360° dark navy theme to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=16)),
        paper_bgcolor="rgba(17, 34, 64, 0.85)",
        plot_bgcolor="rgba(10, 25, 47, 0.9)",
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=45, r=25, t=50, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor="rgba(148, 163, 184, 0.3)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor="rgba(148, 163, 184, 0.3)"),
    )
    return fig


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    """Scatter plot comparing actual vs predicted rainfall with y=x reference line."""
    max_val = float(max(np.max(y_true), np.max(y_pred), 1.0))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Predictions",
            marker=dict(color=CYAN, size=6, opacity=0.65),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=AMBER, dash="dash", width=2),
        )
    )
    fig.update_xaxes(title_text="Actual Rainfall (mm)")
    fig.update_yaxes(title_text="Predicted Rainfall (mm)")
    return _apply_dark_layout(fig, f"Actual vs Predicted Rainfall — {model_name}")


def plot_residuals(y_pred: np.ndarray, residuals: np.ndarray) -> go.Figure:
    """Residual error plot (Actual - Predicted) vs Predicted rainfall."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color=TEAL, size=6, opacity=0.65),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=RED)
    fig.update_xaxes(title_text="Predicted Rainfall (mm)")
    fig.update_yaxes(title_text="Residual Error (Actual - Predicted)")
    return _apply_dark_layout(fig, "Residual Plot")


def plot_feature_importance(importances: dict[str, float], title: str = "Feature Importance") -> go.Figure:
    """Horizontal bar chart of ranked feature importances."""
    items = sorted(importances.items(), key=lambda x: x[1])
    labels = [k.replace("_", " ").title() for k, _ in items]
    values = [v for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=CYAN, line=dict(color="#0891b2", width=1)),
        )
    )
    fig.update_xaxes(title_text="Importance / Impact")
    return _apply_dark_layout(fig, title, height=max(300, 40 * len(labels) + 120))


def plot_local_contributions(contributions: dict[str, float], title: str = "Individual Prediction Explanation") -> go.Figure:
    """Diverging horizontal bar chart showing positive vs negative feature drivers."""
    items = sorted(contributions.items(), key=lambda x: abs(x[1]))
    labels = [k.replace("_", " ").title() for k, _ in items]
    values = [v for _, v in items]
    colors = [RED if v > 0 else TEAL for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
        )
    )
    fig.add_vline(x=0, line_color=TEXT, line_width=1)
    fig.update_xaxes(title_text="Contribution to Prediction (+ increases risk/output)")
    return _apply_dark_layout(fig, title, height=max(300, 42 * len(labels) + 120))


def plot_confusion_matrix(cm: list[list[int]], title: str = "Confusion Matrix") -> go.Figure:
    """Annotated heatmap for binary flood-risk confusion matrix."""
    z = np.array(cm)
    labels = ["No Flood (0)", "Flood (1)"]
    text = [[str(val) for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Predicted: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=18, color=TEXT),
            colorscale=[[0, "#0f2744"], [1, "#06b6d4"]],
            showscale=True,
        )
    )
    return _apply_dark_layout(fig, title, height=360)


def plot_roc_curve(metrics_dict: dict[str, dict[str, Any]]) -> go.Figure:
    """Overlay ROC curves for all evaluated classifiers."""
    fig = go.Figure()
    colors = [CYAN, AMBER, TEAL]
    for idx, (name, m) in enumerate(metrics_dict.items()):
        if m.get("roc_fpr") and m.get("roc_tpr"):
            auc_val = m.get("ROC_AUC", 0.0)
            fig.add_trace(
                go.Scatter(
                    x=m["roc_fpr"],
                    y=m["roc_tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                    line=dict(color=colors[idx % len(colors)], width=2.5),
                )
            )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=MUTED, dash="dash"),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _apply_dark_layout(fig, "ROC Curve Comparison")


def plot_model_comparison(metrics_df: pd.DataFrame, title: str) -> go.Figure:
    """Grouped bar chart comparing evaluation metrics across models."""
    melted = metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=[CYAN, AMBER, TEAL],
    )
    return _apply_dark_layout(fig, title)


def plot_elbow_and_silhouette(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float],
) -> tuple[go.Figure, go.Figure]:
    """Return Elbow inertia curve and Silhouette score curve."""
    fig_elbow = go.Figure(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            line=dict(color=CYAN, width=2.5),
            marker=dict(size=8, color=AMBER),
        )
    )
    fig_elbow.update_xaxes(title_text="Number of Clusters (k)")
    fig_elbow.update_yaxes(title_text="Inertia (Within-Cluster SSE)")
    _apply_dark_layout(fig_elbow, "Elbow Method", height=320)

    fig_sil = go.Figure(
        go.Scatter(
            x=k_values,
            y=silhouettes,
            mode="lines+markers",
            line=dict(color=TEAL, width=2.5),
            marker=dict(size=8, color=CYAN),
        )
    )
    fig_sil.update_xaxes(title_text="Number of Clusters (k)")
    fig_sil.update_yaxes(title_text="Silhouette Score")
    _apply_dark_layout(fig_sil, "Silhouette Score by k", height=320)
    return fig_elbow, fig_sil


def plot_cluster_scatter(
    df: pd.DataFrame,
    labels: list[int],
    x_col: str,
    y_col: str,
) -> go.Figure:
    """Interactive 2D scatter plot colored by K-Means cluster assignment."""
    plot_df = df[[x_col, y_col]].copy()
    plot_df["Cluster"] = [f"Cluster {c}" for c in labels]
    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color="Cluster",
        opacity=0.72,
        color_discrete_sequence=[CYAN, AMBER, TEAL, ORANGE, "#a78bfa", RED],
    )
    fig.update_xaxes(title_text=x_col.replace("_", " ").title())
    fig.update_yaxes(title_text=y_col.replace("_", " ").title())
    return _apply_dark_layout(fig, f"Cluster Patterns: {x_col} vs {y_col}", height=420)


def plot_scenario_comparison(
    base_prob_pct: float,
    mod_prob_pct: float,
    base_rain: float | None = None,
    mod_rain: float | None = None,
) -> go.Figure:
    """Side-by-side comparison bar chart for the What-If Flood Simulator."""
    categories = ["Flood Risk Probability (%)"]
    base_vals = [base_prob_pct]
    mod_vals = [mod_prob_pct]

    if base_rain is not None and mod_rain is not None:
        categories.append("Predicted Rainfall (mm)")
        base_vals.append(base_rain)
        mod_vals.append(mod_rain)

    fig = go.Figure(
        data=[
            go.Bar(name="Baseline Scenario", x=categories, y=base_vals, marker_color=MUTED),
            go.Bar(name="Modified Scenario", x=categories, y=mod_vals, marker_color=CYAN),
        ]
    )
    fig.update_layout(barmode="group")
    return _apply_dark_layout(fig, "Baseline vs Hypothetical Scenario Comparison", height=360)
