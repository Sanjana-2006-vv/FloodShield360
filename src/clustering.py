"""
Module C: Environmental Pattern & Vulnerability Clustering for FloodShield 360°.

Implements K-Means clustering with:
- Automatic selection of available numeric environmental features
- Median imputation + StandardScaler
- Elbow Method (inertia across k = 2..8)
- Silhouette Score evaluation
- Data-driven cluster descriptions derived strictly from actual cluster means
  (does NOT blindly label clusters as "safe" or "dangerous").
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data_loader import detect_columns


def select_clustering_features(df: pd.DataFrame) -> list[str]:
    """Select environmental numeric columns suitable for K-Means clustering."""
    detected = detect_columns(df)
    preferred_roles = [
        "rainfall",
        "temperature",
        "humidity",
        "wind_speed",
        "pressure",
        "river_level",
        "river_discharge",
    ]
    features: list[str] = []
    for role in preferred_roles:
        col = detected.get(role)
        if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)

    if len(features) < 2:
        skip = {detected.get("flood_target"), detected.get("latitude"), detected.get("longitude")}
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in skip and col not in features:
                features.append(col)

    return features


def _describe_cluster(
    cluster_mean: pd.Series,
    overall_mean: pd.Series,
    overall_std: pd.Series,
) -> str:
    """
    Generate an objective description comparing a cluster's mean values
    against the overall dataset mean using z-score bands.
    """
    traits: list[str] = []
    for col in cluster_mean.index:
        std = float(overall_std.get(col, 0.0))
        if std <= 1e-9:
            continue
        z = (float(cluster_mean[col]) - float(overall_mean[col])) / std
        pretty = col.replace("_", " ").title()
        if z >= 0.75:
            traits.append(f"higher {pretty}")
        elif z <= -0.75:
            traits.append(f"lower {pretty}")

    if not traits:
        return "Near-average environmental profile across selected features."
    return "Characterized by " + ", ".join(traits[:4]) + "."


def train_clustering_model(
    df: pd.DataFrame,
    n_clusters: int | None = None,
    k_range: tuple[int, int] = (2, 7),
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Run Elbow Method, Silhouette analysis, and fit final K-Means model.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.
    n_clusters : int | None
        Optional fixed cluster count. If None, chooses `k` maximizing
        Silhouette Score within `k_range`.
    k_range : tuple[int, int]
        Inclusive min/max values of k to evaluate.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Serializable clustering bundle with scaler, model, elbow curves,
        silhouette scores, cluster summary statistics, and objective labels.
    """
    feature_cols = select_clustering_features(df)
    if len(feature_cols) < 2:
        raise ValueError("At least 2 numeric environmental features are required for clustering.")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_raw = df[feature_cols].copy()
    X_imp = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imp)

    k_min, k_max = k_range
    max_allowed = max(2, min(k_max, len(df) - 1))
    k_values = list(range(k_min, max_allowed + 1))

    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        inertias.append(round(float(km.inertia_), 2))
        if len(np.unique(labels)) > 1:
            # Sample for speed on very large datasets while keeping determinism
            sample_n = min(1500, len(X_scaled))
            sil = float(
                silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=sample_n if sample_n < len(X_scaled) else None,
                    random_state=random_state,
                )
            )
            silhouettes.append(round(sil, 4))
        else:
            silhouettes.append(0.0)

    if n_clusters is None:
        best_idx = int(np.argmax(silhouettes))
        chosen_k = k_values[best_idx]
        best_sil = silhouettes[best_idx]
    else:
        chosen_k = max(2, min(int(n_clusters), max_allowed))
        km_tmp = KMeans(n_clusters=chosen_k, n_init=10, random_state=random_state)
        tmp_labels = km_tmp.fit_predict(X_scaled)
        best_sil = round(float(silhouette_score(X_scaled, tmp_labels)), 4)

    final_model = KMeans(n_clusters=chosen_k, n_init=10, random_state=random_state)
    final_labels = final_model.fit_predict(X_scaled)

    summary_df = pd.DataFrame(X_imp, columns=feature_cols)
    summary_df["cluster"] = final_labels

    overall_mean = summary_df[feature_cols].mean()
    overall_std = summary_df[feature_cols].std()
    cluster_means = summary_df.groupby("cluster")[feature_cols].mean().round(3)
    cluster_counts = summary_df["cluster"].value_counts().sort_index()

    # Optional observational flood rate per cluster (for interpretation only)
    detected = detect_columns(df)
    target_col = detected.get("flood_target")
    flood_rates: dict[int, float] | None = None
    if target_col and target_col in df.columns:
        tmp_target = pd.DataFrame({"cluster": final_labels, "target": df[target_col].values})
        flood_rates = {
            int(k): round(float(v) * 100.0, 1)
            for k, v in tmp_target.groupby("cluster")["target"].mean().items()
        }

    descriptions: dict[int, str] = {}
    for cid in cluster_means.index:
        descriptions[int(cid)] = _describe_cluster(
            cluster_means.loc[cid],
            overall_mean,
            overall_std,
        )

    return {
        "task": "clustering",
        "feature_cols": feature_cols,
        "n_clusters": int(chosen_k),
        "imputer": imputer,
        "scaler": scaler,
        "model": final_model,
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "silhouette_score": float(best_sil),
        "cluster_counts": {int(k): int(v) for k, v in cluster_counts.items()},
        "cluster_means": cluster_means,
        "cluster_descriptions": descriptions,
        "cluster_flood_rates_pct": flood_rates,
        "labels": final_labels.tolist(),
    }


def assign_cluster(bundle: dict[str, Any], input_values: dict[str, float]) -> int:
    """Assign a single environmental observation to its nearest K-Means cluster."""
    feature_cols: list[str] = bundle["feature_cols"]
    row = pd.DataFrame([{col: float(input_values.get(col, 0.0)) for col in feature_cols}])
    X_imp = bundle["imputer"].transform(row)
    X_scaled = bundle["scaler"].transform(X_imp)
    return int(bundle["model"].predict(X_scaled)[0])
