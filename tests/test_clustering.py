"""Unit tests for Module C: K-Means Vulnerability Clustering."""

from __future__ import annotations

from src.clustering import assign_cluster
from src.model_manager import load_artifact


def test_clustering_bundle_and_assignment() -> None:
    bundle = load_artifact("clustering")
    assert bundle is not None
    assert bundle["n_clusters"] >= 2
    assert -1.0 <= bundle["silhouette_score"] <= 1.0
    assert len(bundle["cluster_counts"]) == bundle["n_clusters"]

    sample = {col: float(bundle["cluster_means"][col].mean()) for col in bundle["feature_cols"]}
    cid = assign_cluster(bundle, sample)
    assert 0 <= cid < bundle["n_clusters"]
