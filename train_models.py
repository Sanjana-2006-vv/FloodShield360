"""
End-to-End Training Script for FloodShield 360°.

Usage:
    python train_models.py

Workflow:
1. Checks for `data/flood_dataset.csv`. If missing, creates a clearly labeled
   SYNTHETIC_DEMO dataset so the project remains runnable out of the box.
2. Inspects the raw dataset (schema, missing values, duplicates, targets).
3. Cleans and preprocesses the dataset transparently.
4. Trains Module A (Rainfall Regression), Module B (Flood Classification, if
   target is available), and Module C (K-Means Vulnerability Clustering).
5. Saves serialized model artifacts to `models/` using Joblib.
6. Prints genuine evaluation metrics (no fabricated numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generate_demo_dataset import generate_synthetic_demo_dataset
from src.data_loader import DEFAULT_DATASET_PATH, inspect_dataset, load_dataset
from src.data_preprocessing import clean_dataset
from src.regression import train_regression_models
from src.classification import train_classification_models
from src.clustering import train_clustering_model
from src.model_manager import save_artifact


def main() -> None:
    """Execute the full FloodShield 360° ML training pipeline."""
    print("=" * 68)
    print("  FLOODSHIELD 360° - MACHINE LEARNING TRAINING PIPELINE")
    print("=" * 68)

    # 1. Ensure dataset exists
    if not DEFAULT_DATASET_PATH.exists():
        print(f"[INFO] No CSV found at {DEFAULT_DATASET_PATH}.")
        print("[INFO] Generating clearly labeled SYNTHETIC_DEMO dataset...")
        generate_synthetic_demo_dataset(DEFAULT_DATASET_PATH)

    # 2. Load & inspect raw dataset
    raw_df = load_dataset(DEFAULT_DATASET_PATH)
    report = inspect_dataset(raw_df)
    print(f"\n[DATASET] Rows: {report['n_rows']} | Columns: {report['n_cols']}")
    print(f"[DATASET] Synthetic Demo: {report['is_synthetic']}")
    print(f"[DATASET] Missing cells: {report['missing_total']} | Duplicates: {report['duplicate_count']}")
    print(f"[DATASET] Date range: {report['date_range']}")
    print(f"[DATASET] Target available: {report['target_info']['available']} ({report['target_info']['column']})")

    # 3. Clean & preprocess
    cleaned_df, prep_log = clean_dataset(raw_df)
    print(f"\n[PREPROCESS] Rows before: {prep_log['rows_before']} -> after: {prep_log['rows_after']}")
    print(f"[PREPROCESS] Duplicates removed: {prep_log['duplicates_removed']}")
    print(f"[PREPROCESS] Columns imputed: {len(prep_log['missing_imputed'])}")

    summary_metrics: dict[str, object] = {
        "is_synthetic": report["is_synthetic"],
        "raw_rows": report["n_rows"],
        "cleaned_rows": prep_log["rows_after"],
        "date_range": report["date_range"],
        "regression": {},
        "classification": {},
        "clustering": {},
    }

    # 4. Module A: Regression
    print("\n--- Module A: Rainfall Prediction (Regression) ---")
    try:
        reg_bundle = train_regression_models(cleaned_df)
        save_artifact(reg_bundle, "regression")
        print(f"Best model: {reg_bundle['best_model_name']} ({reg_bundle['split_strategy']} split)")
        for name, m in reg_bundle["metrics"].items():
            print(f"  {name}: MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}, R2={m['R2']:.4f}")
        summary_metrics["regression"] = {
            "best_model": reg_bundle["best_model_name"],
            "metrics": reg_bundle["metrics"],
            "features": reg_bundle["feature_cols"],
            "split": reg_bundle["split_strategy"],
        }
    except Exception as exc:
        print(f"[WARN] Regression skipped: {exc}")

    # 5. Module B: Classification
    print("\n--- Module B: Flood-Risk Classification ---")
    try:
        clf_bundle = train_classification_models(cleaned_df)
        save_artifact(clf_bundle, "classification")
        print(f"Best model: {clf_bundle['best_model_name']} ({clf_bundle['split_strategy']} split)")
        for name, m in clf_bundle["metrics"].items():
            print(
                f"  {name}: Acc={m['Accuracy']:.4f}, Prec={m['Precision']:.4f}, "
                f"Rec={m['Recall']:.4f}, F1={m['F1']:.4f}, AUC={m['ROC_AUC']}"
            )
        summary_metrics["classification"] = {
            "best_model": clf_bundle["best_model_name"],
            "metrics": {
                k: {mk: mv for mk, mv in v.items() if mk not in {"roc_fpr", "roc_tpr"}}
                for k, v in clf_bundle["metrics"].items()
            },
            "features": clf_bundle["feature_cols"],
            "split": clf_bundle["split_strategy"],
        }
    except Exception as exc:
        print(f"[WARN] Classification skipped: {exc}")

    # 6. Module C: Clustering
    print("\n--- Module C: Flood Vulnerability Clustering (K-Means) ---")
    try:
        cluster_bundle = train_clustering_model(cleaned_df)
        save_artifact(cluster_bundle, "clustering")
        print(
            f"Selected k={cluster_bundle['n_clusters']} | "
            f"Silhouette Score={cluster_bundle['silhouette_score']:.4f}"
        )
        print(f"Cluster counts: {cluster_bundle['cluster_counts']}")
        summary_metrics["clustering"] = {
            "n_clusters": cluster_bundle["n_clusters"],
            "silhouette_score": cluster_bundle["silhouette_score"],
            "cluster_counts": cluster_bundle["cluster_counts"],
            "features": cluster_bundle["feature_cols"],
        }
    except Exception as exc:
        print(f"[WARN] Clustering skipped: {exc}")

    # 7. Save preprocessing metadata bundle
    prep_bundle = {
        "inspection_report": {
            k: v for k, v in report.items() if k not in {"missing_table", "summary_stats"}
        },
        "preprocessing_log": prep_log,
        "cleaned_columns": cleaned_df.columns.tolist(),
        "is_synthetic": report["is_synthetic"],
    }
    save_artifact(prep_bundle, "preprocessing")

    # Save machine-readable evaluation summary for docs transparency
    metrics_json = PROJECT_ROOT / "models" / "training_summary.json"
    metrics_json.write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    print("\n[DONE] Artifacts saved inside models/. Run: streamlit run app.py")


if __name__ == "__main__":
    main()
