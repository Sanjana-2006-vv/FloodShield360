"""
Module B: Flood-Risk Classification for FloodShield 360°.

Trains and compares two binary classification models when a flood target
column is available:
1. Logistic Regression (with balanced class weights)
2. Random Forest Classifier (with balanced class weights)

Uses chronological train/test splitting to prevent time-series data leakage,
applies probability calibration (CalibratedClassifierCV with sigmoid scaling),
and reports Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.

IMPORTANT:
If the dataset only provides binary labels (0/1), this module explicitly trains
a BINARY classifier and documents that Low/Moderate/High/Critical display tiers
are probability-threshold bands—not a separately trained four-class model.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import detect_columns
from src.data_preprocessing import chronological_split
from src.recommendations import probability_to_risk_category


def select_classification_features(df: pd.DataFrame, target_col: str) -> list[str]:
    """Select environmental and hydrological features without leaking the target."""
    detected = detect_columns(df)
    excluded = {
        target_col,
        detected.get("latitude"),
        detected.get("longitude"),
        detected.get("date"),
        "month",
        "day_of_year",
    }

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
        if col and col in df.columns and col not in excluded and pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)

    for cal_col in ["month_sin", "month_cos"]:
        if cal_col in df.columns and cal_col not in features:
            features.append(cal_col)

    if not features:
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in excluded:
                features.append(col)

    return features


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, Any]:
    """Calculate Accuracy, Precision, Recall, F1, ROC-AUC, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    auc: float | None = None
    fpr: list[float] = []
    tpr: list[float] = []
    if y_prob is not None and len(np.unique(y_true)) == 2:
        auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        fpr = [round(float(x), 4) for x in fpr_arr]
        tpr = [round(float(x), 4) for x in tpr_arr]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": auc,
        "confusion_matrix": cm,
        "roc_fpr": fpr,
        "roc_tpr": tpr,
    }


def train_classification_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train, calibrate, and compare Logistic Regression and Random Forest Classifier.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from `clean_dataset()`.
    test_size : float
        Chronological holdout proportion.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Serializable classification bundle containing best calibrated model,
        raw uncalibrated pipelines (useful for SHAP TreeExplainer), metrics,
        feature importances, and risk-tier documentation.
    """
    detected = detect_columns(df)
    target_col = detected.get("flood_target")
    if not target_col or target_col not in df.columns:
        raise ValueError(
            "No flood occurrence target column found. FloodShield 360° never "
            "fabricates missing flood labels silently."
        )

    unique_vals = sorted(df[target_col].dropna().unique().tolist())
    if len(unique_vals) < 2:
        raise ValueError(
            f"Target column '{target_col}' has fewer than 2 unique classes: {unique_vals}."
        )

    feature_cols = select_classification_features(df, target_col)
    if not feature_cols:
        raise ValueError("No valid numeric feature columns available for classification.")

    date_col = detected.get("date")
    split_strategy = "chronological" if (date_col and date_col in df.columns) else "sequential"
    train_df, test_df = chronological_split(df, test_size=test_size, date_col=date_col)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=int)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=int)

    base_models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    calibrated_models: dict[str, Any] = {}
    metrics: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}

    for name, pipe in base_models.items():
        # Fit base pipeline (kept for explainability with SHAP/permutation)
        pipe.fit(X_train, y_train)

        # Calibrate probabilities using 3-fold sigmoid scaling when sufficient samples exist
        pos_count = int(y_train.sum())
        neg_count = int(len(y_train) - pos_count)
        is_calibrated = False
        if min(pos_count, neg_count) >= 6:
            cal_clf = CalibratedClassifierCV(
                estimator=pipe,
                method="sigmoid",
                cv=3,
            )
            cal_clf.fit(X_train, y_train)
            estimator_for_eval = cal_clf
            is_calibrated = True
        else:
            estimator_for_eval = pipe

        calibrated_models[name] = estimator_for_eval
        y_prob = estimator_for_eval.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        m = _compute_classification_metrics(y_test, y_pred, y_prob)
        m["calibrated"] = is_calibrated
        metrics[name] = m
        probabilities[name] = y_prob

    # Select best model by F1-score (tie-break by ROC-AUC)
    best_model_name = max(
        metrics,
        key=lambda m: (metrics[m]["F1"], metrics[m]["ROC_AUC"] or 0.0),
    )

    rf_model = base_models["Random Forest Classifier"].named_steps["model"]
    rf_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(feature_cols, rf_model.feature_importances_)
    }

    class_dist_train = {
        str(k): int(v) for k, v in pd.Series(y_train).value_counts().sort_index().items()
    }
    class_dist_test = {
        str(k): int(v) for k, v in pd.Series(y_test).value_counts().sort_index().items()
    }

    return {
        "task": "classification",
        "target_col": target_col,
        "feature_cols": feature_cols,
        "is_binary": len(unique_vals) == 2,
        "risk_tier_note": (
            "Model is trained on binary labels (0 = No Flood, 1 = Flood). "
            "Low/Moderate/High/Critical display categories are probability-threshold "
            "bands (0–25%, 25–50%, 50–75%, 75–100%) for clearer risk communication."
        ),
        "split_strategy": split_strategy,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "class_distribution_train": class_dist_train,
        "class_distribution_test": class_dist_test,
        "best_model_name": best_model_name,
        "best_model": calibrated_models[best_model_name],
        "best_base_model": base_models[best_model_name],
        "models": calibrated_models,
        "base_models": base_models,
        "metrics": metrics,
        "y_test": y_test,
        "probabilities": probabilities,
        "feature_importances": dict(
            sorted(rf_importances.items(), key=lambda x: x[1], reverse=True)
        ),
        "background_sample": X_train.sample(min(150, len(X_train)), random_state=random_state),
    }


def predict_flood_risk(bundle: dict[str, Any], input_values: dict[str, float]) -> dict[str, Any]:
    """
    Predict binary flood class, calibrated probability, and risk tier.

    Parameters
    ----------
    bundle : dict[str, Any]
        Saved classification bundle.
    input_values : dict[str, float]
        Feature mapping matching `bundle["feature_cols"]`.

    Returns
    -------
    dict[str, Any]
        Predicted class (0/1), probability (0..1), percentage, and tier label.
    """
    feature_cols: list[str] = bundle["feature_cols"]
    row = pd.DataFrame([{col: float(input_values.get(col, 0.0)) for col in feature_cols}])
    prob = float(bundle["best_model"].predict_proba(row)[0, 1])
    pred_class = int(prob >= 0.5)
    tier = probability_to_risk_category(prob)
    return {
        "predicted_class": pred_class,
        "label": "Flood Likely" if pred_class == 1 else "No Flood Predicted",
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100.0, 1),
        "risk_category": tier,
    }
