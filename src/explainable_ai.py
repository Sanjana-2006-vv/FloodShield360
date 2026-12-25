"""
Explainable AI (XAI) Module for FloodShield 360°.

Computes global and local feature-impact explanations for trained models:
- Uses SHAP (`TreeExplainer`) when compatible with tree-based models.
- Gracefully falls back to Permutation Feature Importance (global) and
  perturbation sensitivity (local) if SHAP is unavailable or incompatible.
- Translates numeric contributions into clear, plain-language explanations
  suitable for hackathon demos and non-technical stakeholders.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


def compute_global_importance(
    pipeline_or_model: Any,
    X_sample: pd.DataFrame,
    y_sample: np.ndarray | None = None,
    feature_cols: list[str] | None = None,
    task: str = "classification",
) -> dict[str, Any]:
    """
    Compute global feature importance using SHAP if compatible, else
    Permutation Feature Importance or native model importances.
    """
    cols = feature_cols or X_sample.columns.tolist()
    X_clean = X_sample[cols].copy().fillna(X_sample[cols].median())

    # Attempt SHAP for tree-based sklearn estimators inside a Pipeline
    estimator = pipeline_or_model
    X_transformed = X_clean
    if hasattr(pipeline_or_model, "named_steps"):
        steps = list(pipeline_or_model.named_steps.items())
        estimator = steps[-1][1]
        for _, transformer in steps[:-1]:
            X_transformed = transformer.transform(X_transformed)
        X_transformed = pd.DataFrame(X_transformed, columns=cols)

    is_tree = hasattr(estimator, "estimators_") and hasattr(estimator, "feature_importances_")

    if SHAP_AVAILABLE and is_tree:
        try:
            explainer = shap.TreeExplainer(estimator)
            sample_eval = X_transformed.iloc[: min(120, len(X_transformed))]
            shap_vals = explainer.shap_values(sample_eval)

            # Normalize SHAP output across SHAP versions and binary/regression tasks
            if isinstance(shap_vals, list):
                sv = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
            else:
                sv = np.asarray(shap_vals)
                if sv.ndim == 3:
                    sv = sv[:, :, 1]

            mean_abs = np.abs(sv).mean(axis=0)
            imp_dict = {
                col: round(float(val), 5)
                for col, val in zip(cols, mean_abs)
            }
            sorted_imp = dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True))
            return {
                "method": "SHAP (TreeExplainer)",
                "importances": sorted_imp,
                "shap_values": sv,
                "X_eval": sample_eval,
                "note": "Mean absolute SHAP value measures average impact on model output.",
            }
        except Exception:
            pass

    # Fallback 1: Permutation Feature Importance (if ground-truth y is provided)
    if y_sample is not None and len(y_sample) == len(X_clean):
        try:
            scoring = "f1" if task == "classification" else "neg_root_mean_squared_error"
            perm = permutation_importance(
                pipeline_or_model,
                X_clean,
                y_sample,
                n_repeats=8,
                random_state=42,
                scoring=scoring,
            )
            imp_dict = {
                col: round(float(max(0.0, val)), 5)
                for col, val in zip(cols, perm.importances_mean)
            }
            sorted_imp = dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True))
            return {
                "method": "Permutation Feature Importance",
                "importances": sorted_imp,
                "shap_values": None,
                "X_eval": X_clean,
                "note": "Measures performance drop when each feature is randomly shuffled.",
            }
        except Exception:
            pass

    # Fallback 2: Native model importances or coefficient magnitude
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_)
        method = "Tree Feature Importance (Gini/Variance)"
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_)).ravel()
        method = "Standardized Coefficient Magnitude"
    else:
        raw = np.ones(len(cols)) / max(len(cols), 1)
        method = "Uniform Fallback"

    imp_dict = {col: round(float(val), 5) for col, val in zip(cols, raw)}
    return {
        "method": method,
        "importances": dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)),
        "shap_values": None,
        "X_eval": X_clean,
        "note": "Global relative importance derived directly from the trained estimator.",
    }


def explain_single_prediction(
    pipeline_or_model: Any,
    input_values: dict[str, float],
    background_df: pd.DataFrame,
    feature_cols: list[str],
    task: str = "classification",
) -> dict[str, Any]:
    """
    Generate local per-feature contribution breakdown for a single input row.

    Uses SHAP TreeExplainer when available; otherwise uses baseline-median
    perturbation sensitivity (measuring how much the prediction shifts when
    each feature moves from the dataset median to the user's input value).
    """
    row_df = pd.DataFrame([{col: float(input_values.get(col, 0.0)) for col in feature_cols}])
    medians = background_df[feature_cols].median()

    estimator = pipeline_or_model
    row_transformed = row_df.copy()
    if hasattr(pipeline_or_model, "named_steps"):
        steps = list(pipeline_or_model.named_steps.items())
        estimator = steps[-1][1]
        for _, transformer in steps[:-1]:
            row_transformed = transformer.transform(row_transformed)
        row_transformed = pd.DataFrame(row_transformed, columns=feature_cols)

    is_tree = hasattr(estimator, "estimators_") and hasattr(estimator, "feature_importances_")

    if SHAP_AVAILABLE and is_tree:
        try:
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(row_transformed)
            if isinstance(shap_vals, list):
                sv = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])[0]
            else:
                sv = np.asarray(shap_vals)
                if sv.ndim == 3:
                    sv = sv[0, :, 1]
                elif sv.ndim == 2:
                    sv = sv[0]

            contributions = {col: round(float(v), 5) for col, v in zip(feature_cols, sv)}
            sorted_contribs = dict(
                sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
            )
            return {
                "method": "SHAP (Local TreeExplainer)",
                "contributions": sorted_contribs,
                "summary_text": _build_plain_language_summary(sorted_contribs, task),
            }
        except Exception:
            pass

    # Fallback: baseline-median sensitivity
    def _score_fn(df_in: pd.DataFrame) -> float:
        if task == "classification" and hasattr(pipeline_or_model, "predict_proba"):
            return float(pipeline_or_model.predict_proba(df_in)[0, 1])
        return float(pipeline_or_model.predict(df_in)[0])

    baseline_row = pd.DataFrame([medians.to_dict()])
    baseline_score = _score_fn(baseline_row)

    contributions = {}
    for col in feature_cols:
        perturbed = baseline_row.copy()
        perturbed.loc[0, col] = row_df.loc[0, col]
        delta = _score_fn(perturbed) - baseline_score
        contributions[col] = round(float(delta), 5)

    sorted_contribs = dict(
        sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    )
    return {
        "method": "Baseline-Median Sensitivity",
        "contributions": sorted_contribs,
        "summary_text": _build_plain_language_summary(sorted_contribs, task),
    }


def _build_plain_language_summary(contributions: dict[str, float], task: str) -> str:
    """Translate top local feature contributions into readable prose."""
    if not contributions:
        return "No feature contributions could be computed for this observation."

    items = list(contributions.items())[:3]
    target_phrase = "predicted flood risk" if task == "classification" else "predicted rainfall"
    parts: list[str] = []
    for feat, val in items:
        pretty = feat.replace("_", " ").title()
        direction = "increased" if val > 0 else "decreased"
        parts.append(f"{pretty} {direction} the {target_phrase} ({val:+.4f})")

    return "Main drivers: " + "; ".join(parts) + "."
