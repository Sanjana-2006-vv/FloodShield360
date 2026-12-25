"""
Module A: Rainfall Prediction (Regression) for FloodShield 360°.

Trains and compares two regression models to predict rainfall using
non-leaking environmental and seasonal features:
1. Linear Regression (baseline)
2. Random Forest Regressor (non-linear ensemble)

Uses chronological train/test splitting when timestamps are available to
prevent data leakage. Evaluates with MAE, RMSE, and R², selects the better
validated model (lowest RMSE on the test set), and returns a serializable
bundle suitable for Joblib persistence and interactive dashboard predictions.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import detect_columns
from src.data_preprocessing import chronological_split


def select_regression_features(df: pd.DataFrame, target_col: str) -> list[str]:
    """
    Select appropriate numeric features for rainfall prediction.

    Excludes the target itself, coordinates, target flood label, and any
    downstream hydrological variables (river_level, river_discharge) that are
    consequences of rainfall rather than independent meteorological drivers.
    """
    detected = detect_columns(df)
    excluded = {
        target_col,
        detected.get("flood_target"),
        detected.get("latitude"),
        detected.get("longitude"),
        detected.get("date"),
        detected.get("river_level"),
        detected.get("river_discharge"),
        "month",
        "day_of_year",
    }

    preferred_roles = ["temperature", "humidity", "wind_speed", "pressure"]
    features: list[str] = []
    for role in preferred_roles:
        col = detected.get(role)
        if col and col in df.columns and col not in excluded and pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)

    for cal_col in ["month_sin", "month_cos"]:
        if cal_col in df.columns and cal_col not in features:
            features.append(cal_col)

    # Fallback: include other numeric environmental columns if preferred ones are absent
    if not features:
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in excluded:
                features.append(col)

    return features


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² rounded for readable reporting."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


def train_regression_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train Linear Regression and Random Forest Regressor on cleaned data.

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
        Complete regression bundle including best model, all model pipelines,
        evaluation metrics, test predictions, residuals, and feature importances.
    """
    detected = detect_columns(df)
    target_col = detected.get("rainfall")
    if not target_col or target_col not in df.columns:
        raise ValueError("Rainfall target column not found in dataset.")

    feature_cols = select_regression_features(df, target_col)
    if not feature_cols:
        raise ValueError("No valid numeric feature columns available for regression.")

    date_col = detected.get("date")
    split_strategy = "chronological" if (date_col and date_col in df.columns) else "sequential"
    train_df, test_df = chronological_split(df, test_size=test_size, date_col=date_col)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=float)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=float)

    pipelines: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=3,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        # Rainfall cannot physically be negative
        y_pred = np.clip(pipe.predict(X_test), 0.0, None)
        metrics[name] = _compute_regression_metrics(y_test, y_pred)
        predictions[name] = y_pred

    # Select best model by lowest RMSE
    best_model_name = min(metrics, key=lambda m: metrics[m]["RMSE"])
    best_pipeline = pipelines[best_model_name]
    best_preds = predictions[best_model_name]

    # Extract feature importance (RF importances or standardized linear coef magnitude)
    rf_model = pipelines["Random Forest Regressor"].named_steps["model"]
    rf_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(feature_cols, rf_model.feature_importances_)
    }
    lr_model = pipelines["Linear Regression"].named_steps["model"]
    lr_coefs = {
        feat: round(float(coef), 4)
        for feat, coef in zip(feature_cols, lr_model.coef_)
    }

    return {
        "task": "regression",
        "target_col": target_col,
        "feature_cols": feature_cols,
        "split_strategy": split_strategy,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "best_model_name": best_model_name,
        "best_model": best_pipeline,
        "models": pipelines,
        "metrics": metrics,
        "y_test": y_test,
        "predictions": predictions,
        "best_predictions": best_preds,
        "residuals": y_test - best_preds,
        "feature_importances": dict(
            sorted(rf_importances.items(), key=lambda x: x[1], reverse=True)
        ),
        "linear_coefficients": lr_coefs,
        "background_sample": X_train.sample(min(150, len(X_train)), random_state=random_state),
    }


def predict_rainfall(bundle: dict[str, Any], input_values: dict[str, float]) -> float:
    """
    Predict rainfall (mm) for a single environmental observation.

    Parameters
    ----------
    bundle : dict[str, Any]
        Saved regression bundle produced by `train_regression_models()`.
    input_values : dict[str, float]
        Feature dictionary matching `bundle["feature_cols"]`.

    Returns
    -------
    float
        Non-negative predicted rainfall.
    """
    feature_cols: list[str] = bundle["feature_cols"]
    row = pd.DataFrame([{col: float(input_values.get(col, 0.0)) for col in feature_cols}])
    pred = float(bundle["best_model"].predict(row)[0])
    return round(max(0.0, pred), 2)
