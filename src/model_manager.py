"""
Model Persistence and Metadata Manager for FloodShield 360°.

Saves and loads trained model bundles (`regression_model.pkl`,
`classification_model.pkl`, `clustering_model.pkl`, and `preprocessing.pkl`)
using Joblib, keeping model loading consistent across training scripts,
dashboard pages, and automated tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "regression": MODELS_DIR / "regression_model.pkl",
    "classification": MODELS_DIR / "classification_model.pkl",
    "clustering": MODELS_DIR / "clustering_model.pkl",
    "preprocessing": MODELS_DIR / "preprocessing.pkl",
}


def save_artifact(artifact: Any, name: str, models_dir: Path | None = None) -> Path:
    """Save a model bundle or preprocessing metadata artifact via Joblib."""
    target_dir = Path(models_dir) if models_dir else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{name}_model.pkl" if name != "preprocessing" else "preprocessing.pkl"
    path = target_dir / filename
    joblib.dump(artifact, path)
    return path


def load_artifact(name: str, models_dir: Path | None = None) -> Any | None:
    """Load a saved artifact if it exists, otherwise return None."""
    target_dir = Path(models_dir) if models_dir else MODELS_DIR
    filename = f"{name}_model.pkl" if name != "preprocessing" else "preprocessing.pkl"
    path = target_dir / filename
    if not path.exists():
        return None
    return joblib.load(path)


def get_model_status(models_dir: Path | None = None) -> dict[str, bool]:
    """Return existence status for each expected serialized model artifact."""
    target_dir = Path(models_dir) if models_dir else MODELS_DIR
    return {
        "regression": (target_dir / "regression_model.pkl").exists(),
        "classification": (target_dir / "classification_model.pkl").exists(),
        "clustering": (target_dir / "clustering_model.pkl").exists(),
        "preprocessing": (target_dir / "preprocessing.pkl").exists(),
    }


def load_all_artifacts(models_dir: Path | None = None) -> dict[str, Any]:
    """Load all available FloodShield 360° artifacts into a dictionary."""
    return {
        "regression": load_artifact("regression", models_dir),
        "classification": load_artifact("classification", models_dir),
        "clustering": load_artifact("clustering", models_dir),
        "preprocessing": load_artifact("preprocessing", models_dir),
    }
