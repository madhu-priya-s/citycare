"""Shared evaluation helpers and metrics persistence for CityCare models."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from src.config import MODEL_METRICS_PATH, ensure_directories


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute genuine test-set regression metrics: MAE, RMSE, and R2."""
    return {
        "mae": float(round(mean_absolute_error(y_true, y_pred), 4)),
        "rmse": float(round(root_mean_squared_error(y_true, y_pred), 4)),
        "r2": float(round(r2_score(y_true, y_pred), 4)),
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Dict[str, Any]:
    """Compute genuine test-set classification metrics, confusion matrix, and report."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def save_all_metrics(metrics: Dict[str, Any], path: Path = MODEL_METRICS_PATH) -> None:
    """Persist evaluation metrics to JSON."""
    ensure_directories()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_all_metrics(path: Path = MODEL_METRICS_PATH) -> Dict[str, Any]:
    """Load saved evaluation metrics from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {path}. Run 'python train_all.py' first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
