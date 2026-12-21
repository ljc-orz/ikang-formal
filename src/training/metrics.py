"""Binary classification metric helpers."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_fscore_support,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def select_youden_threshold(targets: np.ndarray, probabilities: np.ndarray) -> float:
    if len(np.unique(targets)) < 2:
        return 0.5
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        targets, probabilities
    )
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    scores = true_positive_rate - false_positive_rate
    scores[~finite] = -np.inf
    return float(thresholds[int(np.argmax(scores))])


def binary_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.size == 0:
        raise ValueError("cannot compute metrics for an empty target array")
    threshold = (
        select_youden_threshold(targets, probabilities)
        if threshold is None
        else float(threshold)
    )
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    if len(np.unique(targets)) < 2:
        auroc = math.nan
        auprc = math.nan
    else:
        auroc = float(roc_auc_score(targets, probabilities))
        auprc = float(average_precision_score(targets, probabilities))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "threshold": threshold,
    }


def multiclass_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Three-class metrics; undefined per-class and full macro AUCs remain NaN."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(targets), 3):
        raise ValueError("three-class probabilities must have shape [patients, 3]")
    if not np.isin(targets, (0, 1, 2)).all():
        raise ValueError("three-class metric targets must be 0, 1 or 2")
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predicted, labels=[0, 1, 2], zero_division=0
    )
    matrix = confusion_matrix(targets, predicted, labels=[0, 1, 2])
    metrics = {
        "accuracy": float((predicted == targets).mean()) if len(targets) else math.nan,
        "macro_f1": float(f1.mean()) if len(targets) else math.nan,
    }
    aucs, aps = [], []
    for label in range(3):
        binary = targets == label
        both = binary.any() and (~binary).any()
        auc = float(roc_auc_score(binary, probabilities[:, label])) if both else math.nan
        ap = float(average_precision_score(binary, probabilities[:, label])) if both else math.nan
        aucs.append(auc)
        aps.append(ap)
        metrics.update({
            f"class_{label}_auroc": auc,
            f"class_{label}_auprc": ap,
            f"class_{label}_precision": float(precision[label]),
            f"class_{label}_recall": float(recall[label]),
            f"class_{label}_f1": float(f1[label]),
            f"class_{label}_support": float(support[label]),
        })
        for prediction in range(3):
            metrics[f"cm_{label}_{prediction}"] = float(matrix[label, prediction])
    metrics["macro_auroc"] = float(np.mean(aucs))
    metrics["macro_auprc"] = float(np.mean(aps))
    return metrics


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if targets.ndim != 1 or predictions.shape != targets.shape:
        raise ValueError("regression targets and predictions must be matching vectors")
    if not len(targets):
        return dict.fromkeys(("mae", "rmse", "r2"), math.nan)
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("regression metrics require finite targets and predictions")
    return {
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(targets, predictions))),
        "r2": float(r2_score(targets, predictions)) if len(targets) >= 2 and np.ptp(targets) > 0 else math.nan,
    }

