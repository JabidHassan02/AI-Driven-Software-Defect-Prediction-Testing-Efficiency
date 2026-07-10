from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ThresholdMetric = Literal[
    "f1",
    "f2",
    "defect_detection",
    "mcc",
    "youden_j",
    "balanced_accuracy",
    "recall",
    "precision",
]


def _safe_prob_array(y_proba: np.ndarray | list[float]) -> np.ndarray:
    proba = np.asarray(y_proba, dtype=float).reshape(-1)
    # Keep probabilities numerically stable.
    return np.clip(proba, 0.0, 1.0)


def _safe_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_proba))
    except Exception:
        return float("nan")


def _safe_pr_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, y_proba))
    except Exception:
        return float("nan")


def _candidate_thresholds(y_proba: np.ndarray, max_candidates: int = 300) -> np.ndarray:
    unique_scores = np.unique(y_proba)
    if unique_scores.size == 0:
        return np.array([0.5], dtype=float)
    if unique_scores.size == 1:
        return unique_scores.astype(float)

    if unique_scores.size > max_candidates:
        quantiles = np.linspace(0.0, 1.0, max_candidates)
        candidates = np.quantile(unique_scores, quantiles)
        return np.unique(candidates.astype(float))

    return unique_scores.astype(float)


def evaluate_binary(y_true, y_pred, y_proba=None):
    y_true_arr = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=int).reshape(-1)

    results = {
        "accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "f1": f1_score(y_true_arr, y_pred_arr, zero_division=0),
        "precision": precision_score(y_true_arr, y_pred_arr, zero_division=0),
        "recall": recall_score(y_true_arr, y_pred_arr, zero_division=0),
        "mcc": matthews_corrcoef(y_true_arr, y_pred_arr),
        "balanced_accuracy": balanced_accuracy_score(y_true_arr, y_pred_arr),
    }

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    results["specificity"] = tn / (tn + fp) if (tn + fp) else 0.0
    results["npv"] = tn / (tn + fn) if (tn + fn) else 0.0

    if y_proba is not None:
        y_proba_arr = _safe_prob_array(y_proba)
        results["auc"] = _safe_auc(y_true_arr, y_proba_arr)
        results["pr_auc"] = _safe_pr_auc(y_true_arr, y_proba_arr)

    return results


def get_optimal_threshold(
    y_true,
    y_proba,
    metric: ThresholdMetric = "f1",
    min_recall: Optional[float] = None,
    min_precision: Optional[float] = None,
    default_threshold: float = 0.5,
):
    y_true_arr = np.asarray(y_true, dtype=int).reshape(-1)
    y_proba_arr = _safe_prob_array(y_proba)

    if y_true_arr.size == 0 or np.unique(y_true_arr).size < 2:
        return float(default_threshold)

    candidates = _candidate_thresholds(y_proba_arr)
    best_threshold = float(default_threshold)
    best_score = -np.inf
    best_recall = -np.inf
    best_precision = -np.inf

    for threshold in candidates:
        y_pred = (y_proba_arr >= threshold).astype(int)

        precision = precision_score(y_true_arr, y_pred, zero_division=0)
        recall = recall_score(y_true_arr, y_pred, zero_division=0)

        if min_recall is not None and recall < min_recall:
            continue
        if min_precision is not None and precision < min_precision:
            continue

        if metric == "f1":
            score = f1_score(y_true_arr, y_pred, zero_division=0)
        elif metric == "f2":
            beta_sq = 4.0
            score = ((1 + beta_sq) * precision * recall) / ((beta_sq * precision) + recall + 1e-12)
        elif metric == "defect_detection":
            beta_sq = 4.0
            f2 = ((1 + beta_sq) * precision * recall) / ((beta_sq * precision) + recall + 1e-12)
            balanced = balanced_accuracy_score(y_true_arr, y_pred)
            score = 0.7 * f2 + 0.3 * balanced
        elif metric == "mcc":
            score = matthews_corrcoef(y_true_arr, y_pred)
        elif metric == "youden_j":
            tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
            specificity = tn / (tn + fp) if (tn + fp) else 0.0
            score = sensitivity + specificity - 1.0
        elif metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true_arr, y_pred)
        elif metric == "recall":
            score = recall
        elif metric == "precision":
            score = precision
        else:
            raise ValueError(f"Unsupported threshold metric: {metric}")

        # Tie-breakers: prefer higher recall, then precision.
        if (
            score > best_score
            or (np.isclose(score, best_score) and recall > best_recall)
            or (np.isclose(score, best_score) and np.isclose(recall, best_recall) and precision > best_precision)
        ):
            best_score = score
            best_threshold = float(threshold)
            best_recall = recall
            best_precision = precision

    return best_threshold

