from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)


def multiclass_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, labels: list[int]
) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    prediction = np.asarray(labels, dtype=int)[np.argmax(probabilities, axis=1)]
    one_hot = np.column_stack([(y_true == label).astype(int) for label in labels])
    result: dict[str, object] = {
        "n": int(len(y_true)),
        "overall_accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_recall": float(recall_score(y_true, prediction, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "macro_ovr_auc": float(
            roc_auc_score(y_true, probabilities, labels=labels, multi_class="ovr", average="macro")
        ),
        "weighted_ovr_auc": float(
            roc_auc_score(y_true, probabilities, labels=labels, multi_class="ovr", average="weighted")
        ),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=labels).tolist(),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, prediction, labels=labels, zero_division=0
    )
    per_class: dict[str, dict[str, float | int]] = {}
    ovR_accuracies: list[float] = []
    specificities: list[float] = []
    npvs: list[float] = []
    for i, label in enumerate(labels):
        truth = (y_true == label).astype(int)
        pred = (prediction == label).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        npv = tn / (tn + fn) if (tn + fn) else 0.0
        binary_accuracy = (tp + tn) / (tp + tn + fp + fn)
        auc = roc_auc_score(truth, probabilities[:, i])
        ovR_accuracies.append(float(binary_accuracy))
        specificities.append(float(specificity))
        npvs.append(float(npv))
        per_class[str(label)] = {
            "support": int(support[i]),
            "auc_ovr": float(auc),
            "accuracy_ovr": float(binary_accuracy),
            "sensitivity_recall": float(recall[i]),
            "specificity": float(specificity),
            "ppv_precision": float(precision[i]),
            "npv": float(npv),
            "f1": float(f1[i]),
            "binary_brier": float(brier_score_loss(truth, probabilities[:, i])),
        }
    result["per_class_ovr"] = per_class
    result["macro_accuracy_ovr"] = float(np.mean(ovR_accuracies))
    result["macro_sensitivity"] = float(np.mean(recall))
    result["macro_specificity"] = float(np.mean(specificities))
    result["macro_ppv_precision"] = float(np.mean(precision))
    result["macro_npv"] = float(np.mean(npvs))
    return result


def candidate_subsets(names: list[str], allow_ensembles: bool) -> list[tuple[str, ...]]:
    max_size = len(names) if allow_ensembles else 1
    return [
        subset
        for size in range(1, max_size + 1)
        for subset in itertools.combinations(names, size)
    ]


def average_probabilities(
    prediction_map: dict[str, np.ndarray], subset: Iterable[str]
) -> np.ndarray:
    members = list(subset)
    return np.mean(np.stack([prediction_map[name] for name in members], axis=0), axis=0)


def choose_candidate(
    scores: dict[tuple[str, ...], float],
    tolerance: float = 1e-4,
    prefer_fewer: bool = True,
) -> tuple[str, ...]:
    if not scores:
        raise ValueError("No candidate scores were supplied.")
    best_score = max(scores.values())
    tied = [key for key, value in scores.items() if best_score - value <= tolerance]
    if prefer_fewer:
        tied.sort(key=lambda key: (len(key), key))
    else:
        tied.sort()
    return tied[0]
