#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic target-and-center fold construction and split ledgers."""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder


def _one_hot(values: Sequence[object]) -> np.ndarray:
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    return encoder.fit_transform(np.asarray(values, dtype=object).reshape(-1, 1))


def _iterative_multilabel_assignment(
    indicators: np.ndarray,
    n_splits: int,
    random_state: int,
) -> np.ndarray:
    """Greedy Sechidis-style allocation balancing every indicator margin."""
    indicators = np.asarray(indicators, dtype=int)
    rng = np.random.default_rng(random_state)
    n_samples, n_labels = indicators.shape
    desired_size = np.full(n_splits, n_samples / n_splits, dtype=float)
    desired_label = np.tile(indicators.sum(axis=0) / n_splits, (n_splits, 1))
    assignment = np.full(n_samples, -1, dtype=int)
    unassigned = set(range(n_samples))

    while unassigned:
        remaining = np.asarray(sorted(unassigned), dtype=int)
        counts = indicators[remaining].sum(axis=0)
        positive = np.flatnonzero(counts > 0)
        if not len(positive):
            for sample in rng.permutation(remaining):
                candidates = np.flatnonzero(desired_size == desired_size.max())
                fold = int(rng.choice(candidates))
                assignment[sample] = fold
                desired_size[fold] -= 1
                unassigned.remove(int(sample))
            break

        rare_count = counts[positive].min()
        rare_labels = positive[counts[positive] == rare_count]
        label = int(rng.choice(rare_labels))
        samples = remaining[indicators[remaining, label] == 1]
        for sample in rng.permutation(samples):
            if int(sample) not in unassigned:
                continue
            label_need = desired_label[:, label]
            candidates = np.flatnonzero(np.isclose(label_need, label_need.max()))
            if len(candidates) > 1:
                size_need = desired_size[candidates]
                candidates = candidates[np.isclose(size_need, size_need.max())]
            fold = int(rng.choice(candidates))
            assignment[sample] = fold
            desired_size[fold] -= 1
            desired_label[fold] -= indicators[sample]
            unassigned.remove(int(sample))
    return assignment


def make_target_center_splits(
    y: Sequence[object],
    center: Sequence[object],
    n_splits: int,
    random_state: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    """Balance target-center combinations when possible, otherwise both margins.

    Composite stratification is exact when every target-center cell has at least
    ``n_splits`` observations.  Sparse cells use iterative multilabel
    stratification over one-hot target and one-hot center indicators, which
    balances both marginal distributions without silently dropping center.
    """
    y = np.asarray(y)
    center = np.asarray(center).astype(str)
    if len(y) != len(center):
        raise ValueError("Target and center lengths differ.")
    if min(Counter(y).values()) < n_splits:
        raise ValueError(
            f"Each target class needs at least {n_splits} cases; counts={dict(Counter(y))}."
        )
    composite = np.asarray([f"{a}::{b}" for a, b in zip(y, center)], dtype=object)
    if min(Counter(composite).values()) >= n_splits:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(np.zeros(len(y)), composite)), "target_center_composite"

    indicators = np.column_stack([_one_hot(y), _one_hot(center)])
    assignment = _iterative_multilabel_assignment(indicators, n_splits, random_state)
    splits = []
    all_indices = np.arange(len(y))
    for fold in range(n_splits):
        validation_idx = all_indices[assignment == fold]
        train_idx = all_indices[assignment != fold]
        splits.append((train_idx, validation_idx))
    for fold_id, (_, validation_idx) in enumerate(splits, 1):
        if len(np.unique(y[validation_idx])) != len(np.unique(y)):
            raise ValueError(
                f"Iterative split fold {fold_id} lacks a target class; increase data or reduce folds."
            )
    return splits, "target_center_iterative"


def split_assignment_table(
    ids: Sequence[object],
    y_original: Sequence[object],
    center: Sequence[object],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    fold_column: str,
) -> pd.DataFrame:
    fold = np.zeros(len(ids), dtype=int)
    for fold_id, (_, validation_idx) in enumerate(splits, 1):
        fold[np.asarray(validation_idx, dtype=int)] = fold_id
    if np.any(fold == 0):
        raise RuntimeError("At least one patient was not assigned to a validation fold.")
    return pd.DataFrame({
        "ID": np.asarray(ids),
        "target": np.asarray(y_original),
        "center": np.asarray(center),
        fold_column: fold,
    })


def split_balance_table(assignments: pd.DataFrame, fold_column: str, stage: str) -> pd.DataFrame:
    rows = []
    for fold_id, part in assignments.groupby(fold_column, sort=True):
        for target, count in part["target"].value_counts(dropna=False).items():
            rows.append({
                "stage": stage, "fold": int(fold_id), "dimension": "target",
                "level": str(target), "n": int(count),
            })
        for center, count in part["center"].value_counts(dropna=False).items():
            rows.append({
                "stage": stage, "fold": int(fold_id), "dimension": "center",
                "level": str(center), "n": int(count),
            })
    return pd.DataFrame(rows)
