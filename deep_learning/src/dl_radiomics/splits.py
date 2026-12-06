from __future__ import annotations

from pathlib import Path

import pandas as pd

from .preparation import normalize_id


def load_manifest(input_root: Path) -> pd.DataFrame:
    frame = pd.read_csv(Path(input_root) / "manifest.csv", dtype={"ID": str})
    frame["ID"] = frame["ID"].map(normalize_id)
    return frame


def load_assignment(path: Path, fold_column: str) -> pd.DataFrame:
    frame = pd.read_excel(path)
    required = {"ID", "target", "center", fold_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame[["ID", "target", "center", fold_column]].copy()
    frame["ID"] = frame["ID"].map(normalize_id)
    return frame


def audit_splits(input_root: Path) -> dict[str, object]:
    root = Path(input_root)
    manifest = load_manifest(root)
    development = manifest[manifest["cohort"] == "development"].copy()
    external = manifest[manifest["cohort"] == "external_test"].copy()
    outer = load_assignment(root / "splits" / "outer_fold_assignments.xlsx", "outer_fold")
    if set(development.ID) != set(outer.ID):
        raise ValueError("Development manifest IDs differ from the saved outer split IDs.")
    if set(development.ID) & set(external.ID):
        raise ValueError("Development and external-test IDs overlap.")
    if sorted(outer.outer_fold.unique().tolist()) != [1, 2, 3, 4, 5]:
        raise ValueError("Expected exactly outer folds 1-5.")

    inner_counts: dict[str, int] = {}
    for outer_fold in range(1, 6):
        path = root / "splits" / "inner_splits" / f"outer_{outer_fold}_inner_assignments.xlsx"
        inner = load_assignment(path, "inner_fold")
        expected = set(outer.loc[outer.outer_fold != outer_fold, "ID"])
        if set(inner.ID) != expected:
            raise ValueError(f"Inner assignment IDs are invalid for outer fold {outer_fold}.")
        if sorted(inner.inner_fold.unique().tolist()) != [1, 2, 3, 4, 5]:
            raise ValueError(f"Expected inner folds 1-5 for outer fold {outer_fold}.")
        inner_counts[str(outer_fold)] = len(inner)

    full = load_assignment(
        root / "splits" / "inner_splits" / "full_development_inner_assignments.xlsx",
        "inner_fold",
    )
    if set(full.ID) != set(development.ID):
        raise ValueError("Full-development inner split IDs differ from development IDs.")
    return {
        "development_n": int(len(development)),
        "external_test_n": int(len(external)),
        "outer_fold_counts": {
            str(k): int(v) for k, v in outer.outer_fold.value_counts().sort_index().items()
        },
        "inner_training_pool_counts": inner_counts,
        "full_development_inner_n": int(len(full)),
        "patient_overlap_development_external": 0,
        "status": "PASS",
    }
