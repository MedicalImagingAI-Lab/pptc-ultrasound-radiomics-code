#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict schema resolution and variable-type auditing.

Column roles are resolved by normalized names or explicit command-line
overrides.  Positional fallbacks are intentionally forbidden because silently
using the first/last column as ID/outcome is unsafe for a public workflow.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


ROLE_CANDIDATES = {
    "id": {
        "id", "case", "patientid", "patient_id", "caseid", "case_id", "subjectid",
        "subject_id", "recordid", "record_id", "病例号", "病历号", "编号",
        "患者编号", "患者id",
    },
    "target": {
        "target", "label", "outcome", "class", "risk", "riskgroup",
        "risk_group", "group", "危险分层", "风险分层", "结局", "分组",
    },
    "center": {
        "center", "centre", "site", "hospital", "institution", "cohort",
        "中心", "医院", "院区",
    },
}


def normalize_column_name(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    return re.sub(r"[\s_\-./\\()\[\]{}]+", "", text)


def _normalized_candidates(role: str) -> set:
    return {normalize_column_name(x) for x in ROLE_CANDIDATES[role]}


@dataclass(frozen=True)
class ResolvedSchema:
    id_column: str
    target_column: str
    center_column: Optional[str]
    feature_columns: List[str]


def _resolve_role(
    columns: Sequence[str],
    role: str,
    explicit: Optional[str],
    required: bool,
) -> Optional[str]:
    normalized = {column: normalize_column_name(column) for column in columns}
    if explicit:
        exact = [column for column in columns if column == explicit]
        if not exact:
            requested = normalize_column_name(explicit)
            exact = [column for column, value in normalized.items() if value == requested]
        if len(exact) != 1:
            raise ValueError(
                f"Explicit {role} column {explicit!r} resolved to {exact}; "
                "provide one exact, unique column name."
            )
        return exact[0]

    candidates = _normalized_candidates(role)
    matches = [column for column, value in normalized.items() if value in candidates]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous automatic {role} detection: {matches}. "
            f"Use --{role}-col to select one explicitly."
        )
    if required:
        raise ValueError(
            f"Could not identify the required {role} column from names {list(columns)}. "
            f"Use --{role}-col explicitly."
        )
    return None


def resolve_schema(
    frame: pd.DataFrame,
    id_column: Optional[str] = None,
    target_column: Optional[str] = None,
    center_column: Optional[str] = None,
    require_center: bool = True,
) -> ResolvedSchema:
    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names are not allowed: {duplicated}")
    columns = list(frame.columns)
    resolved_id = _resolve_role(columns, "id", id_column, required=True)
    resolved_target = _resolve_role(columns, "target", target_column, required=True)
    resolved_center = _resolve_role(columns, "center", center_column, required=require_center)
    roles = [resolved_id, resolved_target] + ([resolved_center] if resolved_center else [])
    if len(set(roles)) != len(roles):
        raise ValueError(f"ID, target, and center must be different columns: {roles}")
    features = [column for column in columns if column not in set(roles)]
    if not features:
        raise ValueError("No feature columns remain after resolving ID, target, and center.")
    return ResolvedSchema(resolved_id, resolved_target, resolved_center, features)


def validate_cohorts(
    development: pd.DataFrame,
    evaluation: pd.DataFrame,
    schema: ResolvedSchema,
) -> None:
    required = [schema.id_column, schema.target_column, *schema.feature_columns]
    if schema.center_column:
        required.append(schema.center_column)
    missing_eval = [column for column in required if column not in evaluation.columns]
    extra_eval = [column for column in evaluation.columns if column not in required]
    if missing_eval or extra_eval:
        raise ValueError(
            "Development/evaluation schemas differ; "
            f"missing_in_evaluation={missing_eval}, extra_in_evaluation={extra_eval}."
        )
    for name, frame in (("development", development), ("evaluation", evaluation)):
        ids = frame[schema.id_column]
        if ids.isna().any():
            raise ValueError(f"{name} cohort contains missing patient IDs.")
        if ids.astype(str).duplicated().any():
            duplicate_ids = ids.astype(str)[ids.astype(str).duplicated()].unique().tolist()
            raise ValueError(f"{name} cohort contains duplicate patient IDs: {duplicate_ids[:10]}")
        if frame[schema.target_column].isna().any():
            raise ValueError(f"{name} cohort contains missing target labels.")
        if schema.center_column and frame[schema.center_column].isna().any():
            raise ValueError(f"{name} cohort contains missing center labels.")
    overlap = set(development[schema.id_column].astype(str)) & set(
        evaluation[schema.id_column].astype(str)
    )
    if overlap:
        raise ValueError(f"Patient IDs overlap across cohorts: {sorted(overlap)[:10]}")


def infer_variable_types(
    frame: pd.DataFrame,
    columns: Sequence[str],
    categorical_max_levels: int = 10,
    categorical_overrides: Optional[Iterable[str]] = None,
    continuous_overrides: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    categorical_overrides = set(categorical_overrides or [])
    continuous_overrides = set(continuous_overrides or [])
    overlap = categorical_overrides & continuous_overrides
    if overlap:
        raise ValueError(f"Variables cannot be both categorical and continuous: {sorted(overlap)}")
    unknown = (categorical_overrides | continuous_overrides) - set(columns)
    if unknown:
        raise ValueError(f"Variable-type overrides not found in features: {sorted(unknown)}")

    rows = []
    for column in columns:
        series = frame[column]
        observed = series.dropna()
        unique = int(observed.nunique())
        integer_like = False
        if pd.api.types.is_numeric_dtype(series) and len(observed):
            values = observed.to_numpy(dtype=float)
            integer_like = bool(np.all(np.isclose(values, np.round(values))))
        if column in categorical_overrides:
            variable_type, reason = "categorical", "explicit override"
        elif column in continuous_overrides:
            variable_type, reason = "continuous", "explicit override"
        elif (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        ):
            variable_type, reason = "categorical", f"dtype={series.dtype}"
        elif integer_like and unique <= categorical_max_levels:
            variable_type, reason = (
                "categorical",
                f"integer-like with {unique} levels <= {categorical_max_levels}",
            )
        elif pd.api.types.is_numeric_dtype(series):
            variable_type, reason = "continuous", f"numeric with {unique} observed levels"
        else:
            variable_type, reason = "categorical", f"fallback for dtype={series.dtype}"
        rows.append({
            "column": column,
            "variable_type": variable_type,
            "dtype": str(series.dtype),
            "n_observed": int(series.notna().sum()),
            "n_missing": int(series.isna().sum()),
            "n_unique_observed": unique,
            "reason": reason,
        })
    return pd.DataFrame(rows)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_schema(schema: ResolvedSchema, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(schema), handle, ensure_ascii=False, indent=2)
