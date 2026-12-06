#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible sequential nested-CV workflow for three-class radiomics.

The outer loop estimates generalisation performance.  Within each outer
training set, five inner folds independently fit clinical MICE, encoding,
scaling, Spearman filtering, univariate screening, and grouped multinomial
LASSO at lambda.1se.  These transformed fold datasets are cached and reused to
tune six prespecified small-sample classifiers. Independent evaluation data
undergo input-integrity checks but never fit preprocessing, select features,
tune hyperparameters, choose a model family, or set a decision threshold.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version as package_version
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from radiomics_config import Config, logger, save_excel
from radiomics_schema import (
    ResolvedSchema,
    file_sha256,
    infer_variable_types,
    resolve_schema,
    save_schema,
    validate_cohorts,
)
from radiomics_splitting import (
    make_target_center_splits,
    split_assignment_table,
    split_balance_table,
)
from radiomics_core import (
    FittedFeaturePipeline,
    RClinicalMICE,
    bootstrap_metric_intervals,
    calibration_curve_table,
    confusion_matrix_table,
    decision_curve_table,
    multiclass_metrics,
)


def _installed_version(distribution: str) -> Optional[str]:
    try:
        return package_version(distribution)
    except PackageNotFoundError:
        return None


def _r_runtime_versions() -> dict:
    rscript = shutil.which("Rscript")
    if not rscript:
        return {"R": None, "glmnet": None}
    process = subprocess.run(
        [
            rscript,
            "-e",
            "cat(paste(R.version$major, R.version$minor, sep='.'), '\\n'); "
        "cat(as.character(packageVersion('glmnet')), '\\n')",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines = [line.strip() for line in process.stdout.splitlines() if line.strip()]
    return {
        "R": lines[0] if process.returncode == 0 and len(lines) >= 1 else None,
        "glmnet": lines[1] if process.returncode == 0 and len(lines) >= 2 else None,
    }


class SeedLedger:
    def __init__(self, base_seed: int):
        self.base_seed = int(base_seed)
        self.rows: List[dict] = []

    def derive(self, stage: str, *parts: object) -> int:
        payload = "|".join([str(self.base_seed), stage, *(str(x) for x in parts)])
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little") % (2**31 - 1)
        self.rows.append({
            "stage": stage,
            "context": "|".join(str(x) for x in parts),
            "seed": seed,
        })
        return seed

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows).drop_duplicates().sort_values(["stage", "context"])


def sort_cohort_by_id(
    frame: pd.DataFrame,
    id_column: str,
    dataset_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stable numeric-aware ID ordering with a saved original-to-sorted ledger."""
    if frame[id_column].isna().any():
        raise ValueError(f"{dataset_name}: missing IDs are not allowed.")
    text = frame[id_column].astype(str).str.strip()
    if (text == "").any():
        raise ValueError(f"{dataset_name}: blank IDs are not allowed.")
    if text.duplicated().any():
        duplicates = text[text.duplicated(keep=False)].unique().tolist()
        raise ValueError(f"{dataset_name}: duplicate normalized IDs={duplicates[:10]}")
    numeric = pd.to_numeric(text, errors="coerce")
    order_table = pd.DataFrame({
        "__is_text__": numeric.isna().astype(int),
        "__numeric__": numeric.fillna(np.inf),
        "__text__": text.str.casefold(),
        "__original_row__": np.arange(len(frame), dtype=int),
    })
    order = order_table.sort_values(
        ["__is_text__", "__numeric__", "__text__", "__original_row__"],
        kind="mergesort",
    ).index.to_numpy(dtype=int)
    sorted_frame = frame.iloc[order].reset_index(drop=True)
    ledger = pd.DataFrame({
        "dataset": dataset_name,
        "ID": sorted_frame[id_column].to_numpy(),
        "original_row_1based": order + 2,
        "sorted_row_1based": np.arange(len(sorted_frame), dtype=int) + 2,
    })
    return sorted_frame, ledger


def _cohort_metadata(
    frame: pd.DataFrame,
    schema: ResolvedSchema,
    dataset_name: str,
) -> pd.DataFrame:
    return pd.DataFrame({
        "__ID__": frame[schema.id_column].to_numpy(),
        "__target__": frame[schema.target_column].to_numpy(),
        "__center__": frame[schema.center_column].to_numpy(),
        "__dataset__": dataset_name,
    })


def _save_stage_frame(
    frame: pd.DataFrame,
    metadata: pd.DataFrame,
    output_path: Path,
) -> None:
    if len(frame) != len(metadata):
        raise ValueError(f"Stage matrix/metadata row mismatch for {output_path}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat(
        [metadata.reset_index(drop=True), frame.reset_index(drop=True)], axis=1
    )
    table.to_csv(output_path, index=False, compression="gzip")


def _stage_saving_enabled(*, refit: bool) -> bool:
    level = str(Config.STAGE_DATA_LEVEL).lower()
    if level == "full":
        return True
    if level == "refit" and refit:
        return True
    return False


@dataclass
class CachedFold:
    fold_id: int
    y_train: np.ndarray
    y_validation: np.ndarray
    train_matrices: List[pd.DataFrame]
    validation_matrices: List[pd.DataFrame]


@dataclass
class FittedModelBundle:
    model_name: str
    model_params: dict
    classes: np.ndarray
    feature_columns: List[str]
    imputer: Optional[RClinicalMICE]
    feature_pipelines: List[FittedFeaturePipeline]
    classifiers: List[BaseEstimator]
    analysis_feature_columns: Optional[List[str]] = None

    def predict_proba_per_imputation(self, frame: pd.DataFrame) -> List[np.ndarray]:
        features = frame[self.feature_columns].reset_index(drop=True)
        if self.imputer is None:
            if features.isna().any().any():
                raise ValueError("Missing values found with imputation disabled.")
            completed = [features]
        else:
            completed = self.imputer.transform(features)
        outputs = []
        for completed_frame, pipeline, classifier in zip(
            completed, self.feature_pipelines, self.classifiers
        ):
            analysis_columns = self.analysis_feature_columns or pipeline.input_columns_
            matrix = pipeline.transform(completed_frame[analysis_columns])
            probabilities = classifier.predict_proba(matrix)
            outputs.append(_align_probabilities(probabilities, classifier.classes_, self.classes))
        return outputs

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.mean(self.predict_proba_per_imputation(frame), axis=0)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classes[np.argmax(self.predict_proba(frame), axis=1)]


def _align_probabilities(
    probabilities: np.ndarray,
    fitted_classes: Sequence[int],
    classes: Sequence[int],
) -> np.ndarray:
    fitted_classes = np.asarray(fitted_classes)
    classes = np.asarray(classes)
    aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
    for source_index, label in enumerate(fitted_classes):
        match = np.flatnonzero(classes == label)
        if len(match) != 1:
            raise ValueError(f"Classifier returned unexpected class {label!r}.")
        aligned[:, int(match[0])] = probabilities[:, source_index]
    row_sum = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0):
        raise RuntimeError("Classifier probabilities do not contain a positive row sum.")
    return aligned / row_sum


def _make_classifier(model_config: dict, params: dict, random_state: int) -> BaseEstimator:
    init = dict(model_config.get("base_params", {}))
    init.update(params)
    classifier = model_config["model"](**init)
    if "random_state" in classifier.get_params(deep=False):
        classifier.set_params(random_state=int(random_state))
    return classifier


def _clinical_type_map(variable_audit: pd.DataFrame, clinical_columns: Sequence[str]) -> Dict[str, str]:
    audit = variable_audit.set_index("column")
    mapping = {}
    for column in clinical_columns:
        row = audit.loc[column]
        if row["variable_type"] == "continuous":
            mapping[column] = "continuous"
        else:
            mapping[column] = "binary" if int(row["n_unique_observed"]) <= 2 else "nominal"
    return mapping


def _fit_imputer(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    clinical_columns: Sequence[str],
    clinical_types: Dict[str, str],
    seed: int,
    audit_context: str,
) -> Tuple[
    Optional[RClinicalMICE],
    List[pd.DataFrame],
    List[pd.DataFrame],
]:
    train_features = train_features.reset_index(drop=True)
    validation_features = validation_features.reset_index(drop=True)
    if not Config.USE_IMPUTATION:
        missing = train_features.isna().sum() + validation_features.isna().sum()
        missing = missing[missing > 0]
        if len(missing):
            raise ValueError(f"Missing features found while imputation is disabled: {missing.to_dict()}")
        return None, [train_features], [validation_features]

    imputer = RClinicalMICE(
        n_imputations=Config.N_IMPUTATIONS,
        max_iter=Config.MAX_ITER,
        n_donors=Config.PMM_N_DONORS,
        random_state=seed,
        clinical_columns=clinical_columns,
        clinical_types=clinical_types,
        cache_directory=Config.IMPUTATION_CACHE_DIR,
        cache_context=audit_context,
    )
    train_completed, validation_completed = imputer.fit_transform_pair(
        train_features, validation_features
    )
    mice_audit = None if imputer.mice_audit_ is None else imputer.mice_audit_.copy()
    mice_events = None if imputer.logged_events_ is None else imputer.logged_events_.copy()
    audit_directory = Path(Config.OUTPUT_DIRS["parameters"]) / "imputation_audit"
    audit_directory.mkdir(parents=True, exist_ok=True)
    if mice_audit is not None:
        mice_audit.assign(
            context=audit_context,
            seed=seed,
            paired_training_prediction_run=True,
            cache_key=imputer.cache_key_,
            cache_hit=imputer.cache_hit_,
            cache_path=imputer.cache_path_,
        ).to_csv(
            audit_directory / f"{audit_context}_mice_audit.csv", index=False
        )
    if mice_events is not None and len(mice_events):
        mice_events.assign(context=audit_context, seed=seed).to_csv(
            audit_directory / f"{audit_context}_mice_logged_events.csv", index=False
        )
    return imputer, train_completed, validation_completed


def _new_feature_pipeline(seed: int) -> FittedFeaturePipeline:
    return FittedFeaturePipeline(
        classifier=DummyClassifier(strategy="prior"),
        random_state=seed,
        use_dl_pca=Config.USE_DL_PCA,
        dl_feature_prefix=Config.DL_FEATURE_PREFIX,
        dl_pca_components=Config.DL_PCA_COMPONENTS,
        use_standardization=Config.USE_STANDARDIZATION,
        use_low_variance=Config.USE_LOW_VARIANCE,
        low_variance_threshold=Config.LOW_VARIANCE_THRESHOLD,
        use_spearman=Config.USE_SPEARMAN,
        spearman_threshold=Config.SPEARMAN_THRESHOLD,
        use_univariate=Config.USE_UNIVARIATE,
        univariate_alpha=Config.UNIVARIATE_ALPHA,
        univariate_correction=Config.UNIVARIATE_CORRECTION,
        use_lasso=Config.USE_LASSO,
        lasso_cv_folds=Config.LASSO_CV_FOLDS,
        lasso_n_lambdas=Config.LASSO_N_LAMBDAS,
        variable_types=Config.VARIABLE_TYPES,
    )


def _fit_feature_sets(
    train_completed: Sequence[pd.DataFrame],
    validation_completed: Sequence[pd.DataFrame],
    y_train: np.ndarray,
    seed_ledger: SeedLedger,
    seed_context: Sequence[object],
    spearman_priority_reference: Optional[pd.DataFrame] = None,
    train_metadata: Optional[pd.DataFrame] = None,
    validation_metadata: Optional[pd.DataFrame] = None,
    artifact_directory: Optional[Path] = None,
    analysis_columns: Optional[Sequence[str]] = None,
) -> Tuple[List[FittedFeaturePipeline], List[pd.DataFrame], List[pd.DataFrame], List[dict]]:
    if len(train_completed) != len(validation_completed):
        raise ValueError("Training and validation imputation counts differ.")
    if not train_completed:
        raise ValueError("No completed dataset was supplied to feature processing.")

    pipelines: List[FittedFeaturePipeline] = []
    analysis_train_frames: List[pd.DataFrame] = []
    analysis_validation_frames: List[pd.DataFrame] = []
    pre_lasso_train_matrices: List[pd.DataFrame] = []
    audit_rows: List[dict] = []
    strict_mi_lasso = bool(Config.USE_LASSO and len(train_completed) >= 2)
    lasso_centers: Optional[np.ndarray] = None
    if Config.USE_LASSO:
        if train_metadata is None or "__center__" not in train_metadata.columns:
            raise ValueError(
                "LASSO requires current training-fold metadata with __center__ for "
                "target-center-stratified lambda cross-validation."
            )
        lasso_centers = train_metadata["__center__"].astype(str).to_numpy()
        if len(lasso_centers) != len(y_train):
            raise ValueError("LASSO center metadata and training outcomes differ in length.")

    # First fit every unsupervised/supervised pre-LASSO operation separately
    # within the current training fold.  No validation rows enter these fits.
    for imputation_index, (train_frame, validation_frame) in enumerate(
        zip(train_completed, validation_completed), 1
    ):
        selected_analysis_columns = list(analysis_columns or train_frame.columns)
        missing_analysis_columns = sorted(
            set(selected_analysis_columns) - set(train_frame.columns)
        )
        if missing_analysis_columns:
            raise ValueError(
                f"Analysis columns are absent after imputation: {missing_analysis_columns}"
            )
        if sorted(set(selected_analysis_columns) - set(validation_frame.columns)):
            raise ValueError("Validation schema is missing post-imputation analysis columns.")
        analysis_train = train_frame[selected_analysis_columns].copy()
        analysis_validation = validation_frame[selected_analysis_columns].copy()
        seed = seed_ledger.derive("feature_pipeline", *seed_context, imputation_index)
        pipeline = _new_feature_pipeline(seed)
        if strict_mi_lasso:
            pre_lasso = pipeline.fit_pre_lasso(
                analysis_train,
                y_train,
                spearman_priority_reference=(
                    spearman_priority_reference[selected_analysis_columns]
                    if spearman_priority_reference is not None else None
                ),
            )
            pre_lasso_train_matrices.append(pre_lasso.reset_index(drop=True))
        else:
            pipeline.fit(
                analysis_train,
                y_train,
                spearman_priority_reference=(
                    spearman_priority_reference[selected_analysis_columns]
                    if spearman_priority_reference is not None else None
                ),
                lasso_centers=lasso_centers,
            )
        pipelines.append(pipeline)
        analysis_train_frames.append(analysis_train)
        analysis_validation_frames.append(analysis_validation)

    if strict_mi_lasso:
        raise ValueError("This release supports the radiomics modeling workflow only.")

    train_matrices: List[pd.DataFrame] = []
    validation_matrices: List[pd.DataFrame] = []
    for imputation_index, (
        pipeline,
        train_frame,
        validation_frame,
        analysis_train,
        analysis_validation,
    ) in enumerate(
        zip(
            pipelines,
            train_completed,
            validation_completed,
            analysis_train_frames,
            analysis_validation_frames,
        ),
        1,
    ):
        train_stages = pipeline.transform_stages(analysis_train)
        validation_stages = pipeline.transform_stages(analysis_validation)
        train_matrices.append(train_stages["05_lasso"])
        validation_matrices.append(validation_stages["05_lasso"])
        if artifact_directory is not None:
            if train_metadata is None or validation_metadata is None:
                raise ValueError("Stage saving requires train and validation metadata.")
            imputation_dir = artifact_directory / f"imputation_{imputation_index:02d}"
            _save_stage_frame(
                train_frame,
                train_metadata,
                imputation_dir / "train_00_imputed.csv.gz",
            )
            _save_stage_frame(
                validation_frame,
                validation_metadata,
                imputation_dir / "validation_00_imputed.csv.gz",
            )
            for stage_name, matrix in train_stages.items():
                _save_stage_frame(
                    matrix,
                    train_metadata,
                    imputation_dir / f"train_{stage_name}.csv.gz",
                )
            for stage_name, matrix in validation_stages.items():
                _save_stage_frame(
                    matrix,
                    validation_metadata,
                    imputation_dir / f"validation_{stage_name}.csv.gz",
                )
        for record in (
            pipeline.selection_audit_records()
            if hasattr(pipeline, "selection_audit_records")
            else []
        ):
            audit_rows.append({"imputation": imputation_index, **record})
        coefficient_table = pipeline.lasso_coefficients_
        coefficient_lookup = {}
        if coefficient_table is not None and len(coefficient_table):
            non_intercepts = coefficient_table[
                coefficient_table["feature"] != "(Intercept)"
            ]
            if "group_norm" in non_intercepts.columns:
                coefficient_lookup = (
                    non_intercepts.groupby("feature")["group_norm"].max().to_dict()
                )
            else:
                coefficient_lookup = (
                    non_intercepts.assign(square=lambda x: x["coefficient"] ** 2)
                    .groupby("feature")["square"]
                    .sum()
                    .pow(0.5)
                    .to_dict()
                )
        for feature in pipeline.base_output_columns_:
            univariate = {}
            variance_record = {}
            spearman_priority_record = {}
            if pipeline.variance_table_ is not None:
                variance_table = pipeline.variance_table_.set_index("feature")
                if feature in variance_table.index:
                    variance_record = variance_table.loc[feature].to_dict()
            if pipeline.univariate_table_ is not None:
                table = pipeline.univariate_table_.set_index("feature")
                if feature in table.index:
                    univariate = table.loc[feature].to_dict()
            if pipeline.spearman_priority_table_ is not None:
                table = pipeline.spearman_priority_table_.set_index("feature")
                if feature in table.index:
                    spearman_priority_record = table.loc[feature].to_dict()
            audit_rows.append({
                "imputation": imputation_index,
                "feature": feature,
                "standardization_enabled": pipeline.use_standardization,
                "variance_filter_enabled": pipeline.use_low_variance,
                "variance": variance_record.get("variance"),
                "variance_threshold": pipeline.low_variance_threshold,
                "after_variance": feature in pipeline.variance_features_,
                "spearman_priority_missing_rate": spearman_priority_record.get(
                    "priority_missing_rate_raw_training_fold"
                ),
                "spearman_mean_abs_correlation_at_decision": spearman_priority_record.get(
                    "mean_abs_spearman_at_decision"
                ),
                "spearman_max_abs_correlation_at_decision": spearman_priority_record.get(
                    "max_abs_spearman_at_decision"
                ),
                "spearman_removal_step": spearman_priority_record.get("removal_step"),
                "spearman_decision_rule": spearman_priority_record.get("decision_rule"),
                "spearman_removed_by": spearman_priority_record.get(
                    "removed_by_feature"
                ),
                "after_spearman": feature in pipeline.spearman_features_,
                "univariate_test": univariate.get("test"),
                "univariate_p_value": univariate.get("p_value"),
                "univariate_p_adjusted": univariate.get("p_adjusted"),
                "after_univariate": feature in pipeline.univariate_features_,
                "common_mi_lasso_candidate": (
                    feature in common_candidates if strict_mi_lasso else None
                ),
                "lasso_importance": coefficient_lookup.get(feature),
                "after_lasso": feature in pipeline.lasso_features_,
                "lambda_min": pipeline.lasso_lambda_min_,
                "lambda_1se": pipeline.lasso_best_lambda_,
                "lasso_objective": pipeline.lasso_objective_,
                "lasso_penalty": pipeline.lasso_penalty_,
                "lasso_selection_scope": pipeline.lasso_selection_scope_,
                "lasso_standardization": pipeline.lasso_standardization_,
                "lasso_cv_split_mode": pipeline.lasso_cv_split_mode_,
            })

        if artifact_directory is not None and pipeline.lasso_cv_fold_id_ is not None:
            assignments = train_metadata[["__ID__", "__target__", "__center__"]].copy()
            assignments["lasso_cv_fold"] = pipeline.lasso_cv_fold_id_
            assignments["lasso_cv_split_mode"] = pipeline.lasso_cv_split_mode_
            assignments.to_csv(
                artifact_directory
                / f"lasso_cv_assignments_imputation_{imputation_index:02d}.csv",
                index=False,
            )
    return pipelines, train_matrices, validation_matrices, audit_rows


def _build_inner_cache(
    features: pd.DataFrame,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    clinical_columns: Sequence[str],
    clinical_types: Dict[str, str],
    seed_ledger: SeedLedger,
    stage: str,
    metadata: Optional[pd.DataFrame] = None,
    analysis_columns: Optional[Sequence[str]] = None,
) -> Tuple[List[CachedFold], List[dict]]:
    cache = []
    selection_rows = []
    for fold_id, (train_idx, validation_idx) in enumerate(splits, 1):
        train_features = features.iloc[train_idx].reset_index(drop=True)
        validation_features = features.iloc[validation_idx].reset_index(drop=True)
        y_train = y[train_idx]
        y_validation = y[validation_idx]
        train_metadata = (
            metadata.iloc[train_idx].reset_index(drop=True) if metadata is not None else None
        )
        validation_metadata = (
            metadata.iloc[validation_idx].reset_index(drop=True) if metadata is not None else None
        )
        artifact_directory = None
        if _stage_saving_enabled(refit=False):
            artifact_directory = (
                Path(Config.OUTPUT_DIRS["data_stages"]) / stage / f"inner_{fold_id:02d}"
            )
            _save_stage_frame(
                train_features,
                train_metadata,
                artifact_directory / "train_00_raw.csv.gz",
            )
            _save_stage_frame(
                validation_features,
                validation_metadata,
                artifact_directory / "validation_00_raw.csv.gz",
            )
        imputation_seed = seed_ledger.derive("imputation", stage, fold_id)
        _, train_completed, validation_completed = _fit_imputer(
            train_features,
            validation_features,
            clinical_columns,
            clinical_types,
            imputation_seed,
            f"{stage}_inner_{fold_id}",
        )
        _, train_matrices, validation_matrices, fold_audit = _fit_feature_sets(
            train_completed,
            validation_completed,
            y_train,
            seed_ledger,
            (stage, fold_id),
            spearman_priority_reference=train_features,
            train_metadata=train_metadata,
            validation_metadata=validation_metadata,
            artifact_directory=artifact_directory,
            analysis_columns=analysis_columns,
        )
        selection_rows.extend({"stage": stage, "inner_fold": fold_id, **row} for row in fold_audit)
        cache.append(CachedFold(
            fold_id=fold_id,
            y_train=y_train,
            y_validation=y_validation,
            train_matrices=train_matrices,
            validation_matrices=validation_matrices,
        ))
    return cache, selection_rows


def _evaluate_parameter_set(
    model_name: str,
    model_config: dict,
    params: dict,
    cache: Sequence[CachedFold],
    classes: np.ndarray,
    base_seed: int,
) -> dict:
    fold_scores = []
    fold_train_scores = []
    fold_auc_gaps = []
    fold_log_losses = []
    for cached in cache:
        imputation_probabilities = []
        imputation_train_probabilities = []
        for imputation_index, (train_matrix, validation_matrix) in enumerate(
            zip(cached.train_matrices, cached.validation_matrices), 1
        ):
            payload = f"{base_seed}|classifier|{model_name}|{cached.fold_id}|{imputation_index}"
            seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little") % (2**31 - 1)
            classifier = (
                DummyClassifier(strategy="prior")
                if list(train_matrix.columns) == ["__INTERCEPT_ONLY__"]
                else _make_classifier(model_config, params, seed)
            )
            classifier.fit(train_matrix, cached.y_train)
            train_probabilities = classifier.predict_proba(train_matrix)
            probabilities = classifier.predict_proba(validation_matrix)
            imputation_train_probabilities.append(
                _align_probabilities(train_probabilities, classifier.classes_, classes)
            )
            imputation_probabilities.append(
                _align_probabilities(probabilities, classifier.classes_, classes)
            )
        mean_train_probability = np.mean(imputation_train_probabilities, axis=0)
        mean_probability = np.mean(imputation_probabilities, axis=0)
        train_metrics = multiclass_metrics(
            cached.y_train, mean_train_probability, classes
        )
        metrics = multiclass_metrics(cached.y_validation, mean_probability, classes)
        train_auc = train_metrics["macro_auc_ovr"]
        validation_auc = metrics["macro_auc_ovr"]
        fold_train_scores.append(train_auc)
        fold_auc_gaps.append(train_auc - validation_auc)
        fold_scores.append(metrics["macro_auc_ovr"])
        fold_log_losses.append(metrics["log_loss"])
    return {
        "model": model_name,
        "params": params,
        "mean_macro_auc_ovr": float(np.mean(fold_scores)),
        "std_macro_auc_ovr": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
        "se_macro_auc_ovr": float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))) if len(fold_scores) > 1 else 0.0,
        "mean_train_macro_auc_ovr": float(np.mean(fold_train_scores)),
        "mean_auc_optimism_gap": float(np.mean(fold_auc_gaps)),
        "mean_log_loss": float(np.mean(fold_log_losses)),
        "fold_scores": fold_scores,
        "fold_train_scores": fold_train_scores,
        "fold_auc_gaps": fold_auc_gaps,
    }


def _classifier_tuning_jobs(model_config: dict) -> int:
    """Return a deterministic parallelism level for one classifier family."""
    if (
        model_config.get("model") is SVC
        and bool(model_config.get("base_params", {}).get("probability", False))
    ):
        return 1
    return Config.N_JOBS


def _tune_models(
    cache: Sequence[CachedFold],
    classes: np.ndarray,
    seed_ledger: SeedLedger,
    stage: str,
) -> Tuple[Dict[str, dict], pd.DataFrame, pd.DataFrame]:
    best_params = {}
    search_rows = []
    summary_rows = []
    for model_name, model_config in Config.MODELS.items():
        candidates = list(ParameterGrid(model_config.get("params", {})))
        base_seed = seed_ledger.derive("classifier_search", stage, model_name)
        logger.info("%s: tuning %s over %d compact configurations", stage, model_name, len(candidates))
        # libsvm's probability calibration uses process-global random state.
        # Concurrent SVC(probability=True) fits in joblib threads can therefore
        # interfere even when each estimator receives a fixed random_state.
        # Keep SVC candidate fits serial; other estimators retain parallel grid
        # evaluation. Separate workflow processes remain independent.
        tuning_jobs = _classifier_tuning_jobs(model_config)
        if tuning_jobs == 1 and Config.N_JOBS != 1:
            logger.info(
                "%s: serializing %s candidate fits for deterministic libsvm "
                "probability calibration",
                stage,
                model_name,
            )
        results = Parallel(n_jobs=tuning_jobs, prefer="threads")(
            delayed(_evaluate_parameter_set)(
                model_name, model_config, params, cache, classes, base_seed
            )
            for params in candidates
        )
        results = sorted(
            results,
            key=lambda row: (-row["mean_macro_auc_ovr"], row["mean_log_loss"], json.dumps(row["params"], sort_keys=True)),
        )
        best = results[0]
        best_params[model_name] = dict(best["params"])
        summary_rows.append({
            "stage": stage,
            "model": model_name,
            "best_mean_macro_auc_ovr": best["mean_macro_auc_ovr"],
            "best_se_macro_auc_ovr": best["se_macro_auc_ovr"],
            "best_mean_train_macro_auc_ovr": best["mean_train_macro_auc_ovr"],
            "best_mean_auc_optimism_gap": best["mean_auc_optimism_gap"],
            "best_mean_log_loss": best["mean_log_loss"],
            "best_params_json": json.dumps(best["params"], sort_keys=True),
        })
        for rank, result in enumerate(results, 1):
            search_rows.append({
                "stage": stage,
                "model": model_name,
                "rank": rank,
                "mean_macro_auc_ovr": result["mean_macro_auc_ovr"],
                "std_macro_auc_ovr": result["std_macro_auc_ovr"],
                "se_macro_auc_ovr": result["se_macro_auc_ovr"],
                "mean_train_macro_auc_ovr": result["mean_train_macro_auc_ovr"],
                "mean_auc_optimism_gap": result["mean_auc_optimism_gap"],
                "mean_log_loss": result["mean_log_loss"],
                "fold_scores_json": json.dumps(result["fold_scores"]),
                "fold_train_scores_json": json.dumps(result["fold_train_scores"]),
                "fold_auc_gaps_json": json.dumps(result["fold_auc_gaps"]),
                "params_json": json.dumps(result["params"], sort_keys=True),
            })
    return best_params, pd.DataFrame(search_rows), pd.DataFrame(summary_rows)


def _choose_model(summary: pd.DataFrame) -> str:
    if summary.empty:
        raise ValueError("Cannot choose a model from an empty summary.")
    priority = {name: index for index, name in enumerate(Config.MODEL_SELECTION_PRIORITY)}
    best_auc = float(summary["best_mean_macro_auc_ovr"].max())
    tolerance = float(Config.MODEL_SELECTION_AUC_TOLERANCE)
    eligible = summary.loc[
        summary["best_mean_macro_auc_ovr"] >= best_auc - tolerance - 1e-12
    ].copy()
    ranked = eligible.assign(
        __priority=summary["model"].map(priority).fillna(len(priority)).astype(int)
    ).sort_values(
        ["best_mean_log_loss", "__priority", "model"],
        ascending=[True, True, True],
    )
    return str(ranked.iloc[0]["model"])


def _choose_fixed_model_from_outer_metrics(
    outer_fold_metrics: pd.DataFrame,
) -> Tuple[str, pd.DataFrame]:
    """Lock one model family from nested outer-validation performance.

    Every candidate family has one prediction for every development patient,
    produced while that patient was outside the corresponding outer-training
    fold.  Family selection uses the mean of the five outer-fold macro OvR
    AUCs.  Families within the prespecified AUC tolerance are tied; lower mean
    outer-fold log loss and then the prespecified stable priority break ties.

    The returned family is subsequently used unchanged for the reported OOF
    predictions and for the final full-development refit/test evaluation.  No
    fold-wise mixture of classifier families is constructed.
    """
    required = {"model", "metric", "estimate", "outer_fold"}
    missing = required.difference(outer_fold_metrics.columns)
    if missing:
        raise ValueError(
            "Outer-fold metrics are missing required columns: "
            f"{sorted(missing)}"
        )
    wanted = outer_fold_metrics.loc[
        outer_fold_metrics["metric"].isin(["macro_auc_ovr", "log_loss"])
    ].copy()
    if wanted.empty:
        raise ValueError("No outer-fold macro AUC/log-loss values are available.")
    summary = (
        wanted.groupby(["model", "metric"], as_index=False)["estimate"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .pivot(index="model", columns="metric", values=["mean", "std", "count"])
    )
    summary.columns = [f"{stat}_{metric}" for stat, metric in summary.columns]
    summary = summary.reset_index()
    expected_folds = int(Config.N_SPLITS)
    if not (
        summary["count_macro_auc_ovr"].eq(expected_folds).all()
        and summary["count_log_loss"].eq(expected_folds).all()
    ):
        raise RuntimeError(
            "Each candidate model must contribute macro AUC and log loss from "
            f"all {expected_folds} outer folds."
        )
    best_auc = float(summary["mean_macro_auc_ovr"].max())
    tolerance = float(Config.MODEL_SELECTION_AUC_TOLERANCE)
    priority = {
        name: index for index, name in enumerate(Config.MODEL_SELECTION_PRIORITY)
    }
    summary["within_auc_tolerance"] = (
        summary["mean_macro_auc_ovr"] >= best_auc - tolerance - 1e-12
    )
    summary["auc_difference_from_best"] = (
        best_auc - summary["mean_macro_auc_ovr"]
    )
    summary["priority_rank"] = (
        summary["model"].map(priority).fillna(len(priority)).astype(int)
    )
    eligible = summary.loc[summary["within_auc_tolerance"]].sort_values(
        ["mean_log_loss", "priority_rank", "model"],
        ascending=[True, True, True],
    )
    selected = str(eligible.iloc[0]["model"])
    summary["selected_fixed_model"] = summary["model"].eq(selected)
    summary["selection_rule"] = (
        "highest five-fold mean outer macro OvR AUC; within absolute AUC "
        f"tolerance {tolerance:g}, lower mean outer log loss then stable priority"
    )
    return selected, summary.sort_values(
        ["selected_fixed_model", "mean_macro_auc_ovr", "mean_log_loss"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def _fit_outer_models(
    train_features: pd.DataFrame,
    y_train: np.ndarray,
    validation_features: pd.DataFrame,
    best_params: Dict[str, dict],
    clinical_columns: Sequence[str],
    clinical_types: Dict[str, str],
    classes: np.ndarray,
    seed_ledger: SeedLedger,
    stage: str,
    train_metadata: Optional[pd.DataFrame] = None,
    validation_metadata: Optional[pd.DataFrame] = None,
    analysis_columns: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, FittedModelBundle], Dict[str, List[np.ndarray]], List[dict], dict]:
    artifact_directory = None
    if _stage_saving_enabled(refit=True):
        artifact_directory = Path(Config.OUTPUT_DIRS["data_stages"]) / stage / "refit"
        _save_stage_frame(
            train_features,
            train_metadata,
            artifact_directory / "train_00_raw.csv.gz",
        )
        _save_stage_frame(
            validation_features,
            validation_metadata,
            artifact_directory / "validation_00_raw.csv.gz",
        )
    imputation_seed = seed_ledger.derive("imputation_refit", stage)
    imputer, train_completed, validation_completed = _fit_imputer(
        train_features,
        validation_features,
        clinical_columns,
        clinical_types,
        imputation_seed,
        f"{stage}_refit",
    )
    pipelines, train_matrices, validation_matrices, audit_rows = _fit_feature_sets(
        train_completed,
        validation_completed,
        y_train,
        seed_ledger,
        (stage, "refit"),
        spearman_priority_reference=train_features,
        train_metadata=train_metadata,
        validation_metadata=validation_metadata,
        artifact_directory=artifact_directory,
        analysis_columns=analysis_columns,
    )
    bundles = {}
    predictions = {}
    for model_name, params in best_params.items():
        classifiers = []
        probabilities = []
        for imputation_index, (train_matrix, validation_matrix) in enumerate(
            zip(train_matrices, validation_matrices), 1
        ):
            seed = seed_ledger.derive("classifier_refit", stage, model_name, imputation_index)
            classifier = (
                DummyClassifier(strategy="prior")
                if list(train_matrix.columns) == ["__INTERCEPT_ONLY__"]
                else _make_classifier(Config.MODELS[model_name], params, seed)
            )
            classifier.fit(train_matrix, y_train)
            classifiers.append(classifier)
            probabilities.append(_align_probabilities(
                classifier.predict_proba(validation_matrix), classifier.classes_, classes
            ))
        bundles[model_name] = FittedModelBundle(
            model_name=model_name,
            model_params=dict(params),
            classes=np.asarray(classes),
            feature_columns=list(train_features.columns),
            imputer=imputer,
            feature_pipelines=pipelines,
            classifiers=classifiers,
            analysis_feature_columns=list(analysis_columns or train_features.columns),
        )
        predictions[model_name] = probabilities
    return bundles, predictions, audit_rows, {
        "imputer": imputer,
        "train_completed": train_completed,
        "validation_completed": validation_completed,
        "pipelines": pipelines,
        "train_matrices": train_matrices,
        "validation_matrices": validation_matrices,
        "imputation_seed": imputation_seed,
    }


def _prediction_table(
    ids: Sequence[object],
    true_original: Sequence[object],
    y_encoded: np.ndarray,
    probabilities_per_imputation: np.ndarray,
    encoder: LabelEncoder,
) -> pd.DataFrame:
    # Shape: patients x imputations x classes.
    mean_probability = probabilities_per_imputation.mean(axis=1)
    predicted_encoded = np.argmax(mean_probability, axis=1)
    table = pd.DataFrame({
        "ID": np.asarray(ids),
        "true_label": np.asarray(true_original),
        "true_label_encoded": y_encoded,
        "predicted_label": encoder.inverse_transform(predicted_encoded),
        "predicted_label_encoded": predicted_encoded,
    })
    for imputation_index in range(probabilities_per_imputation.shape[1]):
        for class_index, class_name in enumerate(encoder.classes_):
            table[f"imp{imputation_index + 1}_prob_{class_name}"] = probabilities_per_imputation[
                :, imputation_index, class_index
            ]
    for class_index, class_name in enumerate(encoder.classes_):
        table[f"mean_prob_{class_name}"] = mean_probability[:, class_index]
    return table


def _save_evaluation_artifacts(
    output_base: Path,
    dataset_name: str,
    model_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    centers: Optional[Sequence[object]] = None,
) -> None:
    """Save calibration, decision-curve, confusion, and center audit tables."""
    stem = f"{dataset_name}_{model_name}"
    calibration_curve_table(
        y_true, probabilities, classes, n_bins=Config.CALIBRATION_BINS
    ).to_csv(output_base / "metrics" / f"{stem}_calibration_curve.csv", index=False)
    decision_curve_table(
        y_true,
        probabilities,
        classes,
        Config.DCA_THRESHOLD_MIN,
        Config.DCA_THRESHOLD_MAX,
        Config.DCA_THRESHOLD_STEP,
    ).to_csv(output_base / "metrics" / f"{stem}_decision_curve.csv", index=False)
    confusion_matrix_table(y_true, probabilities, classes).to_csv(
        output_base / "metrics" / f"{stem}_confusion_matrix.csv", index=False
    )
    if centers is None:
        return
    centers_array = np.asarray(centers).astype(str)
    rows = []
    for center_value in sorted(np.unique(centers_array)):
        mask = centers_array == center_value
        counts = {int(cls): int(np.sum(np.asarray(y_true)[mask] == cls)) for cls in classes}
        if any(value == 0 for value in counts.values()):
            rows.append({
                "center": center_value,
                "n": int(mask.sum()),
                "metric": "not_estimable",
                "estimate": np.nan,
                "reason": f"at least one class absent; counts={counts}",
            })
            continue
        estimates = multiclass_metrics(
            np.asarray(y_true)[mask], np.asarray(probabilities)[mask], classes
        )
        rows.extend({
            "center": center_value,
            "n": int(mask.sum()),
            "metric": metric,
            "estimate": value,
            "reason": "",
        } for metric, value in estimates.items())
    pd.DataFrame(rows).to_csv(
        output_base / "metrics" / f"{stem}_per_center_metrics.csv", index=False
    )


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, type):
        return f"{value.__module__}.{value.__name__}"
    return value


def _class_label(encoded_value: object, encoder: LabelEncoder) -> str:
    try:
        return str(encoder.inverse_transform([int(encoded_value)])[0])
    except Exception:
        return str(encoded_value)


def _save_final_lasso_paths(
    pipeline: FittedFeaturePipeline,
    detail_dir: Path,
) -> None:
    """Save final-refit LASSO source data and R-rendered figures only."""
    if (
        pipeline.lasso_coefficient_path_ is None
        or pipeline.lasso_cv_curve_ is None
        or pipeline.lasso_best_lambda_ is None
        or pipeline.lasso_lambda_min_ is None
    ):
        return
    coefficient_path = pipeline.lasso_coefficient_path_.copy()
    selected = set(pipeline.lasso_features_)
    path_features = set(coefficient_path["feature"].astype(str))
    if not path_features:
        return
    if path_features != selected:
        raise RuntimeError(
            "Final LASSO path is not restricted exactly to lambda.1se-selected features. "
            f"path_only={sorted(path_features - selected)}; "
            f"selected_only={sorted(selected - path_features)}"
        )
    path_file = detail_dir / "lasso_selected_feature_coefficient_path.csv"
    cv_file = detail_dir / "lasso_cv_curve.csv"
    coefficient_path.to_csv(path_file, index=False)

def _save_model_bundle_details(
    bundle: FittedModelBundle,
    encoder: LabelEncoder,
    output_base: Path,
) -> None:
    model_root = output_base / "models" / "details" / bundle.model_name
    model_root.mkdir(parents=True, exist_ok=True)
    with (model_root / "bundle_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": bundle.model_name,
                "best_parameters": _json_safe(bundle.model_params),
                "n_imputations": len(bundle.classifiers),
                "class_mapping": {
                    str(index): str(value) for index, value in enumerate(encoder.classes_)
                },
                "imputation_feature_columns": bundle.feature_columns,
                "analysis_feature_columns_before_preprocessing": (
                    bundle.analysis_feature_columns or bundle.feature_columns
                ),
                "multiple_imputation_feature_selection": (
                    bundle.feature_pipelines[0].lasso_selection_scope_
                    if bundle.feature_pipelines else None
                ),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    for imputation_index, (pipeline, classifier) in enumerate(
        zip(bundle.feature_pipelines, bundle.classifiers), 1
    ):
        detail_dir = model_root / f"imputation_{imputation_index:02d}"
        detail_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"selected_feature": pipeline.selected_features_}).to_csv(
            detail_dir / "selected_features.csv", index=False
        )
        if pipeline.variance_table_ is not None:
            pipeline.variance_table_.to_csv(detail_dir / "variance_filter.csv", index=False)
        if pipeline.spearman_priority_table_ is not None:
            pipeline.spearman_priority_table_.to_csv(
                detail_dir / "spearman_filter.csv", index=False
            )
        if pipeline.univariate_table_ is not None:
            pipeline.univariate_table_.to_csv(detail_dir / "univariate_screening.csv", index=False)
        if pipeline.lasso_coefficients_ is not None:
            pipeline.lasso_coefficients_.to_csv(
                detail_dir / "lasso_grouped_multinomial_coefficients.csv", index=False
            )
        if pipeline.lasso_cv_curve_ is not None:
            pipeline.lasso_cv_curve_.to_csv(detail_dir / "lasso_cv_curve.csv", index=False)
        _save_final_lasso_paths(pipeline, detail_dir)

        preprocessing_summary = {
            "standardization_enabled": pipeline.use_standardization,
            "variance_filter_enabled": pipeline.use_low_variance,
            "variance_threshold": pipeline.low_variance_threshold,
            "continuous_columns": pipeline.continuous_columns_,
            "categorical_columns": pipeline.categorical_columns_,
            "encoded_features": pipeline.base_output_columns_,
            "after_variance": pipeline.variance_features_,
            "after_spearman": pipeline.spearman_features_,
            "spearman_filter_rule": (
                "iteratively remove the member of the strongest correlated pair with "
                "higher mean absolute correlation to active predictors; exact ties use "
                "higher raw training-fold missingness, then descending feature name"
            ),
            "after_univariate": pipeline.univariate_features_,
            "after_lasso": pipeline.lasso_features_,
            "lambda_min": pipeline.lasso_lambda_min_,
            "lambda_1se": pipeline.lasso_best_lambda_,
            "lasso_objective": pipeline.lasso_objective_,
            "lasso_penalty": pipeline.lasso_penalty_,
            "lasso_selection_scope": pipeline.lasso_selection_scope_,
            "lasso_standardization": pipeline.lasso_standardization_,
            "lasso_figure_scope": (
                "final full-development refit only; coefficient paths restricted to "
                "features nonzero at lambda.1se"
            ),
        }
        if pipeline.base_transformer_ is not None:
            continuous_transformer = pipeline.base_transformer_.named_transformers_.get("continuous")
            if hasattr(continuous_transformer, "mean_"):
                preprocessing_summary["continuous_scaler_mean"] = continuous_transformer.mean_
                preprocessing_summary["continuous_scaler_scale"] = continuous_transformer.scale_
            categorical_transformer = pipeline.base_transformer_.named_transformers_.get("categorical")
            if hasattr(categorical_transformer, "categories_"):
                preprocessing_summary["categorical_levels"] = {
                    column: list(map(str, levels))
                    for column, levels in zip(
                        pipeline.categorical_columns_, categorical_transformer.categories_
                    )
                }
        if pipeline.dl_scaler_ is not None:
            preprocessing_summary["dl_scaler_mean"] = pipeline.dl_scaler_.mean_
            preprocessing_summary["dl_scaler_scale"] = pipeline.dl_scaler_.scale_
        if pipeline.dl_pca_ is not None:
            pd.DataFrame(
                pipeline.dl_pca_.components_,
                index=pipeline.pc_columns_,
                columns=pipeline.dl_columns_,
            ).to_csv(detail_dir / "dl_pca_loadings.csv.gz", compression="gzip")
            preprocessing_summary["dl_pca_explained_variance_ratio"] = (
                pipeline.dl_pca_.explained_variance_ratio_
            )
        with (detail_dir / "preprocessing_parameters.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(preprocessing_summary), handle, ensure_ascii=False, indent=2)

        with (detail_dir / "classifier_parameters.json").open("w", encoding="utf-8") as handle:
            json.dump(
                _json_safe(classifier.get_params(deep=False)),
                handle,
                ensure_ascii=False,
                indent=2,
            )
        features = list(pipeline.selected_features_)
        if hasattr(classifier, "coef_"):
            coefficients = np.asarray(classifier.coef_)
            intercepts = np.asarray(getattr(classifier, "intercept_", np.zeros(coefficients.shape[0])))
            fitted_classes = list(getattr(classifier, "classes_", []))
            if len(fitted_classes) == coefficients.shape[0]:
                row_labels = [f"class_{_class_label(value, encoder)}" for value in fitted_classes]
            elif coefficients.shape[0] == len(list(combinations(fitted_classes, 2))):
                row_labels = [
                    f"ovo_{_class_label(left, encoder)}_vs_{_class_label(right, encoder)}"
                    for left, right in combinations(fitted_classes, 2)
                ]
            else:
                row_labels = [f"coefficient_row_{index + 1}" for index in range(coefficients.shape[0])]
            rows = []
            for row_index, label in enumerate(row_labels):
                rows.append({"contrast": label, "term": "(Intercept)", "weight": float(intercepts[row_index])})
                rows.extend({
                    "contrast": label,
                    "term": feature,
                    "weight": float(weight),
                } for feature, weight in zip(features, coefficients[row_index]))
            pd.DataFrame(rows).to_csv(detail_dir / "classifier_weights.csv", index=False)
        if hasattr(classifier, "feature_importances_"):
            pd.DataFrame({
                "feature": features,
                "importance": np.asarray(classifier.feature_importances_, dtype=float),
            }).sort_values("importance", ascending=False).to_csv(
                detail_dir / "classifier_feature_importances.csv", index=False
            )
        if hasattr(classifier, "theta_"):
            rows = []
            for class_index, encoded_class in enumerate(classifier.classes_):
                for feature_index, feature in enumerate(features):
                    rows.append({
                        "class": _class_label(encoded_class, encoder),
                        "feature": feature,
                        "mean": float(classifier.theta_[class_index, feature_index]),
                        "variance": float(classifier.var_[class_index, feature_index]),
                        "class_prior": float(classifier.class_prior_[class_index]),
                    })
            pd.DataFrame(rows).to_csv(detail_dir / "gaussian_nb_parameters.csv", index=False)
        if hasattr(classifier, "support_vectors_"):
            pd.DataFrame(classifier.support_vectors_, columns=features).to_csv(
                detail_dir / "support_vectors.csv.gz", index=False, compression="gzip"
            )
            pd.DataFrame(classifier.dual_coef_).to_csv(
                detail_dir / "dual_coefficients.csv.gz", index=False, compression="gzip"
            )
            pd.DataFrame({
                "intercept": np.asarray(classifier.intercept_, dtype=float),
                "probA": np.resize(np.asarray(getattr(classifier, "probA_", []), dtype=float), len(classifier.intercept_)),
                "probB": np.resize(np.asarray(getattr(classifier, "probB_", []), dtype=float), len(classifier.intercept_)),
            }).to_csv(detail_dir / "svm_intercepts_probability_calibration.csv", index=False)
            pd.DataFrame({
                "class": [_class_label(value, encoder) for value in classifier.classes_],
                "n_support": classifier.n_support_,
            }).to_csv(detail_dir / "svm_support_counts.csv", index=False)


def _save_completed_datasets(
    completed: Sequence[pd.DataFrame],
    metadata: pd.DataFrame,
    output_directory: Path,
    prefix: str,
    clinical_columns: Sequence[str],
    seed_scope: str,
) -> List[dict]:
    output_directory.mkdir(parents=True, exist_ok=True)
    fingerprint_rows = []
    for imputation_index, frame in enumerate(completed, 1):
        table = pd.concat(
            [metadata.reset_index(drop=True), frame.reset_index(drop=True)], axis=1
        )
        output_path = output_directory / f"{prefix}_imputation_{imputation_index:02d}.xlsx"
        save_excel(
            table,
            str(output_path),
        )
        fingerprint_columns = ["__ID__", *clinical_columns]
        canonical = table[fingerprint_columns].to_csv(
            index=False,
            na_rep="<NA>",
            float_format="%.17g",
            lineterminator="\n",
        ).encode("utf-8")
        fingerprint_rows.append({
            "dataset": prefix,
            "imputation": imputation_index,
            "n_rows": len(table),
            "clinical_columns_json": json.dumps(list(clinical_columns), ensure_ascii=False),
            "id_and_completed_clinical_sha256": hashlib.sha256(canonical).hexdigest(),
            "seed_scope": seed_scope,
            "master_seed": Config.RANDOM_STATE,
            "shared_cache_directory": Config.IMPUTATION_CACHE_DIR,
            "model_independent": True,
            "saved_file": output_path.name,
        })
    return fingerprint_rows


def _write_manifest(
    output_base: Path,
    train_path: str,
    test_path: str,
    external_path: Optional[str],
    schema: ResolvedSchema,
    encoder: LabelEncoder,
    clinical_columns: Sequence[str],
    clinical_analysis_columns: Sequence[str],
    analysis_feature_columns: Sequence[str],
    split_modes: Dict[str, str],
) -> None:
    r_versions = _r_runtime_versions()
    code_directory = Path(__file__).resolve().parent
    code_files = [
        "run_radiomics_modeling.py",
        "radiomics_config.py",
        "radiomics_core.py",
        "radiomics_schema.py",
        "radiomics_splitting.py",
        "radiomics_sequential_nested.py",
        "r_glmnet_multinomial.R",
    ]
    manifest = {
        "created_at": datetime.now().isoformat(),
        "workflow": "sequential_leakage_safe_nested_5x5",
        "task": "three_class_classification",
        "development_file": os.path.abspath(train_path),
        "independent_test_file": os.path.abspath(test_path),
        "development_sha256": file_sha256(train_path),
        "independent_test_sha256": file_sha256(test_path),
        "external_validation_file": os.path.abspath(external_path) if external_path else None,
        "external_validation_sha256": file_sha256(external_path) if external_path else None,
        "schema": {
            "id_column": schema.id_column,
            "target_column": schema.target_column,
            "center_column": schema.center_column,
            "n_features": len(schema.feature_columns),
        },
        "class_mapping": {str(index): str(value) for index, value in enumerate(encoder.classes_)},
        "code_sha256": {
            name: file_sha256(str(code_directory / name)) for name in code_files
        },
        "random_seed": Config.RANDOM_STATE,
        "id_ordering": "stable numeric-aware ascending sort before splitting",
        "outer_folds": Config.N_SPLITS,
        "inner_folds": Config.INNER_CV_FOLDS,
        "split_modes": split_modes,
        "imputation": {
            "enabled": Config.USE_IMPUTATION,
            "full_clinical_imputation_columns": list(clinical_columns),
            "shared_cache_directory": Config.IMPUTATION_CACHE_DIR,
            "cache_key_rule": (
                "SHA-256 of ordered clinical training/prediction values, variable types, "
                "MICE settings, row counts, and fold-specific seed"
            ),
            "m": Config.N_IMPUTATIONS if Config.USE_IMPUTATION else 1,
            "iterations": Config.MAX_ITER,
            "engine": "R mice",
            "continuous": "pmm",
            "binary": "logreg",
            "nominal": "polyreg",
            "prediction_rows": "mice ignore=TRUE; rows are imputed but do not fit imputation models",
            "outcome_used": False,
            "performance_pooling": "mean class probabilities; Rubin rules are not valid for AUC or arbitrary ML metrics",
            "rubin_scope": "available only for compatible scalar parameter estimates with within-imputation variances",
        },
        "analysis": {
            "clinical_analysis_columns_after_imputation": list(clinical_analysis_columns),
            "all_analysis_feature_columns_before_preprocessing": list(analysis_feature_columns),
            "auxiliary_imputation_columns_are_predictors": False,
            "fixed_subset_requirement": (
                "clinical analysis subsets must be prespecified or outcome-independent; "
                "outcome-driven selection belongs inside each training fold"
            ),
        },
        "feature_selection": {
            "icc": "completed upstream",
            "standardization_enabled": Config.USE_STANDARDIZATION,
            "low_variance_enabled": Config.USE_LOW_VARIANCE,
            "low_variance_threshold_after_encoding_and_optional_scaling": Config.LOW_VARIANCE_THRESHOLD,
            "spearman_threshold": Config.SPEARMAN_THRESHOLD,
            "spearman_filter_rule": (
                "outcome-independent iterative strongest-pair pruning: remove higher mean "
                "absolute correlation, then higher raw training-fold missingness, then "
                "descending feature name"
            ),
            "univariate_correction": Config.UNIVARIATE_CORRECTION,
            "univariate_alpha": Config.UNIVARIATE_ALPHA,
            "lasso_engine": "R glmnet",
            "lasso_family": "multinomial",
            "lasso_type_multinomial": "grouped",
            "lasso_measure": "deviance",
            "lasso_lambda": "lambda.1se",
        },
        "saved_artifacts": {
            "stage_data_level": Config.STAGE_DATA_LEVEL,
            "stage_matrix_format": "gzip-compressed CSV with ID/target/center metadata",
            "oof_completed_datasets": True,
            "final_completed_development_and_test_datasets": True,
            "outer_fold_metrics": True,
            "pooled_oof_metrics": True,
            "development_apparent_metrics": "saved and explicitly not treated as validation",
            "classifier_parameters_and_applicable_weights": True,
        },
        "model_selection": {
            "strategy": "sequential inner-fold selection",
            "primary_metric": "macro one-vs-rest AUC",
            "auc_tolerance": Config.MODEL_SELECTION_AUC_TOLERANCE,
            "tie_breaker": "within AUC tolerance: mean multinomial log loss then prespecified model priority",
            "candidate_models": list(Config.MODELS),
            "family_selection_data": "nested outer-validation folds in the development cohort only",
            "primary_oof_reporting": "one fixed selected classifier family across all outer folds",
            "foldwise_classifier_splicing": False,
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": _installed_version("joblib"),
            "R": r_versions["R"],
            "glmnet_R": r_versions["glmnet"],

        },
    }
    with (output_base / "parameters" / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def run_sequential_nested_workflow(
    train_path: str,
    test_path: str,
    external_path: Optional[str] = None,
    id_column: Optional[str] = None,
    target_column: Optional[str] = None,
    center_column: Optional[str] = None,
    categorical_columns: Optional[Sequence[str]] = None,
    continuous_columns: Optional[Sequence[str]] = None,
) -> dict:
    if Config.N_SPLITS != 5 or Config.INNER_CV_FOLDS != 5 or Config.LASSO_CV_FOLDS != 5:
        raise ValueError("The locked protocol requires outer=5, inner=5, and LASSO CV=5.")
    if Config.N_IMPUTATIONS != 5 and Config.USE_IMPUTATION:
        raise ValueError("The locked clinical-imputation protocol requires exactly five imputations.")

    development_raw = pd.read_excel(train_path)
    independent_test_raw = pd.read_excel(test_path)
    external_validation_raw = pd.read_excel(external_path) if external_path else None
    schema = resolve_schema(
        development_raw,
        id_column=id_column,
        target_column=target_column,
        center_column=center_column,
        require_center=Config.USE_CENTER_STRATIFY,
    )
    validate_cohorts(development_raw, independent_test_raw, schema)
    if external_validation_raw is not None:
        validate_cohorts(development_raw, external_validation_raw, schema)
        validate_cohorts(independent_test_raw, external_validation_raw, schema)
    if schema.center_column is None:
        raise ValueError("This protocol requires a center column for target-center stratification.")
    output_base = Path(Config.OUTPUT_DIRS["base"])
    for directory in Config.OUTPUT_DIRS.values():
        Path(directory).mkdir(parents=True, exist_ok=True)
    (output_base / "parameters" / "inner_search").mkdir(parents=True, exist_ok=True)
    (output_base / "parameters" / "inner_splits").mkdir(parents=True, exist_ok=True)
    input_directory = Path(Config.OUTPUT_DIRS["data_processed"]) / "00_inputs"
    input_directory.mkdir(parents=True, exist_ok=True)
    save_excel(development_raw, str(input_directory / "development_raw.xlsx"))
    save_excel(independent_test_raw, str(input_directory / "independent_test_raw.xlsx"))
    if external_validation_raw is not None:
        save_excel(external_validation_raw, str(input_directory / "external_validation_raw.xlsx"))

    development, development_order = sort_cohort_by_id(
        development_raw, schema.id_column, "development"
    )
    independent_test, test_order = sort_cohort_by_id(
        independent_test_raw, schema.id_column, "independent_test"
    )
    order_tables = [development_order, test_order]
    external_validation = None
    if external_validation_raw is not None:
        external_validation, external_order = sort_cohort_by_id(
            external_validation_raw, schema.id_column, "external_validation"
        )
        order_tables.append(external_order)
    save_excel(development, str(input_directory / "development_sorted.xlsx"))
    save_excel(independent_test, str(input_directory / "independent_test_sorted.xlsx"))
    if external_validation is not None:
        save_excel(external_validation, str(input_directory / "external_validation_sorted.xlsx"))
    save_excel(
        pd.concat(order_tables, ignore_index=True),
        str(output_base / "parameters" / "id_sort_ledger.xlsx"),
    )
    Config.CENTER_COL = schema.center_column
    save_schema(schema, output_base / "parameters" / "schema_resolved.json")

    encoder = LabelEncoder()
    y = encoder.fit_transform(development[schema.target_column])
    if len(encoder.classes_) != 3:
        raise ValueError(f"Expected exactly three target classes, found {list(encoder.classes_)}")
    classes = np.arange(3)
    metric_definitions = pd.DataFrame([
        {"metric": "overall_accuracy", "definition": "Correct argmax classifications divided by all patients."},
        {"metric": "balanced_accuracy / macro_recall / macro_sensitivity_ovr", "definition": "Unweighted mean of the three one-vs-rest sensitivities."},
        {"metric": "macro_accuracy_ovr", "definition": "Unweighted mean of classwise one-vs-rest (TP+TN)/N; differs from overall accuracy."},
        {"metric": "macro_specificity_ovr", "definition": "Unweighted mean of the three one-vs-rest specificities."},
        {"metric": "macro_ppv_ovr / macro_precision", "definition": "Unweighted mean of classwise positive predictive values."},
        {"metric": "macro_npv_ovr", "definition": "Unweighted mean of classwise negative predictive values."},
        {"metric": "macro_f1_ovr / macro_f1", "definition": "Unweighted mean of classwise F1 scores."},
        {"metric": "macro_auc_ovr", "definition": "Unweighted mean of three probability-based one-vs-rest ROC AUCs."},
        {"metric": "class_k_*_ovr", "definition": "One-vs-rest metric for encoded class k; see class_mapping in run_manifest.json."},
        {"metric": "development_apparent_*", "definition": "Resubstitution result from the final full-development fit; not an internal-validation estimate."},
    ])
    save_excel(
        metric_definitions,
        str(output_base / "metrics" / "metric_definitions.xlsx"),
    )
    try:
        y_test = encoder.transform(independent_test[schema.target_column])
    except ValueError as exc:
        raise ValueError("Independent test contains a class absent from development data.") from exc
    if set(np.unique(y_test)) != set(classes):
        raise ValueError("Independent test must contain all three classes for macro-AUC evaluation.")
    y_external = None
    if external_validation is not None:
        try:
            y_external = encoder.transform(external_validation[schema.target_column])
        except ValueError as exc:
            raise ValueError("External validation contains a class absent from development data.") from exc
        if set(np.unique(y_external)) != set(classes):
            raise ValueError("External validation must contain all three classes for macro-AUC evaluation.")
    feature_audit = infer_variable_types(
        development,
        schema.feature_columns,
        categorical_max_levels=Config.CATEGORICAL_MAX_LEVELS,
        categorical_overrides=categorical_columns,
        continuous_overrides=continuous_columns,
    )
    save_excel(feature_audit, str(output_base / "parameters" / "variable_type_audit.xlsx"))
    Config.VARIABLE_TYPES = dict(
        zip(feature_audit["column"], feature_audit["variable_type"])
    )

    if Config.ANALYSIS_MODE == "clinical":
        clinical_columns = list(Config.CLINICAL_COLUMNS or schema.feature_columns)
    else:
        clinical_columns = list(Config.CLINICAL_COLUMNS or [])
    unknown_clinical = sorted(set(clinical_columns) - set(schema.feature_columns))
    if unknown_clinical:
        raise ValueError(f"Declared clinical columns are not features: {unknown_clinical}")
    clinical_analysis_columns = list(
        Config.CLINICAL_ANALYSIS_COLUMNS or clinical_columns
    )
    unknown_clinical_analysis = sorted(
        set(clinical_analysis_columns) - set(clinical_columns)
    )
    if unknown_clinical_analysis:
        raise ValueError(
            "Clinical analysis columns must be a subset of the full clinical "
            f"imputation set: {unknown_clinical_analysis}"
        )
    if Config.ANALYSIS_MODE == "clinical":
        analysis_feature_columns = list(clinical_analysis_columns)
    elif Config.ANALYSIS_MODE == "fusion":
        clinical_analysis_set = set(clinical_analysis_columns)
        clinical_set = set(clinical_columns)
        analysis_feature_columns = [
            column for column in schema.feature_columns
            if column not in clinical_set or column in clinical_analysis_set
        ]
    else:
        analysis_feature_columns = list(schema.feature_columns)
    if not analysis_feature_columns:
        raise ValueError("No analysis predictors remain after applying the column configuration.")
    with (output_base / "parameters" / "analysis_feature_columns.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "analysis_mode": Config.ANALYSIS_MODE,
                "full_clinical_imputation_columns": clinical_columns,
                "clinical_analysis_columns_after_imputation": clinical_analysis_columns,
                "all_analysis_feature_columns_before_preprocessing": analysis_feature_columns,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    clinical_types = _clinical_type_map(feature_audit, clinical_columns)
    evaluation_frames = [development, independent_test]
    if external_validation is not None:
        evaluation_frames.append(external_validation)
    missing_columns = [
        column for column in schema.feature_columns
        if any(frame[column].isna().any() for frame in evaluation_frames)
    ]
    missing_outside_clinical = sorted(set(missing_columns) - set(clinical_columns))
    if missing_outside_clinical:
        raise ValueError(
            "Only declared clinical variables may be imputed; missing nonclinical columns: "
            f"{missing_outside_clinical}"
        )
    if missing_columns and not Config.USE_IMPUTATION:
        raise ValueError(f"Missing clinical data require --use-imputation: {missing_columns}")
    if Config.USE_IMPUTATION and not clinical_columns:
        raise ValueError("Imputation is enabled but no clinical columns were declared.")

    features = development[schema.feature_columns].copy()
    test_features = independent_test[schema.feature_columns].copy()
    external_features = (
        external_validation[schema.feature_columns].copy()
        if external_validation is not None else None
    )
    development_metadata = _cohort_metadata(development, schema, "development")
    test_metadata = _cohort_metadata(independent_test, schema, "independent_test")
    external_metadata = (
        _cohort_metadata(external_validation, schema, "external_validation")
        if external_validation is not None else None
    )
    center = development[schema.center_column].astype(str).to_numpy()
    ids = development[schema.id_column].to_numpy()
    seed_ledger = SeedLedger(Config.RANDOM_STATE)

    outer_seed = seed_ledger.derive("outer_split")
    outer_splits, outer_mode = make_target_center_splits(
        y, center, Config.N_SPLITS, outer_seed
    )
    outer_assignments = split_assignment_table(
        ids,
        development[schema.target_column].to_numpy(),
        center,
        outer_splits,
        "outer_fold",
    )
    save_excel(outer_assignments, str(output_base / "parameters" / "outer_fold_assignments.xlsx"))
    outer_split_directory = Path(Config.OUTPUT_DIRS["data_splits"]) / "outer"
    for outer_fold, (outer_train_idx, outer_validation_idx) in enumerate(outer_splits, 1):
        fold_directory = outer_split_directory / f"outer_{outer_fold:02d}"
        fold_directory.mkdir(parents=True, exist_ok=True)
        save_excel(
            development.iloc[outer_train_idx].reset_index(drop=True),
            str(fold_directory / "train_before_preprocessing.xlsx"),
        )
        save_excel(
            development.iloc[outer_validation_idx].reset_index(drop=True),
            str(fold_directory / "validation_before_preprocessing.xlsx"),
        )
    balance_tables = [split_balance_table(outer_assignments, "outer_fold", "outer")]

    prepared_inner = {}
    split_modes = {"outer": outer_mode}
    for outer_fold, (outer_train_idx, _) in enumerate(outer_splits, 1):
        inner_seed = seed_ledger.derive("inner_split", "outer", outer_fold)
        inner_splits, inner_mode = make_target_center_splits(
            y[outer_train_idx], center[outer_train_idx], Config.INNER_CV_FOLDS, inner_seed
        )
        prepared_inner[outer_fold] = inner_splits
        split_modes[f"outer_{outer_fold}_inner"] = inner_mode
        assignment = split_assignment_table(
            ids[outer_train_idx],
            development.iloc[outer_train_idx][schema.target_column].to_numpy(),
            center[outer_train_idx],
            inner_splits,
            "inner_fold",
        )
        save_excel(
            assignment,
            str(output_base / "parameters" / "inner_splits" / f"outer_{outer_fold}_inner_assignments.xlsx"),
        )
        balance_tables.append(split_balance_table(assignment, "inner_fold", f"outer_{outer_fold}_inner"))

    final_inner_seed = seed_ledger.derive("inner_split", "full_development")
    final_inner_splits, final_inner_mode = make_target_center_splits(
        y, center, Config.INNER_CV_FOLDS, final_inner_seed
    )
    split_modes["full_development_inner"] = final_inner_mode
    final_assignment = split_assignment_table(
        ids,
        development[schema.target_column].to_numpy(),
        center,
        final_inner_splits,
        "inner_fold",
    )
    save_excel(
        final_assignment,
        str(output_base / "parameters" / "inner_splits" / "full_development_inner_assignments.xlsx"),
    )
    balance_tables.append(split_balance_table(final_assignment, "inner_fold", "full_development_inner"))
    save_excel(pd.concat(balance_tables, ignore_index=True), str(output_base / "parameters" / "split_balance.xlsx"))
    seed_ledger.table().to_csv(output_base / "parameters" / "seed_ledger_pretraining.csv", index=False)
    _write_manifest(
        output_base,
        train_path,
        test_path,
        external_path,
        schema,
        encoder,
        clinical_columns,
        clinical_analysis_columns,
        analysis_feature_columns,
        split_modes,
    )

    n_imputations = Config.N_IMPUTATIONS if Config.USE_IMPUTATION else 1
    oof = {
        model: np.full((len(development), n_imputations, len(classes)), np.nan)
        for model in Config.MODELS
    }
    oof_completed = [
        pd.DataFrame(index=np.arange(len(development)), columns=features.columns)
        for _ in range(n_imputations)
    ]
    all_selection_audit = []
    all_inner_summary = []

    for outer_fold, (outer_train_idx, outer_validation_idx) in enumerate(outer_splits, 1):
        stage = f"outer_{outer_fold}"
        logger.info("Outer fold %d/5: building one reusable inner preprocessing cache", outer_fold)
        outer_train_features = features.iloc[outer_train_idx].reset_index(drop=True)
        outer_validation_features = features.iloc[outer_validation_idx].reset_index(drop=True)
        outer_train_metadata = development_metadata.iloc[outer_train_idx].reset_index(drop=True)
        outer_validation_metadata = development_metadata.iloc[outer_validation_idx].reset_index(drop=True)
        y_outer_train = y[outer_train_idx]
        cache, selection_rows = _build_inner_cache(
            outer_train_features,
            y_outer_train,
            prepared_inner[outer_fold],
            clinical_columns,
            clinical_types,
            seed_ledger,
            stage,
            metadata=outer_train_metadata,
            analysis_columns=analysis_feature_columns,
        )
        all_selection_audit.extend(selection_rows)
        best_params, search_table, summary = _tune_models(cache, classes, seed_ledger, stage)
        search_table.to_csv(
            output_base / "parameters" / "inner_search" / f"{stage}_classifier_search.csv",
            index=False,
        )
        all_inner_summary.append(summary)
        _, fold_predictions, refit_audit, fold_preprocessing = _fit_outer_models(
            outer_train_features,
            y_outer_train,
            outer_validation_features,
            best_params,
            clinical_columns,
            clinical_types,
            classes,
            seed_ledger,
            f"{stage}_full_refit",
            train_metadata=outer_train_metadata,
            validation_metadata=outer_validation_metadata,
            analysis_columns=analysis_feature_columns,
        )
        all_selection_audit.extend(
            {"stage": f"{stage}_full_refit", "inner_fold": None, **row} for row in refit_audit
        )
        for model_name, probabilities in fold_predictions.items():
            stacked = np.stack(probabilities, axis=1)
            oof[model_name][outer_validation_idx] = stacked
        for imputation_index, completed in enumerate(
            fold_preprocessing["validation_completed"]
        ):
            oof_completed[imputation_index].iloc[outer_validation_idx, :] = completed.to_numpy()

    save_excel(pd.concat(all_inner_summary, ignore_index=True), str(output_base / "parameters" / "outer_inner_model_summary.xlsx"))
    save_excel(pd.DataFrame(all_selection_audit), str(output_base / "feature_selection" / "fold_selection_audit.xlsx"))

    oof_imputation_directory = Path(Config.OUTPUT_DIRS["imputation"]) / "oof_development"
    oof_imputation_directory.mkdir(parents=True, exist_ok=True)
    oof_imputation_fingerprints = []
    for imputation_index, completed in enumerate(oof_completed, 1):
        completed = completed.infer_objects(copy=False)
        if completed.isna().any().any():
            missing = completed.columns[completed.isna().any()].tolist()
            raise RuntimeError(
                f"OOF completed dataset {imputation_index} is incomplete; columns={missing[:10]}"
            )
        table = pd.concat(
            [development_metadata.reset_index(drop=True), completed.reset_index(drop=True)],
            axis=1,
        )
        output_path = oof_imputation_directory / f"oof_imputation_{imputation_index:02d}.xlsx"
        save_excel(table, str(output_path))
        fingerprint_columns = ["__ID__", *clinical_columns]
        canonical = table[fingerprint_columns].to_csv(
            index=False,
            na_rep="<NA>",
            float_format="%.17g",
            lineterminator="\n",
        ).encode("utf-8")
        oof_imputation_fingerprints.append({
            "dataset": "oof_development",
            "imputation": imputation_index,
            "n_rows": len(table),
            "clinical_columns_json": json.dumps(list(clinical_columns), ensure_ascii=False),
            "id_and_completed_clinical_sha256": hashlib.sha256(canonical).hexdigest(),
            "seed_scope": "outer-fold-specific; see parameters/seed_ledger.csv",
            "master_seed": Config.RANDOM_STATE,
            "shared_cache_directory": Config.IMPUTATION_CACHE_DIR,
            "model_independent": True,
            "saved_file": output_path.name,
        })
    pd.DataFrame(oof_imputation_fingerprints).to_csv(
        oof_imputation_directory / "imputation_fingerprints.csv", index=False
    )

    outer_fold_metric_rows = []
    for model_name, probabilities in oof.items():
        for outer_fold, (_, outer_validation_idx) in enumerate(outer_splits, 1):
            fold_probability = probabilities[outer_validation_idx].mean(axis=1)
            fold_metrics = multiclass_metrics(
                y[outer_validation_idx], fold_probability, classes
            )
            outer_fold_metric_rows.extend({
                "outer_fold": outer_fold,
                "model": model_name,
                "metric": metric,
                "estimate": estimate,
                "n_validation": int(len(outer_validation_idx)),
            } for metric, estimate in fold_metrics.items())
    outer_fold_metrics = pd.DataFrame(outer_fold_metric_rows)
    save_excel(
        outer_fold_metrics,
        str(output_base / "metrics" / "outer_fold_point_metrics.xlsx"),
    )
    outer_fold_summary = (
        outer_fold_metrics.groupby(["model", "metric"], as_index=False)["estimate"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    outer_fold_summary["standard_error"] = (
        outer_fold_summary["std"] / np.sqrt(outer_fold_summary["count"])
    )
    save_excel(
        outer_fold_summary,
        str(output_base / "metrics" / "outer_fold_metric_summary.xlsx"),
    )
    locked_model, fixed_model_selection = _choose_fixed_model_from_outer_metrics(
        outer_fold_metrics
    )
    save_excel(
        fixed_model_selection,
        str(output_base / "parameters" / "fixed_model_family_selection.xlsx"),
    )

    oof_metrics = []
    oof_metric_ci = []
    for model_name, probabilities in oof.items():
        if np.isnan(probabilities).any():
            raise RuntimeError(f"OOF probabilities are incomplete for {model_name}.")
        table = _prediction_table(
            ids,
            development[schema.target_column].to_numpy(),
            y,
            probabilities,
            encoder,
        )
        save_excel(table, str(output_base / "predictions" / f"oof_predictions_{model_name}.xlsx"))
        mean_probability = probabilities.mean(axis=1)
        point = multiclass_metrics(y, mean_probability, classes)
        _save_evaluation_artifacts(
            output_base, "oof", model_name, y, mean_probability, classes, center
        )
        oof_metrics.extend({"model": model_name, "metric": key, "estimate": value} for key, value in point.items())
        intervals = bootstrap_metric_intervals(
            y,
            mean_probability,
            classes,
            Config.N_BOOTSTRAP,
            seed_ledger.derive("oof_bootstrap", model_name),
        )
        intervals.insert(0, "model", model_name)
        oof_metric_ci.extend(intervals.to_dict("records"))
    save_excel(pd.DataFrame(oof_metrics), str(output_base / "metrics" / "oof_point_metrics.xlsx"))
    save_excel(pd.DataFrame(oof_metric_ci), str(output_base / "metrics" / "oof_metrics_with_ci.xlsx"))

    logger.info("Full-development inner search; independent test is excluded from fitting and selection")
    final_cache, final_selection_audit = _build_inner_cache(
        features,
        y,
        final_inner_splits,
        clinical_columns,
        clinical_types,
        seed_ledger,
        "full_development",
        metadata=development_metadata,
        analysis_columns=analysis_feature_columns,
    )
    final_best_params, final_search, final_summary = _tune_models(
        final_cache, classes, seed_ledger, "full_development"
    )
    final_search.to_csv(
        output_base / "parameters" / "inner_search" / "full_development_classifier_search.csv",
        index=False,
    )
    save_excel(final_summary, str(output_base / "parameters" / "final_inner_model_summary.xlsx"))
    model_lock = {
        "locked_at": datetime.now().isoformat(),
        "selected_model": locked_model,
        "selection_data": "development cohort nested outer-validation folds only",
        "selection_metric": "mean of five outer-fold macro one-vs-rest AUCs",
        "auc_tolerance": Config.MODEL_SELECTION_AUC_TOLERANCE,
        "tie_breaker": "within AUC tolerance: mean outer-fold log loss then prespecified model priority",
        "primary_oof_reporting_model": locked_model,
        "foldwise_classifier_splicing": False,
        "candidate_model_oof_results_saved_for_comparison": True,
        "final_hyperparameter_tuning": "full-development inner five-fold CV after family lock",
        "best_parameters": final_best_params,
        "independent_test_used_for_selection": False,
        "external_validation_used_for_selection": False,
    }
    with (output_base / "parameters" / "model_lock.json").open("w", encoding="utf-8") as handle:
        json.dump(model_lock, handle, ensure_ascii=False, indent=2)

    # The primary OOF result must use one model family consistently across all
    # outer folds.  Its hyperparameters remain tuned independently inside each
    # outer-training partition, while the family is the classifier locked by
    # the full-development inner CV for final refitting.
    fixed_oof_probabilities = oof[locked_model]
    fixed_oof_table = _prediction_table(
        ids,
        development[schema.target_column].to_numpy(),
        y,
        fixed_oof_probabilities,
        encoder,
    )
    save_excel(
        fixed_oof_table,
        str(output_base / "predictions" / "oof_predictions_SelectedFixedModel.xlsx"),
    )
    fixed_oof_mean = fixed_oof_probabilities.mean(axis=1)
    fixed_oof_point = multiclass_metrics(y, fixed_oof_mean, classes)
    save_excel(
        pd.DataFrame([
            {"model": locked_model, "metric": key, "estimate": value}
            for key, value in fixed_oof_point.items()
        ]),
        str(output_base / "metrics" / "selected_fixed_model_oof_point_metrics.xlsx"),
    )
    fixed_oof_intervals = bootstrap_metric_intervals(
        y,
        fixed_oof_mean,
        classes,
        Config.N_BOOTSTRAP,
        seed_ledger.derive("selected_fixed_model_oof_bootstrap", locked_model),
    )
    fixed_oof_intervals.insert(0, "model", locked_model)
    save_excel(
        fixed_oof_intervals,
        str(output_base / "metrics" / "selected_fixed_model_oof_metrics_with_ci.xlsx"),
    )
    _save_evaluation_artifacts(
        output_base,
        "oof_selected_fixed",
        locked_model,
        y,
        fixed_oof_mean,
        classes,
        center,
    )

    logger.info("Model lock written; fitting full development and evaluating locked test cohort(s) once")
    locked_parameters = {locked_model: final_best_params[locked_model]}
    locked_evaluation_features = test_features.reset_index(drop=True)
    locked_evaluation_metadata = test_metadata.reset_index(drop=True)
    if external_features is not None:
        locked_evaluation_features = pd.concat(
            [locked_evaluation_features, external_features.reset_index(drop=True)],
            ignore_index=True,
        )
        locked_evaluation_metadata = pd.concat(
            [locked_evaluation_metadata, external_metadata.reset_index(drop=True)],
            ignore_index=True,
        )
    final_bundles, locked_evaluation_predictions, final_refit_audit, final_preprocessing = _fit_outer_models(
        features,
        y,
        locked_evaluation_features,
        locked_parameters,
        clinical_columns,
        clinical_types,
        classes,
        seed_ledger,
        "locked_full_development_refit",
        train_metadata=development_metadata,
        validation_metadata=locked_evaluation_metadata,
        analysis_columns=analysis_feature_columns,
    )
    test_predictions = {
        model_name: [array[:len(independent_test)] for array in arrays]
        for model_name, arrays in locked_evaluation_predictions.items()
    }
    external_predictions = (
        {
            model_name: [array[len(independent_test):] for array in arrays]
            for model_name, arrays in locked_evaluation_predictions.items()
        }
        if external_validation is not None else None
    )
    final_audit = pd.DataFrame(
        [{"stage": "full_development_inner", **row} for row in final_selection_audit]
        + [{"stage": "locked_full_development_refit", **row} for row in final_refit_audit]
    )
    save_excel(final_audit, str(output_base / "feature_selection" / "final_selection_audit.xlsx"))

    final_imputation_directory = Path(Config.OUTPUT_DIRS["imputation"]) / "final_model"
    final_imputation_fingerprints = _save_completed_datasets(
        final_preprocessing["train_completed"],
        development_metadata,
        final_imputation_directory,
        "development",
        clinical_columns,
        str(final_preprocessing["imputation_seed"]),
    )
    test_completed = [
        frame.iloc[:len(independent_test)].reset_index(drop=True)
        for frame in final_preprocessing["validation_completed"]
    ]
    final_imputation_fingerprints.extend(_save_completed_datasets(
        test_completed,
        test_metadata,
        final_imputation_directory,
        "independent_test",
        clinical_columns,
        str(final_preprocessing["imputation_seed"]),
    ))
    if external_validation is not None:
        external_completed = [
            frame.iloc[len(independent_test):].reset_index(drop=True)
            for frame in final_preprocessing["validation_completed"]
        ]
        final_imputation_fingerprints.extend(_save_completed_datasets(
            external_completed,
            external_metadata,
            final_imputation_directory,
            "external_validation",
            clinical_columns,
            str(final_preprocessing["imputation_seed"]),
        ))
    pd.DataFrame(final_imputation_fingerprints).to_csv(
        final_imputation_directory / "imputation_fingerprints.csv", index=False
    )

    development_apparent_metrics = []
    development_apparent_metric_ci = []
    test_metrics = []
    test_metric_ci = []
    for model_name, bundle in final_bundles.items():
        joblib.dump(
            {
                "bundle": bundle,
                "label_encoder": encoder,
                "schema": schema,
                "model_lock": model_lock,
            },
            output_base / "models" / f"{model_name}_locked.joblib",
        )
        _save_model_bundle_details(bundle, encoder, output_base)

        development_probabilities_per_imputation = []
        for train_matrix, classifier in zip(
            final_preprocessing["train_matrices"], bundle.classifiers
        ):
            development_probabilities_per_imputation.append(
                _align_probabilities(
                    classifier.predict_proba(train_matrix), classifier.classes_, classes
                )
            )
        development_probabilities = np.stack(
            development_probabilities_per_imputation, axis=1
        )
        development_table = _prediction_table(
            development[schema.id_column].to_numpy(),
            development[schema.target_column].to_numpy(),
            y,
            development_probabilities,
            encoder,
        )
        save_excel(
            development_table,
            str(output_base / "predictions" / f"development_apparent_predictions_{model_name}.xlsx"),
        )
        development_mean = development_probabilities.mean(axis=1)
        development_point = multiclass_metrics(y, development_mean, classes)
        _save_evaluation_artifacts(
            output_base,
            "development_apparent",
            model_name,
            y,
            development_mean,
            classes,
            center,
        )
        development_apparent_metrics.extend({
            "model": model_name,
            "metric": key,
            "estimate": value,
            "interpretation": "apparent/resubstitution; not internal validation",
        } for key, value in development_point.items())
        development_intervals = bootstrap_metric_intervals(
            y,
            development_mean,
            classes,
            Config.N_BOOTSTRAP,
            seed_ledger.derive("development_apparent_bootstrap", model_name),
        )
        development_intervals.insert(0, "model", model_name)
        development_intervals.insert(
            1, "interpretation", "apparent/resubstitution; not internal validation"
        )
        development_apparent_metric_ci.extend(
            development_intervals.to_dict("records")
        )
        probabilities = np.stack(test_predictions[model_name], axis=1)
        table = _prediction_table(
            independent_test[schema.id_column].to_numpy(),
            independent_test[schema.target_column].to_numpy(),
            y_test,
            probabilities,
            encoder,
        )
        save_excel(table, str(output_base / "predictions" / f"test_predictions_{model_name}.xlsx"))
        mean_probability = probabilities.mean(axis=1)
        point = multiclass_metrics(y_test, mean_probability, classes)
        _save_evaluation_artifacts(
            output_base,
            "test",
            model_name,
            y_test,
            mean_probability,
            classes,
            independent_test[schema.center_column].astype(str).to_numpy(),
        )
        test_metrics.extend({"model": model_name, "metric": key, "estimate": value} for key, value in point.items())
        intervals = bootstrap_metric_intervals(
            y_test,
            mean_probability,
            classes,
            Config.N_BOOTSTRAP,
            seed_ledger.derive("test_bootstrap", model_name),
        )
        intervals.insert(0, "model", model_name)
        test_metric_ci.extend(intervals.to_dict("records"))
    save_excel(pd.DataFrame(test_metrics), str(output_base / "metrics" / "test_point_metrics.xlsx"))
    save_excel(pd.DataFrame(test_metric_ci), str(output_base / "metrics" / "test_metrics_with_ci.xlsx"))
    save_excel(
        pd.DataFrame(development_apparent_metrics),
        str(output_base / "metrics" / "development_apparent_point_metrics.xlsx"),
    )
    save_excel(
        pd.DataFrame(development_apparent_metric_ci),
        str(output_base / "metrics" / "development_apparent_metrics_with_ci.xlsx"),
    )

    if external_validation is not None:
        external_probabilities = np.stack(
            external_predictions[locked_model], axis=1
        )
        external_table = _prediction_table(
            external_validation[schema.id_column].to_numpy(),
            external_validation[schema.target_column].to_numpy(),
            y_external,
            external_probabilities,
            encoder,
        )
        save_excel(
            external_table,
            str(output_base / "predictions" / f"external_predictions_{locked_model}.xlsx"),
        )
        external_mean = external_probabilities.mean(axis=1)
        external_point = multiclass_metrics(y_external, external_mean, classes)
        _save_evaluation_artifacts(
            output_base,
            "external",
            locked_model,
            y_external,
            external_mean,
            classes,
            external_validation[schema.center_column].astype(str).to_numpy(),
        )
        save_excel(
            pd.DataFrame([
                {"model": locked_model, "metric": key, "estimate": value}
                for key, value in external_point.items()
            ]),
            str(output_base / "metrics" / "external_point_metrics.xlsx"),
        )
        external_intervals = bootstrap_metric_intervals(
            y_external,
            external_mean,
            classes,
            Config.N_BOOTSTRAP,
            seed_ledger.derive("external_bootstrap", locked_model),
        )
        external_intervals.insert(0, "model", locked_model)
        save_excel(
            external_intervals,
            str(output_base / "metrics" / "external_metrics_with_ci.xlsx"),
        )

    seed_ledger.table().to_csv(output_base / "parameters" / "seed_ledger.csv", index=False)

    logger.info("Sequential leakage-safe nested workflow completed; locked model=%s", locked_model)
    return {
        "schema": schema,
        "class_mapping": dict(enumerate(encoder.classes_)),
        "outer_split_mode": outer_mode,
        "locked_model": locked_model,
        "oof_probabilities": oof,
        "selected_fixed_oof_probabilities": oof[locked_model],
        "final_bundles": final_bundles,
    }
