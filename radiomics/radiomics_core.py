#!/usr/bin/env python3
"""Fold-local imputation, feature processing, selection, and evaluation."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from scipy.stats import chi2_contingency, kruskal
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from radiomics_config import Config, logger
from radiomics_splitting import make_target_center_splits


def adjust_pvalues(pvalues: Sequence[float], method: str = "none") -> np.ndarray:
    """Adjust p-values without adding a statsmodels dependency."""
    p = np.asarray(pvalues, dtype=float)
    p = np.clip(np.where(np.isfinite(p), p, 1.0), 0.0, 1.0)
    m = len(p)
    if m == 0 or method == "none":
        return p
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    order = np.argsort(p)
    ranked = p[order]
    if method == "holm":
        adjusted_ranked = np.minimum(
            np.maximum.accumulate((m - np.arange(m)) * ranked), 1.0
        )
    elif method == "fdr_bh":
        raw = ranked * m / np.arange(1, m + 1)
        adjusted_ranked = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    else:
        raise ValueError(f"Unsupported multiple-testing method: {method}")
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted


class RClinicalMICE:
    """Fold-local multiple imputation using the reference R mice package.

    Only explicitly declared clinical columns are passed to mice.  The
    validation rows are marked with mice(ignore=TRUE), so they are imputed but
    cannot influence imputation-model parameters.  Continuous, binary, and
    unordered categorical targets use pmm, logreg, and polyreg, respectively.
    """

    def __init__(
        self,
        n_imputations: int = 5,
        max_iter: int = 10,
        n_donors: int = 5,
        random_state: int = 42,
        clinical_columns: Optional[Sequence[str]] = None,
        clinical_types: Optional[Dict[str, str]] = None,
        cache_directory: Optional[str] = None,
        cache_context: Optional[str] = None,
    ):
        self.n_imputations = int(n_imputations)
        self.max_iter = int(max_iter)
        self.n_donors = int(n_donors)
        self.random_state = int(random_state)
        self.clinical_columns = list(clinical_columns or [])
        self.clinical_types = dict(clinical_types or {})
        self.cache_directory = Path(cache_directory) if cache_directory else None
        self.cache_context = str(cache_context or "mice")
        self.feature_columns_: List[str] = []
        self.training_reference_: Optional[pd.DataFrame] = None
        self.mice_audit_: Optional[pd.DataFrame] = None
        self.logged_events_: Optional[pd.DataFrame] = None
        self.cache_key_: Optional[str] = None
        self.cache_path_: Optional[str] = None
        self.cache_hit_: bool = False

    def _cache_signature(self, combined: pd.DataFrame, n_train: int) -> Tuple[str, dict]:
        canonical = combined.to_csv(
            index=False,
            na_rep="<NA>",
            float_format="%.17g",
            lineterminator="\n",
        ).encode("utf-8")
        payload = {
            "clinical_columns": self.clinical_columns,
            "clinical_types": self.clinical_types,
            "n_train": int(n_train),
            "n_prediction": int(len(combined) - n_train),
            "m": self.n_imputations,
            "max_iter": self.max_iter,
            "donors": self.n_donors,
            "seed": self.random_state,
            "input_sha256": hashlib.sha256(canonical).hexdigest(),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest(), payload

    def _read_cached_mice(self, cache_path: Path, cache_key: str) -> Optional[List[pd.DataFrame]]:
        manifest_path = cache_path / "cache_manifest.json"
        completed_paths = [
            cache_path / f"completed_{index:02d}.csv"
            for index in range(1, self.n_imputations + 1)
        ]
        if not manifest_path.is_file() or not all(path.is_file() for path in completed_paths):
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if manifest.get("cache_key") != cache_key:
            return None
        tables = [pd.read_csv(path) for path in completed_paths]
        expected_hashes = manifest.get("completed_sha256", [])
        if len(expected_hashes) != len(tables):
            return None
        actual_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in completed_paths]
        if actual_hashes != expected_hashes:
            return None
        audit_path = cache_path / "mice_audit.csv"
        events_path = cache_path / "logged_events.csv"
        self.mice_audit_ = pd.read_csv(audit_path) if audit_path.is_file() else None
        self.logged_events_ = pd.read_csv(events_path) if events_path.is_file() else None
        self.cache_hit_ = True
        return tables

    def _write_mice_cache(
        self,
        source_path: Path,
        cache_path: Path,
        cache_key: str,
        signature: dict,
    ) -> None:
        cache_path.mkdir(parents=True, exist_ok=True)
        completed_paths = []
        for index in range(1, self.n_imputations + 1):
            source = source_path / f"completed_{index:02d}.csv"
            destination = cache_path / source.name
            shutil.copy2(source, destination)
            completed_paths.append(destination)
        for name in ["mice_audit.csv", "logged_events.csv"]:
            source = source_path / name
            if source.is_file():
                shutil.copy2(source, cache_path / name)
        manifest = {
            "cache_key": cache_key,
            "cache_context": self.cache_context,
            **signature,
            "completed_sha256": [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in completed_paths
            ],
            "model_independent": True,
            "leakage_control": "prediction rows were imputed with mice ignore=TRUE",
        }
        (cache_path / "cache_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _validate(self, frame: pd.DataFrame, *, fitting: bool) -> None:
        if self.n_imputations != 5:
            raise ValueError("The locked protocol requires exactly five imputations.")
        if self.max_iter < 1 or self.n_donors < 1:
            raise ValueError("MICE iterations and PMM donors must be positive.")
        missing_columns = [c for c in self.clinical_columns if c not in frame.columns]
        if missing_columns:
            raise ValueError(f"Declared clinical columns are absent: {missing_columns}")
        outside = [
            c for c in frame.columns
            if frame[c].isna().any() and c not in self.clinical_columns
        ]
        if outside:
            raise ValueError(
                "Only declared clinical variables may be imputed; missing nonclinical "
                f"columns={outside}"
            )
        if fitting:
            all_missing = [c for c in self.clinical_columns if frame[c].notna().sum() == 0]
            if all_missing:
                raise ValueError(f"Clinical columns are entirely missing in this training fold: {all_missing}")

    def _run_mice(
        self,
        training: pd.DataFrame,
        prediction: Optional[pd.DataFrame],
    ) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        rscript = shutil.which("Rscript")
        script = Path(__file__).with_name("r_mice_fold.R")
        if not rscript:
            raise RuntimeError("Rscript was not found; R and the mice package are required.")
        if not script.is_file():
            raise FileNotFoundError(f"R mice helper not found: {script}")
        training_clinical = training[self.clinical_columns].reset_index(drop=True)
        prediction_clinical = (
            prediction[self.clinical_columns].reset_index(drop=True)
            if prediction is not None else None
        )
        combined = (
            pd.concat([training_clinical, prediction_clinical], ignore_index=True)
            if prediction_clinical is not None else training_clinical.copy()
        )
        if not combined.isna().any().any():
            self.mice_audit_ = pd.DataFrame({
                "column": self.clinical_columns,
                "type": [self.clinical_types[c] for c in self.clinical_columns],
                "method": ["" for _ in self.clinical_columns],
                "n_missing_training": [0 for _ in self.clinical_columns],
                "n_missing_prediction": [0 for _ in self.clinical_columns],
                "ignored_prediction_rows": [0 if prediction is None else len(prediction) for _ in self.clinical_columns],
            })
            training_outputs = [
                training.reset_index(drop=True).copy() for _ in range(self.n_imputations)
            ]
            prediction_outputs = (
                [prediction.reset_index(drop=True).copy() for _ in range(self.n_imputations)]
                if prediction is not None else []
            )
            return training_outputs, prediction_outputs
        types = pd.DataFrame({
            "column": self.clinical_columns,
            "type": [self.clinical_types[c] for c in self.clinical_columns],
        })
        cache_key, cache_signature = self._cache_signature(combined, len(training_clinical))
        self.cache_key_ = cache_key
        cache_path = None
        completed = None
        if self.cache_directory is not None:
            cache_path = self.cache_directory / cache_key
            self.cache_path_ = str(cache_path)
            completed = self._read_cached_mice(cache_path, cache_key)
        if completed is not None:
            return self._merge_completed_outputs(
                training,
                prediction,
                training_clinical,
                completed,
            )
        with tempfile.TemporaryDirectory(prefix="radiomics_mice_") as temporary:
            work = Path(temporary)
            input_path = work / "clinical.csv"
            types_path = work / "types.csv"
            output_path = work / "output"
            combined.to_csv(input_path, index=False)
            types.to_csv(types_path, index=False)
            process = subprocess.run(
                [
                    rscript,
                    str(script),
                    str(input_path),
                    str(types_path),
                    str(output_path),
                    str(len(training_clinical)),
                    str(self.n_imputations),
                    str(self.max_iter),
                    str(self.n_donors),
                    str(self.random_state),
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if process.returncode != 0:
                raise RuntimeError(
                    "R mice failed. "
                    f"stdout={process.stdout[-3000:]}; stderr={process.stderr[-3000:]}"
                )
            audit_path = output_path / "mice_audit.csv"
            events_path = output_path / "logged_events.csv"
            self.mice_audit_ = pd.read_csv(audit_path) if audit_path.is_file() else None
            self.logged_events_ = pd.read_csv(events_path) if events_path.is_file() else None
            completed = [
                pd.read_csv(output_path / f"completed_{index:02d}.csv")
                for index in range(1, self.n_imputations + 1)
            ]
            if cache_path is not None:
                self._write_mice_cache(
                    output_path,
                    cache_path,
                    cache_key,
                    cache_signature,
                )

        return self._merge_completed_outputs(
            training,
            prediction,
            training_clinical,
            completed,
        )

    def _merge_completed_outputs(
        self,
        training: pd.DataFrame,
        prediction: Optional[pd.DataFrame],
        training_clinical: pd.DataFrame,
        completed: Sequence[pd.DataFrame],
    ) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        training_outputs = []
        prediction_outputs = []
        for table in completed:
            training_result = training.reset_index(drop=True).copy()
            training_clinical_completed = table.iloc[:len(training_clinical)].reset_index(drop=True)
            for column in self.clinical_columns:
                training_result[column] = training_clinical_completed[column].to_numpy()
            if training_result.isna().any().any():
                raise RuntimeError("R mice returned residual missing values.")
            training_outputs.append(training_result)
            if prediction is not None:
                prediction_result = prediction.reset_index(drop=True).copy()
                prediction_clinical_completed = table.iloc[len(training_clinical):].reset_index(drop=True)
                for column in self.clinical_columns:
                    prediction_result[column] = prediction_clinical_completed[column].to_numpy()
                if prediction_result.isna().any().any():
                    raise RuntimeError("R mice returned residual missing values.")
                prediction_outputs.append(prediction_result)
        return training_outputs, prediction_outputs

    def fit_transform_pair(
        self,
        training: pd.DataFrame,
        prediction: Optional[pd.DataFrame],
    ) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        """Create paired completed training/prediction datasets in one MICE run."""
        self.feature_columns_ = list(training.columns)
        self._validate(training, fitting=True)
        if prediction is not None:
            if list(prediction.columns) != self.feature_columns_:
                raise ValueError("Prediction schema differs from the fitted imputer schema.")
            self._validate(prediction, fitting=False)
        self.training_reference_ = training.reset_index(drop=True).copy()
        if not self.clinical_columns:
            train_outputs = [self.training_reference_.copy() for _ in range(self.n_imputations)]
            prediction_outputs = (
                [prediction.reset_index(drop=True).copy() for _ in range(self.n_imputations)]
                if prediction is not None else []
            )
            return train_outputs, prediction_outputs
        return self._run_mice(self.training_reference_, prediction)

    def fit_transform(self, frame: pd.DataFrame) -> List[pd.DataFrame]:
        completed, _ = self.fit_transform_pair(frame, None)
        return completed

    def transform(self, frame: pd.DataFrame) -> List[pd.DataFrame]:
        if self.training_reference_ is None:
            raise RuntimeError("The RClinicalMICE object has not been fitted.")
        if list(frame.columns) != self.feature_columns_:
            raise ValueError("Prediction schema differs from the fitted imputer schema.")
        self._validate(frame, fitting=False)
        if not self.clinical_columns:
            return [frame.reset_index(drop=True).copy() for _ in range(self.n_imputations)]
        _, completed = self._run_mice(
            self.training_reference_, frame.reset_index(drop=True)
        )
        return completed


class FittedFeaturePipeline:
    """One completed-data preprocessing/selection/classifier pipeline."""

    def __init__(
        self,
        classifier: BaseEstimator,
        random_state: int,
        use_dl_pca: bool,
        dl_feature_prefix: str,
        dl_pca_components: int,
        use_standardization: bool,
        use_low_variance: bool,
        low_variance_threshold: float,
        use_spearman: bool,
        spearman_threshold: float,
        use_univariate: bool,
        univariate_alpha: float,
        univariate_correction: str,
        use_lasso: bool,
        lasso_cv_folds: int,
        lasso_n_lambdas: int,
        variable_types: Optional[Dict[str, str]] = None,
    ):
        self.classifier = classifier
        self.random_state = random_state
        self.use_dl_pca = use_dl_pca
        self.dl_feature_prefix = dl_feature_prefix
        self.dl_pca_components = dl_pca_components
        self.use_standardization = use_standardization
        self.use_low_variance = use_low_variance
        self.low_variance_threshold = float(low_variance_threshold)
        self.use_spearman = use_spearman
        self.spearman_threshold = spearman_threshold
        self.use_univariate = use_univariate
        self.univariate_alpha = univariate_alpha
        self.univariate_correction = univariate_correction
        self.use_lasso = use_lasso
        self.lasso_cv_folds = lasso_cv_folds
        self.lasso_n_lambdas = lasso_n_lambdas
        self.variable_types = dict(variable_types or {})

        self.input_columns_: List[str] = []
        self.dl_columns_: List[str] = []
        self.non_dl_columns_: List[str] = []
        self.continuous_columns_: List[str] = []
        self.categorical_columns_: List[str] = []
        self.base_transformer_: Optional[ColumnTransformer] = None
        self.variance_features_: List[str] = []
        self.variance_table_: Optional[pd.DataFrame] = None
        self.spearman_priority_table_: Optional[pd.DataFrame] = None
        self.dl_scaler_: Optional[StandardScaler] = None
        self.dl_pca_: Optional[PCA] = None
        self.pc_columns_: List[str] = []
        self.base_output_columns_: List[str] = []
        self.spearman_features_: List[str] = []
        self.univariate_features_: List[str] = []
        self.univariate_table_: Optional[pd.DataFrame] = None
        self.lasso_features_: List[str] = []
        self.selected_features_: List[str] = []
        self.lasso_coefficients_: Optional[pd.DataFrame] = None
        self.lasso_cv_curve_: Optional[pd.DataFrame] = None
        self.lasso_coefficient_path_: Optional[pd.DataFrame] = None
        self.lasso_best_lambda_: Optional[float] = None
        self.lasso_lambda_min_: Optional[float] = None
        self.lasso_objective_: str = "multinomial_deviance"
        self.lasso_penalty_: str = "grouped_multinomial_lasso"
        self.lasso_selection_scope_: str = "single_completed_dataset"
        self.lasso_standardization_: str = "glmnet_internal_standardize_true"
        self.lasso_cv_split_mode_: Optional[str] = None
        self.lasso_cv_fold_id_: Optional[np.ndarray] = None

    def _infer_continuous(self, frame: pd.DataFrame, columns: Sequence[str]) -> List[str]:
        continuous = []
        for column in columns:
            declared = self.variable_types.get(column)
            if declared == "continuous":
                continuous.append(column)
                continue
            if declared == "categorical":
                continue
            series = frame[column]
            observed = series.dropna()
            unique = int(observed.nunique())
            if not pd.api.types.is_numeric_dtype(series) or not len(observed):
                continue
            values = observed.to_numpy(dtype=float)
            integer_like = bool(np.all(np.isclose(values, np.round(values))))
            if not (integer_like and unique <= Config.CATEGORICAL_MAX_LEVELS):
                continuous.append(column)
        return continuous

    def _fit_base_transform(
        self,
        frame: pd.DataFrame,
        spearman_priority_reference: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Fit encoding/scaling and build fold-local Spearman audit data.

        Correlations are computed on the processed training matrix. Missingness
        is taken from the raw training-fold reference so that completed/imputed
        values do not erase that information. No validation or test rows are
        accepted here. Raw variance is deliberately not used to decide which
        correlated feature survives because it depends on feature units and
        scale.
        """
        self.input_columns_ = list(frame.columns)
        priority_reference = (
            frame if spearman_priority_reference is None else spearman_priority_reference
        ).reset_index(drop=True)
        if len(priority_reference) != len(frame):
            raise ValueError(
                "Spearman priority reference must contain the same training-fold rows "
                "as the completed training frame."
            )
        if list(priority_reference.columns) != self.input_columns_:
            raise ValueError(
                "Spearman priority reference schema differs from the training-fold schema."
            )
        self.dl_columns_ = [c for c in frame.columns if self.use_dl_pca and str(c).startswith(self.dl_feature_prefix)]
        self.non_dl_columns_ = [c for c in frame.columns if c not in self.dl_columns_]
        if self.use_dl_pca and not self.dl_columns_:
            raise ValueError(f"DL PCA enabled but no columns start with {self.dl_feature_prefix!r}.")

        self.continuous_columns_ = self._infer_continuous(frame, self.non_dl_columns_)
        self.categorical_columns_ = [
            column for column in self.non_dl_columns_
            if column not in self.continuous_columns_
        ]
        transformed = pd.DataFrame(index=np.arange(len(frame)))
        transformers = []
        if self.continuous_columns_:
            continuous_transformer = StandardScaler() if self.use_standardization else "passthrough"
            transformers.append(("continuous", continuous_transformer, self.continuous_columns_))
        if self.categorical_columns_:
            transformers.append((
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                self.categorical_columns_,
            ))
        if transformers:
            self.base_transformer_ = ColumnTransformer(
                transformers,
                remainder="drop",
                sparse_threshold=0.0,
                verbose_feature_names_out=False,
            )
            values = self.base_transformer_.fit_transform(frame[self.non_dl_columns_])
            names = list(self.base_transformer_.get_feature_names_out())
            transformed = pd.DataFrame(values, columns=names)

        if self.dl_columns_:
            n_components = min(self.dl_pca_components, len(frame), len(self.dl_columns_))
            if n_components != self.dl_pca_components:
                raise ValueError(
                    f"DL PCA components={self.dl_pca_components} exceeds fold limit={n_components}."
                )
            if self.use_standardization:
                self.dl_scaler_ = StandardScaler()
                dl_values = self.dl_scaler_.fit_transform(frame[self.dl_columns_])
            else:
                self.dl_scaler_ = None
                dl_values = frame[self.dl_columns_].to_numpy(dtype=float)
            self.dl_pca_ = PCA(n_components=n_components, svd_solver="full")
            scores = self.dl_pca_.fit_transform(dl_values)
            self.pc_columns_ = [f"DL_PC{i:02d}" for i in range(1, n_components + 1)]
            transformed = pd.concat(
                [transformed.reset_index(drop=True), pd.DataFrame(scores, columns=self.pc_columns_)],
                axis=1,
            )
        self.base_output_columns_ = list(transformed.columns)

        # Build an outcome-independent audit table using only the current
        # training fold. Missingness always comes from the raw pre-imputation
        # training-fold reference. It is used only if the two members of the
        # most-correlated pair have equal mean absolute correlations.
        priority_missingness: Dict[str, float] = {}
        for column in self.continuous_columns_:
            priority_missingness[column] = float(priority_reference[column].isna().mean())

        if self.categorical_columns_ and self.base_transformer_ is not None:
            encoder = self.base_transformer_.named_transformers_["categorical"]
            encoded_names = list(encoder.get_feature_names_out(self.categorical_columns_))
            offset = 0
            for source_column, categories in zip(self.categorical_columns_, encoder.categories_):
                output_count = len(categories)
                source_outputs = encoded_names[offset:offset + output_count]
                offset += output_count
                source_missingness = float(priority_reference[source_column].isna().mean())
                for output_column in source_outputs:
                    priority_missingness[output_column] = source_missingness

        if self.pc_columns_:
            dl_missingness = float(
                priority_reference[self.dl_columns_].isna().mean().mean()
            )
            for column in self.pc_columns_:
                priority_missingness[column] = dl_missingness

        # Defensive fallback for any future transformer output not covered by
        # the explicit mappings above.
        for column in self.base_output_columns_:
            priority_missingness.setdefault(column, 0.0)

        self.spearman_priority_table_ = pd.DataFrame({
            "feature": self.base_output_columns_,
            "priority_missing_rate_raw_training_fold": [
                priority_missingness[column] for column in self.base_output_columns_
            ],
        })
        variance = transformed.var(axis=0, ddof=0).fillna(0.0)
        if self.use_low_variance:
            self.variance_features_ = [
                column for column in transformed.columns
                if float(variance[column]) > self.low_variance_threshold
            ]
        else:
            self.variance_features_ = list(transformed.columns)
        self.variance_table_ = pd.DataFrame({
            "feature": list(transformed.columns),
            "variance": [float(variance[column]) for column in transformed.columns],
            "threshold": self.low_variance_threshold,
            "filter_enabled": self.use_low_variance,
            "selected": [column in self.variance_features_ for column in transformed.columns],
        })
        if not self.variance_features_:
            raise ValueError(
                "No encoded predictor passed the fold-local variance filter; "
                f"threshold={self.low_variance_threshold}."
            )
        return transformed[self.variance_features_]

    def _base_transform_all(self, frame: pd.DataFrame) -> pd.DataFrame:
        if list(frame.columns) != self.input_columns_:
            raise ValueError("Feature pipeline transform schema differs from fitted schema.")
        transformed = pd.DataFrame(index=np.arange(len(frame)))
        if self.base_transformer_ is not None:
            values = self.base_transformer_.transform(frame[self.non_dl_columns_])
            names = list(self.base_transformer_.get_feature_names_out())
            transformed = pd.DataFrame(values, columns=names)
        if self.dl_columns_:
            dl_values = (
                self.dl_scaler_.transform(frame[self.dl_columns_])
                if self.dl_scaler_ is not None
                else frame[self.dl_columns_].to_numpy(dtype=float)
            )
            scores = self.dl_pca_.transform(dl_values)
            transformed = pd.concat(
                [transformed.reset_index(drop=True), pd.DataFrame(scores, columns=self.pc_columns_)],
                axis=1,
            )
        return transformed[self.base_output_columns_]

    def _base_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self._base_transform_all(frame)[self.variance_features_]

    def _fit_spearman(self, frame: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Iteratively remove redundant predictors using training-fold data only.

        The strongest remaining absolute-Spearman pair is considered first.
        The member having the larger mean absolute correlation with all other
        currently active predictors is removed. Exact ties are resolved by
        higher raw training-fold missingness and then feature name. The outcome
        is intentionally unused.
        """
        columns = list(frame.columns)
        if self.spearman_priority_table_ is None:
            raise RuntimeError("Spearman priority statistics were not fitted.")
        priority = self.spearman_priority_table_.set_index("feature")
        if any(column not in priority.index for column in columns):
            raise RuntimeError("Spearman candidate is missing fold-local priority statistics.")

        removed_by: Dict[str, Optional[str]] = {column: None for column in columns}
        decision_mean: Dict[str, Optional[float]] = {column: None for column in columns}
        decision_max: Dict[str, Optional[float]] = {column: None for column in columns}
        removal_step: Dict[str, Optional[int]] = {column: None for column in columns}
        decision_rule: Dict[str, str] = {column: "retained" for column in columns}

        if not self.use_spearman or frame.shape[1] <= 1:
            retained = list(columns)
        else:
            corr = frame.corr(method="spearman").abs().fillna(0.0)
            corr_values = corr.to_numpy(dtype=float, copy=True)
            np.fill_diagonal(corr_values, 0.0)
            active = np.ones(len(columns), dtype=bool)

            # Correlations themselves do not change after a feature is removed.
            # Sorting qualifying pairs once gives the same strongest-pair order
            # as rescanning the full active matrix at every iteration, while
            # avoiding an expensive O(p^3) implementation in nested CV.
            upper_rows, upper_cols = np.triu_indices(len(columns), k=1)
            upper_values = corr_values[upper_rows, upper_cols]
            qualifying = upper_values > self.spearman_threshold
            pair_rows = upper_rows[qualifying]
            pair_cols = upper_cols[qualifying]
            pair_values = upper_values[qualifying]
            name_rank = {
                name: rank for rank, name in enumerate(sorted(str(c) for c in columns))
            }
            row_name_rank = np.fromiter(
                (name_rank[str(columns[index])] for index in pair_rows),
                dtype=np.int64,
                count=len(pair_rows),
            )
            col_name_rank = np.fromiter(
                (name_rank[str(columns[index])] for index in pair_cols),
                dtype=np.int64,
                count=len(pair_cols),
            )
            left_name_rank = np.minimum(row_name_rank, col_name_rank)
            right_name_rank = np.maximum(row_name_rank, col_name_rank)
            pair_order = np.lexsort((
                right_name_rank,
                left_name_rank,
                -pair_values,
            ))

            step = 0
            for pair_index in pair_order:
                row = int(pair_rows[pair_index])
                col = int(pair_cols[pair_index])
                pair_correlation = float(pair_values[pair_index])
                if not (active[row] and active[col]):
                    continue
                active_indices = np.flatnonzero(active)
                denominator = max(len(active_indices) - 1, 1)
                mean_row = float(corr_values[row, active_indices].sum() / denominator)
                mean_col = float(corr_values[col, active_indices].sum() / denominator)
                missing_row = float(
                    priority.loc[columns[row], "priority_missing_rate_raw_training_fold"]
                )
                missing_col = float(
                    priority.loc[columns[col], "priority_missing_rate_raw_training_fold"]
                )

                if not np.isclose(mean_row, mean_col, rtol=1e-12, atol=1e-15):
                    remove, keep = (row, col) if mean_row > mean_col else (col, row)
                    rule = "higher_mean_absolute_correlation"
                elif not np.isclose(missing_row, missing_col, rtol=0.0, atol=1e-15):
                    remove, keep = (row, col) if missing_row > missing_col else (col, row)
                    rule = "higher_raw_training_fold_missingness"
                else:
                    # Preserve the lexicographically smaller name. This final
                    # tie-break is independent of the input column order.
                    remove, keep = (
                        (row, col)
                        if str(columns[row]) > str(columns[col])
                        else (col, row)
                    )
                    rule = "descending_feature_name"

                step += 1
                removed_name = columns[remove]
                kept_name = columns[keep]
                removed_by[removed_name] = kept_name
                decision_mean[removed_name] = mean_row if remove == row else mean_col
                decision_max[removed_name] = pair_correlation
                removal_step[removed_name] = step
                decision_rule[removed_name] = rule
                active[remove] = False

            retained = [column for index, column in enumerate(columns) if active[index]]
            retained_indices = np.flatnonzero(active)
            if len(retained_indices) > 1:
                denominator = len(retained_indices) - 1
                for index in retained_indices:
                    decision_mean[columns[index]] = float(
                        corr_values[index, retained_indices].sum() / denominator
                    )
                    decision_max[columns[index]] = float(
                        corr_values[index, retained_indices].max()
                    )
            elif len(retained_indices) == 1:
                only = columns[int(retained_indices[0])]
                decision_mean[only] = 0.0
                decision_max[only] = 0.0

        retained_set = set(retained)
        # Preserve the encoded schema order downstream.
        self.spearman_features_ = [column for column in columns if column in retained_set]
        self.spearman_priority_table_ = (
            self.spearman_priority_table_
            .assign(
                mean_abs_spearman_at_decision=lambda table: table["feature"].map(decision_mean),
                max_abs_spearman_at_decision=lambda table: table["feature"].map(decision_max),
                removal_step=lambda table: table["feature"].map(removal_step),
                decision_rule=lambda table: table["feature"].map(decision_rule),
                selected=lambda table: table["feature"].isin(retained_set),
                removed_by_feature=lambda table: table["feature"].map(removed_by),
                threshold=float(self.spearman_threshold),
                filter_enabled=bool(self.use_spearman),
            )
            .reset_index(drop=True)
        )
        return frame[self.spearman_features_]

    @staticmethod
    def _univariate_pvalue(values: pd.Series, y: np.ndarray) -> Tuple[str, float]:
        groups = [values.to_numpy()[y == cls] for cls in np.unique(y)]
        if values.nunique(dropna=True) <= 10 and all(np.all(np.isclose(g, np.round(g))) for g in groups):
            table = pd.crosstab(values, y)
            if table.shape[0] < 2 or table.shape[1] < 2:
                return "insufficient", 1.0
            try:
                return "chi_square", float(chi2_contingency(table)[1])
            except Exception:
                return "chi_square_failed", 1.0
        try:
            return "kruskal_wallis", float(kruskal(*groups).pvalue)
        except Exception:
            return "kruskal_failed", 1.0

    def _fit_univariate(self, frame: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        if not self.use_univariate:
            self.univariate_features_ = list(frame.columns)
            return frame
        rows = []
        for column in frame.columns:
            test, pvalue = self._univariate_pvalue(frame[column], y)
            rows.append({"feature": column, "test": test, "p_value": pvalue})
        p_adjusted = adjust_pvalues([row["p_value"] for row in rows], self.univariate_correction)
        for row, adjusted in zip(rows, p_adjusted):
            row["p_adjusted"] = float(adjusted)
            row["selected"] = bool(adjusted < self.univariate_alpha)
        self.univariate_table_ = pd.DataFrame(rows).sort_values("p_adjusted")
        self.univariate_features_ = [row["feature"] for row in rows if row["selected"]]
        if not self.univariate_features_:
            logger.warning("No feature passed univariate screening; retaining the least-adjusted-p feature.")
            self.univariate_features_ = [self.univariate_table_.iloc[0]["feature"]]
        return frame[self.univariate_features_]

    def _fit_lasso(
        self,
        frame: pd.DataFrame,
        y: np.ndarray,
        centers: Optional[Sequence[object]] = None,
    ) -> pd.DataFrame:
        self.lasso_objective_ = "multinomial_deviance"
        self.lasso_penalty_ = "grouped_multinomial_lasso"
        self.lasso_selection_scope_ = "single_completed_dataset"
        self.lasso_standardization_ = "glmnet_internal_standardize_true"
        if not self.use_lasso or frame.shape[1] <= 1:
            self.lasso_features_ = list(frame.columns)
            return frame
        class_counts = Counter(y)
        if min(class_counts.values()) < self.lasso_cv_folds:
            raise ValueError(
                f"LASSO internal CV requires at least {self.lasso_cv_folds} cases per class; "
                f"counts={dict(class_counts)}"
            )
        if centers is None:
            raise ValueError(
                "Grouped multinomial LASSO requires the current training-fold "
                "center labels so lambda CV can use target-center stratification."
            )
        centers_array = np.asarray(centers).astype(str)
        if len(centers_array) != len(y):
            raise ValueError(
                "LASSO center labels and training outcomes have different lengths."
            )
        splits, split_mode = make_target_center_splits(
            y,
            centers_array,
            self.lasso_cv_folds,
            self.random_state,
        )
        fold_id = np.zeros(len(y), dtype=int)
        for index, (_, validation_idx) in enumerate(splits, 1):
            fold_id[validation_idx] = index
        if np.any(fold_id == 0):
            raise RuntimeError("At least one training case was not assigned to a LASSO CV fold.")
        self.lasso_cv_split_mode_ = split_mode
        self.lasso_cv_fold_id_ = fold_id.copy()

        rscript = shutil.which("Rscript")
        script = Path(__file__).with_name("r_glmnet_multinomial.R")
        if not rscript:
            raise RuntimeError(
                "Rscript was not found. Grouped multinomial lambda.1se selection "
                "requires R with the glmnet package."
            )
        if not script.is_file():
            raise FileNotFoundError(f"Grouped-LASSO helper not found: {script}")
        input_table = frame.copy()
        input_table.insert(0, "__foldid__", fold_id)
        input_table.insert(0, "__target__", y)
        with tempfile.TemporaryDirectory(prefix="radiomics_glmnet_") as temporary:
            temporary_path = Path(temporary)
            input_path = temporary_path / "input.csv"
            output_path = temporary_path / "output"
            input_table.to_csv(input_path, index=False)
            process = subprocess.run(
                [
                    rscript,
                    str(script),
                    str(input_path),
                    str(output_path),
                    str(self.random_state),
                    str(self.lasso_n_lambdas),
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if process.returncode != 0:
                raise RuntimeError(
                    "R glmnet grouped multinomial LASSO failed. "
                    f"stdout={process.stdout[-2000:]}; stderr={process.stderr[-2000:]}"
                )
            metadata = pd.read_csv(output_path / "metadata.csv").iloc[0]
            selected_table = pd.read_csv(output_path / "selected_features.csv")
            self.lasso_coefficients_ = pd.read_csv(output_path / "coefficients.csv")
            self.lasso_cv_curve_ = pd.read_csv(output_path / "cv_curve.csv")
            coefficient_path = output_path / "coefficient_path_selected.csv"
            self.lasso_coefficient_path_ = (
                pd.read_csv(coefficient_path) if coefficient_path.is_file() else None
            )

        self.lasso_best_lambda_ = float(metadata["lambda_1se"])
        self.lasso_lambda_min_ = float(metadata["lambda_min"])
        self.lasso_features_ = selected_table["feature"].astype(str).tolist()
        if not self.lasso_features_:
            logger.warning(
                "Grouped multinomial lambda.1se selected no feature; using an explicit "
                "intercept-only placeholder for downstream classifiers."
            )
            self.lasso_features_ = ["__INTERCEPT_ONLY__"]
            return pd.DataFrame({"__INTERCEPT_ONLY__": np.zeros(len(frame))})
        return frame[self.lasso_features_]

    def fit_pre_lasso(
        self,
        frame: pd.DataFrame,
        y: np.ndarray,
        spearman_priority_reference: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Fit every fold-local step before LASSO without fitting a classifier."""
        transformed = self._fit_base_transform(frame, spearman_priority_reference)
        transformed = self._fit_spearman(transformed, y)
        transformed = self._fit_univariate(transformed, y)
        self.selected_features_ = list(transformed.columns)
        return transformed

    def set_joint_mi_lasso_result(
        self,
        selected_features: Sequence[str],
        lambda_min: float,
        lambda_1se: float,
        coefficients: pd.DataFrame,
        cv_curve: pd.DataFrame,
        coefficient_path: Optional[pd.DataFrame],
    ) -> None:
        """Attach one shared MI-LASSO selection to an imputation pipeline."""
        missing = sorted(set(selected_features) - set(self.univariate_features_))
        if missing:
            raise ValueError(
                "Joint MI-LASSO selected predictors absent from this imputation's "
                f"pre-LASSO matrix: {missing}"
            )
        self.lasso_best_lambda_ = float(lambda_1se)
        self.lasso_lambda_min_ = float(lambda_min)
        self.lasso_coefficients_ = coefficients.copy()
        self.lasso_cv_curve_ = cv_curve.copy()
        self.lasso_coefficient_path_ = (
            None if coefficient_path is None else coefficient_path.copy()
        )
        self.lasso_objective_ = "mean_multinomial_deviance_across_imputations"
        self.lasso_penalty_ = "mi_grouped_multinomial_lasso"
        self.lasso_selection_scope_ = "joint_across_imputations_and_classes"
        self.lasso_standardization_ = (
            "within_each_imputation_and_lasso_cv_training_fold"
        )
        if selected_features:
            self.lasso_features_ = list(selected_features)
        else:
            logger.warning(
                "Strict MI-LASSO lambda.1se selected no shared feature; using an "
                "explicit intercept-only placeholder in every imputation."
            )
            self.lasso_features_ = ["__INTERCEPT_ONLY__"]
        self.selected_features_ = list(self.lasso_features_)

    def fit(
        self,
        frame: pd.DataFrame,
        y: np.ndarray,
        spearman_priority_reference: Optional[pd.DataFrame] = None,
        lasso_centers: Optional[Sequence[object]] = None,
    ):
        transformed = self.fit_pre_lasso(frame, y, spearman_priority_reference)
        transformed = self._fit_lasso(transformed, y, lasso_centers)
        self.selected_features_ = list(transformed.columns)
        self.classifier.fit(transformed, y)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_stages(frame)["05_lasso"]

    def transform_stages(self, frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Return every fitted preprocessing/selection stage without refitting."""
        encoded = self._base_transform_all(frame)
        low_variance = encoded[self.variance_features_]
        spearman = low_variance[self.spearman_features_]
        univariate = spearman[self.univariate_features_]
        if self.lasso_features_ == ["__INTERCEPT_ONLY__"]:
            lasso = pd.DataFrame({"__INTERCEPT_ONLY__": np.zeros(len(univariate))})
        else:
            lasso = univariate[self.lasso_features_]
        return {
            "01_encoded_standardized": encoded.reset_index(drop=True),
            "02_low_variance": low_variance.reset_index(drop=True),
            "03_spearman": spearman.reset_index(drop=True),
            "04_univariate": univariate.reset_index(drop=True),
            "05_lasso": lasso.reset_index(drop=True),
        }

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self.transform(frame))




def _calibration_intercept_slope(y_binary: np.ndarray, probability: np.ndarray) -> Tuple[float, float]:
    """Fit a two-parameter logistic recalibration model with stable IRLS."""
    y_binary = np.asarray(y_binary, dtype=float)
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y_binary)) < 2:
        return np.nan, np.nan
    logit = np.log(probability / (1.0 - probability))
    design = np.column_stack([np.ones(len(logit)), logit])
    beta = np.array([0.0, 1.0])
    for _ in range(100):
        fitted = expit(np.clip(design @ beta, -30, 30))
        weights = np.maximum(fitted * (1.0 - fitted), 1e-8)
        hessian = design.T @ (weights[:, None] * design)
        hessian += np.eye(2) * 1e-8
        score = design.T @ (y_binary - fitted)
        try:
            step = np.linalg.solve(hessian, score)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 100:
        return np.nan, np.nan
    return float(beta[0]), float(beta[1])


def multiclass_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> Dict[str, float]:
    """Discrimination, overall accuracy, proper scores, and calibration."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    classes = np.asarray(classes)
    if probabilities.shape != (len(y_true), len(classes)):
        raise ValueError("Probability matrix shape does not match y/classes.")
    if np.any(~np.isfinite(probabilities)):
        raise ValueError("Probability matrix contains non-finite values.")
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predicted = classes[np.argmax(probabilities, axis=1)]
    y_binary = np.column_stack([(y_true == cls).astype(float) for cls in classes])
    auc_macro = roc_auc_score(
        y_true, probabilities, labels=classes, multi_class="ovr", average="macro"
    )
    overall_accuracy = float(accuracy_score(y_true, predicted))
    metrics: Dict[str, float] = {
        "accuracy": overall_accuracy,
        "overall_accuracy": overall_accuracy,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_precision": float(precision_score(y_true, predicted, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predicted, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "macro_auc_ovr": float(auc_macro),
        "macro_average_precision_ovr": float(
            average_precision_score(y_binary, probabilities, average="macro")
        ),
        "log_loss": float(log_loss(y_true, probabilities, labels=classes)),
        "multiclass_brier_score": float(
            np.mean(np.sum((probabilities - y_binary) ** 2, axis=1))
        ),
    }
    per_class_accuracy = []
    per_class_sensitivity = []
    per_class_specificity = []
    per_class_ppv = []
    per_class_npv = []
    per_class_f1 = []
    for class_index, cls in enumerate(classes):
        truth = y_true == cls
        call = predicted == cls
        tp = np.sum(truth & call)
        tn = np.sum(~truth & ~call)
        fp = np.sum(~truth & call)
        fn = np.sum(truth & ~call)
        sensitivity = float(tp / (tp + fn)) if tp + fn else np.nan
        specificity = float(tn / (tn + fp)) if tn + fp else np.nan
        ppv = float(tp / (tp + fp)) if tp + fp else np.nan
        npv = float(tn / (tn + fn)) if tn + fn else np.nan
        f1 = float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else np.nan
        ovr_accuracy = float((tp + tn) / (tp + tn + fp + fn))
        per_class_accuracy.append(ovr_accuracy)
        per_class_sensitivity.append(sensitivity)
        per_class_specificity.append(specificity)
        per_class_ppv.append(ppv)
        per_class_npv.append(npv)
        per_class_f1.append(f1)
        intercept, slope = _calibration_intercept_slope(
            truth.astype(int), probabilities[:, class_index]
        )
        prefix = f"class_{cls}"
        metrics[f"{prefix}_auc_ovr"] = float(
            roc_auc_score(truth.astype(int), probabilities[:, class_index])
        )
        metrics[f"{prefix}_average_precision"] = float(
            average_precision_score(truth.astype(int), probabilities[:, class_index])
        )
        metrics[f"{prefix}_tp"] = float(tp)
        metrics[f"{prefix}_tn"] = float(tn)
        metrics[f"{prefix}_fp"] = float(fp)
        metrics[f"{prefix}_fn"] = float(fn)
        metrics[f"{prefix}_prevalence"] = float(np.mean(truth))
        metrics[f"{prefix}_accuracy_ovr"] = ovr_accuracy
        metrics[f"{prefix}_sensitivity_ovr"] = sensitivity
        metrics[f"{prefix}_recall_ovr"] = sensitivity
        metrics[f"{prefix}_specificity_ovr"] = specificity
        metrics[f"{prefix}_ppv_ovr"] = ppv
        metrics[f"{prefix}_precision_ovr"] = ppv
        metrics[f"{prefix}_npv_ovr"] = npv
        metrics[f"{prefix}_f1_ovr"] = f1
        metrics[f"{prefix}_sensitivity_argmax"] = sensitivity
        metrics[f"{prefix}_specificity_argmax"] = specificity
        metrics[f"{prefix}_calibration_intercept"] = intercept
        metrics[f"{prefix}_calibration_slope"] = slope
    metrics.update({
        "macro_accuracy_ovr": float(np.nanmean(per_class_accuracy)),
        "macro_sensitivity_ovr": float(np.nanmean(per_class_sensitivity)),
        "macro_specificity_ovr": float(np.nanmean(per_class_specificity)),
        "macro_ppv_ovr": float(np.nanmean(per_class_ppv)),
        "macro_npv_ovr": float(np.nanmean(per_class_npv)),
        "macro_f1_ovr": float(np.nanmean(per_class_f1)),
    })
    return metrics


def _stratified_bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pieces = []
    for cls in np.unique(y):
        index = np.flatnonzero(y == cls)
        pieces.append(rng.choice(index, size=len(index), replace=True))
    combined = np.concatenate(pieces)
    rng.shuffle(combined)
    return combined


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    n_bootstrap: int,
    random_state: int,
    alpha: float = 0.05,
) -> pd.DataFrame:
    point = multiclass_metrics(y_true, probabilities, classes)
    rng = np.random.default_rng(random_state)
    samples: Dict[str, List[float]] = {key: [] for key in point}
    for _ in range(int(n_bootstrap)):
        index = _stratified_bootstrap_indices(np.asarray(y_true), rng)
        boot = multiclass_metrics(
            np.asarray(y_true)[index], np.asarray(probabilities)[index], classes
        )
        for metric, value in boot.items():
            if np.isfinite(value):
                samples[metric].append(value)
    rows = []
    for metric, estimate in point.items():
        values = np.asarray(samples[metric], dtype=float)
        rows.append({
            "metric": metric,
            "estimate": estimate,
            "bootstrap_std_error": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "ci_lower": float(np.quantile(values, alpha / 2)) if len(values) else np.nan,
            "ci_upper": float(np.quantile(values, 1 - alpha / 2)) if len(values) else np.nan,
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_method": "patient-level class-stratified percentile; predictions fixed",
        })
    return pd.DataFrame(rows)


def calibration_curve_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    rows = []
    for class_index, cls in enumerate(classes):
        part = pd.DataFrame({
            "observed": (np.asarray(y_true) == cls).astype(float),
            "predicted": np.asarray(probabilities)[:, class_index],
        })
        quantiles = min(int(n_bins), int(part["predicted"].nunique()))
        if quantiles < 2:
            groups = pd.Series(np.zeros(len(part), dtype=int), index=part.index)
        else:
            groups = pd.qcut(part["predicted"], q=quantiles, labels=False, duplicates="drop")
        part["bin"] = groups
        for bin_id, group in part.groupby("bin", sort=True, dropna=False):
            rows.append({
                "class": int(cls),
                "bin": int(bin_id) + 1,
                "n": int(len(group)),
                "mean_predicted": float(group["predicted"].mean()),
                "observed_proportion": float(group["observed"].mean()),
            })
    return pd.DataFrame(rows)


def decision_curve_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> pd.DataFrame:
    thresholds = np.arange(threshold_min, threshold_max + threshold_step / 2, threshold_step)
    rows = []
    n = len(y_true)
    for class_index, cls in enumerate(classes):
        observed = np.asarray(y_true) == cls
        prevalence = float(np.mean(observed))
        for threshold in thresholds:
            called = np.asarray(probabilities)[:, class_index] >= threshold
            tp = float(np.sum(called & observed))
            fp = float(np.sum(called & ~observed))
            odds = threshold / (1.0 - threshold)
            rows.append({
                "class": int(cls),
                "threshold": float(threshold),
                "model_net_benefit": tp / n - fp / n * odds,
                "treat_all_net_benefit": prevalence - (1.0 - prevalence) * odds,
                "treat_none_net_benefit": 0.0,
            })
    return pd.DataFrame(rows)


def confusion_matrix_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> pd.DataFrame:
    predicted = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    matrix = confusion_matrix(y_true, predicted, labels=classes)
    rows = []
    for i, true_class in enumerate(classes):
        for j, predicted_class in enumerate(classes):
            rows.append({
                "true_class": int(true_class),
                "predicted_class": int(predicted_class),
                "n": int(matrix[i, j]),
            })
    return pd.DataFrame(rows)


def rubin_pool_estimates(
    estimates: Sequence[float],
    within_variances: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Rubin pooling for compatible scalar parameter estimates, not metrics."""
    q = np.asarray(estimates, dtype=float)
    u = np.asarray(within_variances, dtype=float)
    if len(q) < 2 or len(q) != len(u) or np.any(u < 0):
        raise ValueError("Rubin pooling requires matched estimates/variances from >=2 imputations.")
    m = len(q)
    qbar = float(np.mean(q))
    ubar = float(np.mean(u))
    between = float(np.var(q, ddof=1))
    total = ubar + (1.0 + 1.0 / m) * between
    if between <= 0:
        degrees_freedom = np.inf
    else:
        degrees_freedom = (m - 1) * (1 + ubar / ((1 + 1 / m) * between)) ** 2
    critical = (
        float(stats.norm.ppf(1 - alpha / 2))
        if not np.isfinite(degrees_freedom)
        else float(stats.t.ppf(1 - alpha / 2, degrees_freedom))
    )
    standard_error = float(np.sqrt(total))
    return {
        "estimate": qbar,
        "within_variance": ubar,
        "between_variance": between,
        "total_variance": total,
        "standard_error": standard_error,
        "degrees_freedom": float(degrees_freedom),
        "ci_lower": qbar - critical * standard_error,
        "ci_upper": qbar + critical * standard_error,
        "m": int(m),
    }
