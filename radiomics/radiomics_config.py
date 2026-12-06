#!/usr/bin/env python3
"""Locked configuration for the three-class radiomics workflow."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from datetime import datetime
from multiprocessing import cpu_count

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


class Config:
    RANDOM_STATE = 42
    N_SPLITS = 5
    INNER_CV_FOLDS = 5
    LASSO_CV_FOLDS = 5
    ANALYSIS_MODE = "radiomics"

    USE_IMPUTATION = False
    N_IMPUTATIONS = 5
    MAX_ITER = 10
    PMM_N_DONORS = 5
    # Full, prespecified clinical set used by MICE.  This can be broader than
    # the variables passed to a particular downstream prediction model.
    CLINICAL_COLUMNS = None
    # Optional clinical subset used by the prediction model after MICE.  When
    # unset, all declared clinical columns remain analysis predictors.
    CLINICAL_ANALYSIS_COLUMNS = None
    # Content-addressed, fold-specific MICE cache.  Different modality/model
    # runs can point to the same directory and reuse byte-identical completed
    # clinical datasets without fitting on validation/test rows.
    IMPUTATION_CACHE_DIR = None
    VARIABLE_TYPES = {}

    USE_STANDARDIZATION = True
    USE_LOW_VARIANCE = True
    LOW_VARIANCE_THRESHOLD = 0.0
    SPEARMAN_THRESHOLD = 0.90
    UNIVARIATE_ALPHA = 0.05
    UNIVARIATE_CORRECTION = "fdr_bh"
    USE_SPEARMAN = True
    USE_UNIVARIATE = True
    USE_LASSO = True
    LASSO_N_LAMBDAS = 50
    # Used only when multiple imputation produces at least two completed
    # datasets. The non-imputed radiomics path continues to use R/glmnet.
    MI_LASSO_MAX_ITER = 1000
    MI_LASSO_TOLERANCE = 1e-6
    STAGE_DATA_LEVEL = "full"

    CATEGORICAL_MAX_LEVELS = 10
    USE_CENTER_STRATIFY = True
    CENTER_COL = "center"
    USE_DL_PCA = False
    DL_FEATURE_PREFIX = "DL_"
    DL_PCA_COMPONENTS = 16

    N_BOOTSTRAP = 1000
    BOOTSTRAP_ALPHA = 0.05
    CALIBRATION_BINS = 10
    DCA_THRESHOLD_MIN = 0.05
    DCA_THRESHOLD_MAX = 0.95
    DCA_THRESHOLD_STEP = 0.01
    EXCEL_MAX_CELLS = 2_000_000
    N_JOBS = max(1, min(cpu_count() - 1, 6))

    MODEL_SELECTION_PRIORITY = [
        "RidgeLogistic",
        "ElasticNetLogistic",
        "LinearSVM",
        "GaussianNB",
        "RBFSVM",
        "RandomForest",
    ]
    # Model families within this absolute mean macro-AUC distance from the
    # best inner-CV result are treated as tied.  Prefer the candidate with
    # lower multinomial log loss, then the prespecified stable priority.
    MODEL_SELECTION_AUC_TOLERANCE = 0.01
    # Small-sample grids.  For logistic regression and SVM, C is the inverse
    # regularization strength: smaller values apply stronger regularization.
    # Deliberately exclude weakly regularized C=10/100 candidates for this
    # approximately 200-patient, three-class workflow.
    MODELS = {
        "RidgeLogistic": {
            "model": LogisticRegression,
            "base_params": {
                "penalty": "l2", "solver": "lbfgs", "max_iter": 5000,
                "class_weight": "balanced", "tol": 1e-4,
            },
            "params": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
        },
        "ElasticNetLogistic": {
            "model": LogisticRegression,
            "base_params": {
                "penalty": "elasticnet", "solver": "saga", "max_iter": 10000,
                "class_weight": "balanced", "tol": 1e-4,
            },
            # Keep C strongly regularized for n~=200, but sample the middle of
            # the L1/L2 mixing path instead of forcing a choice between only
            # two relatively distant ratios.
            "params": {
                "C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                "l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90],
            },
        },
        "LinearSVM": {
            "model": SVC,
            "base_params": {
                "kernel": "linear", "probability": True, "class_weight": "balanced",
            },
            "params": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
        },
        "RBFSVM": {
            "model": SVC,
            "base_params": {
                "kernel": "rbf", "probability": True, "class_weight": "balanced",
            },
            # Features are standardized and LASSO can leave a different
            # number of columns in each fold.  gamma='scale' therefore gives
            # one fold-adaptive candidate, while 0.01/0.03 remain conservative
            # fixed alternatives.  Larger gamma/C combinations are omitted
            # to limit nonlinear overfit in this small cohort.
            "params": {
                "C": [0.1, 0.3, 1.0, 3.0],
                "gamma": ["scale", 0.01, 0.03],
            },
        },
        "RandomForest": {
            "model": RandomForestClassifier,
            "base_params": {
                "n_estimators": 300,
                "class_weight": "balanced_subsample",
                "max_features": "sqrt",
                "min_samples_split": 20,
                "bootstrap": True,
                "n_jobs": 1,
            },
            "params": {
                "max_depth": [2, 3],
                "min_samples_leaf": [10, 15],
                "max_samples": [0.60, 0.75],
            },
        },
        "GaussianNB": {
            "model": GaussianNB,
            # GaussianNB has no class_weight argument.  Equal class priors are
            # the probabilistic analogue of class balancing for this model and
            # prevent the majority class prevalence from becoming its prior.
            "base_params": {"priors": [1.0 / 3.0] * 3},
            "params": {"var_smoothing": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]},
        },
    }

    OUTPUT_DIRS = {
        "base": "outputs",
        "logs": "outputs/logs",
        "data_processed": "outputs/data_processed",
        "data_splits": "outputs/data_processed/splits",
        "data_stages": "outputs/data_processed/stages",
        "imputation": "outputs/imputation",
        "feature_selection": "outputs/feature_selection",
        "models": "outputs/models",
        "model_details": "outputs/models/details",
        "metrics": "outputs/metrics",
        "predictions": "outputs/predictions",
        "parameters": "outputs/parameters",
    }


def setup_logger() -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
        )
    return logging.getLogger("radiomics_nested")


logger = setup_logger()


def reconfigure_logging() -> logging.Logger:
    root = logging.getLogger()
    for handler in list(root.handlers):
        handler.flush()
        handler.close()
        root.removeHandler(handler)
    os.makedirs(Config.OUTPUT_DIRS["logs"], exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(Config.OUTPUT_DIRS["logs"], f"pipeline_{stamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return logging.getLogger("radiomics_nested")


def save_excel(frame: pd.DataFrame, path: str, sheet_name: str = "Sheet1", index: bool = False) -> None:
    """Save a table, falling back to CSV when Excel limits would be exceeded."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        rows, columns = frame.shape
        if rows > 1_048_576 or columns > 16_384 or rows * columns > Config.EXCEL_MAX_CELLS:
            csv_path = os.path.splitext(path)[0] + ".csv"
            frame.to_csv(csv_path, index=index)
            logger.info("Saved %s", csv_path)
            return
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            frame.to_excel(writer, sheet_name=sheet_name, index=index)
        logger.info("Saved %s", path)
    except Exception as exc:
        logger.error("Failed to save %s: %s", path, exc)
        logger.error(traceback.format_exc())
        raise
