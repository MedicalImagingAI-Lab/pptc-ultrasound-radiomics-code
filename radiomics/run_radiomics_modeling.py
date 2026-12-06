#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np


def set_output_dir(Config, output_dir: str) -> None:
    output_dir = os.path.abspath(output_dir)
    Config.OUTPUT_DIRS.update({
        'base': output_dir,
        'logs': os.path.join(output_dir, 'logs'),
        'data_processed': os.path.join(output_dir, 'data_processed'),
        'data_splits': os.path.join(output_dir, 'data_processed', 'splits'),
        'data_stages': os.path.join(output_dir, 'data_processed', 'stages'),
        'imputation': os.path.join(output_dir, 'imputation'),
        'feature_selection': os.path.join(output_dir, 'feature_selection'),
        'models': os.path.join(output_dir, 'models'),
        'model_details': os.path.join(output_dir, 'models', 'details'),
        'metrics': os.path.join(output_dir, 'metrics'),
        'predictions': os.path.join(output_dir, 'predictions'),
        'cv_val_pred': os.path.join(output_dir, 'predictions', 'cv_val'),
        'parameters': os.path.join(output_dir, 'parameters'),
    })
    for path in Config.OUTPUT_DIRS.values():
        os.makedirs(path, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the radiomics model training and evaluation pipeline.')
    parser.add_argument('--train', required=True, help='Development-cohort Excel file.')
    parser.add_argument('--test', required=True, help='Untouched independent-test Excel file with the same named columns.')
    parser.add_argument('--external', '--test2', dest='external', default=None, help='Optional second untouched test/external-validation Excel file.')
    parser.add_argument('--output-dir', default='outputs', help='Directory for generated models, metrics, and intermediate tables.')
    parser.add_argument('--seed', type=int, default=42, help='Master seed recorded in the seed ledger.')
    parser.add_argument('--id-col', default=None, help='ID column; omit for strict name-based automatic detection.')
    parser.add_argument('--target-col', default=None, help='Three-class target column; omit for strict name-based automatic detection.')
    parser.add_argument('--n-splits', type=int, default=5, help='Outer stratified cross-validation folds; strict protocol requires 5.')
    parser.add_argument('--inner-cv-folds', '--lasso-cv-folds', dest='inner_cv_folds', type=int, default=5, help='Inner model-selection folds; strict protocol requires 5. LASSO internal CV is also fixed to 5.')
    parser.add_argument('--n-bootstrap', type=int, default=1000, help='Bootstrap iterations for confidence intervals.')
    parser.add_argument('--n-jobs', type=int, default=None, help='Parallel jobs used where supported.')
    parser.add_argument('--models', default=None, help='Comma-separated model names to run; default runs every model in Config.MODELS.')
    parser.add_argument('--model-selection-auc-tolerance', type=float, default=0.01, help='Treat model families within this absolute nested outer-fold mean macro-AUC distance from the best as tied; select among them by lower outer-fold log loss and stable priority.')
    parser.add_argument('--center-col', default=None, help='Center column; omit for strict name-based automatic detection.')
    parser.add_argument('--categorical-columns', default=None, help='Optional comma-separated overrides for categorical predictors.')
    parser.add_argument('--continuous-columns', default=None, help='Optional comma-separated overrides for continuous predictors.')
    parser.add_argument('--disable-feature-selection', action='store_true', help='Keep all finalized input variables; disable Spearman, univariate screening, and LASSO.')
    parser.add_argument('--disable-standardization', action='store_true', help='Disable fold-local continuous-feature standardization.')
    parser.add_argument('--disable-low-variance', action='store_true', help='Disable the fold-local variance filter.')
    parser.add_argument('--low-variance-threshold', type=float, default=0.0, help='Variance threshold applied after encoding/optional scaling; default removes constants only.')
    parser.add_argument('--disable-spearman', action='store_true', help='Disable fold-local Spearman redundancy filtering.')
    parser.add_argument('--disable-univariate', action='store_true', help='Disable fold-local univariate screening.')
    parser.add_argument('--disable-lasso', action='store_true', help='Disable fold-local LASSO selection.')
    parser.add_argument('--univariate-alpha', type=float, default=0.05, help='Adjusted-p threshold for univariate screening.')
    parser.add_argument('--univariate-correction', choices=['none', 'fdr_bh', 'holm', 'bonferroni'], default='fdr_bh', help='Multiplicity correction applied within each fold.')
    parser.add_argument('--dca-threshold-min', type=float, default=0.05)
    parser.add_argument('--dca-threshold-max', type=float, default=0.95)
    parser.add_argument('--dca-threshold-step', type=float, default=0.01)
    parser.add_argument('--stage-data-level', choices=['none', 'refit', 'full'], default='full', help='Saved preprocessing matrices: none, refit stages only, or every inner/refit stage.')
    parser.set_defaults(
        analysis_mode='radiomics', use_imputation=False, pmm_imputations=5,
        pmm_iterations=10, pmm_donors=5, clinical_columns=None,
        clinical_columns_file=None, clinical_analysis_columns=None,
        clinical_analysis_columns_file=None, imputation_cache_dir=None,
        use_dl_features=False, dl_train_features=None, dl_test_features=None,
        dl_external_features=None, dl_feature_prefix='DL_', dl_pca_components=16,
    )
    return parser.parse_args()


def _resolve_column_list(inline_value, file_value):
    values = []
    if inline_value:
        values.extend(x.strip() for x in inline_value.split(',') if x.strip())
    if file_value:
        path = Path(file_value)
        if not path.is_file():
            raise FileNotFoundError(f'Column-list file not found: {path}')
        values.extend(x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip())
    return list(dict.fromkeys(values)) or None


def resolve_clinical_columns(args: argparse.Namespace):
    return _resolve_column_list(args.clinical_columns, args.clinical_columns_file)


def apply_runtime_config(Config, args: argparse.Namespace) -> None:
    set_output_dir(Config, args.output_dir)
    Config.RANDOM_STATE = int(args.seed)
    Config.ANALYSIS_MODE = args.analysis_mode
    Config.N_SPLITS = args.n_splits
    Config.INNER_CV_FOLDS = args.inner_cv_folds
    Config.LASSO_CV_FOLDS = args.inner_cv_folds
    Config.N_BOOTSTRAP = args.n_bootstrap
    Config.MODEL_SELECTION_AUC_TOLERANCE = float(args.model_selection_auc_tolerance)
    Config.DCA_THRESHOLD_MIN = args.dca_threshold_min
    Config.DCA_THRESHOLD_MAX = args.dca_threshold_max
    Config.DCA_THRESHOLD_STEP = args.dca_threshold_step
    Config.USE_IMPUTATION = bool(args.use_imputation)
    Config.N_IMPUTATIONS = args.pmm_imputations
    Config.MAX_ITER = args.pmm_iterations
    Config.PMM_N_DONORS = args.pmm_donors
    Config.CLINICAL_COLUMNS = resolve_clinical_columns(args)
    Config.CLINICAL_ANALYSIS_COLUMNS = _resolve_column_list(
        args.clinical_analysis_columns,
        args.clinical_analysis_columns_file,
    )
    Config.IMPUTATION_CACHE_DIR = os.path.abspath(
        args.imputation_cache_dir
        or os.path.join(Config.OUTPUT_DIRS['imputation'], 'shared_cache')
    )
    Config.USE_CENTER_STRATIFY = True
    if args.center_col:
        Config.CENTER_COL = args.center_col
    Config.DL_FEATURE_PREFIX = args.dl_feature_prefix
    Config.DL_PCA_COMPONENTS = args.dl_pca_components
    Config.USE_DL_PCA = bool(args.use_dl_features or args.dl_train_features or args.dl_test_features)
    if Config.USE_DL_PCA:
        if not (args.dl_train_features and args.dl_test_features):
            raise ValueError('--dl-train-features and --dl-test-features must be provided together.')
    Config.USE_SPEARMAN = not (args.disable_feature_selection or args.disable_spearman)
    Config.USE_STANDARDIZATION = not args.disable_standardization
    Config.USE_LOW_VARIANCE = not args.disable_low_variance
    Config.LOW_VARIANCE_THRESHOLD = float(args.low_variance_threshold)
    Config.USE_UNIVARIATE = not (args.disable_feature_selection or args.disable_univariate)
    Config.USE_LASSO = not (args.disable_feature_selection or args.disable_lasso)
    Config.UNIVARIATE_ALPHA = args.univariate_alpha
    Config.UNIVARIATE_CORRECTION = args.univariate_correction
    Config.STAGE_DATA_LEVEL = args.stage_data_level
    if args.models:
        requested = [x.strip() for x in args.models.split(',') if x.strip()]
        unknown = [name for name in requested if name not in Config.MODELS]
        if unknown:
            raise ValueError(f'Unknown model names: {unknown}. Available: {list(Config.MODELS)}')
        Config.MODELS = {name: Config.MODELS[name] for name in requested}
    if args.n_jobs is not None:
        Config.N_JOBS = args.n_jobs


def merge_base_and_dl(
    base_path: str,
    dl_path: str,
    output_path: str,
    prefix: str,
    id_column: str = None,
    target_column: str = None,
    center_column: str = None,
) -> str:
    """Append raw DL embeddings by ID while preserving base-table row/column order."""
    from radiomics_schema import ROLE_CANDIDATES, normalize_column_name, resolve_schema

    base = pd.read_excel(base_path)
    deep = pd.read_excel(dl_path)
    if base.shape[1] < 3 or deep.shape[1] < 2:
        raise ValueError('Base or deep-feature input has an invalid schema.')
    schema = resolve_schema(
        base,
        id_column=id_column,
        target_column=target_column,
        center_column=center_column,
        require_center=True,
    )
    base_id, base_label = schema.id_column, schema.target_column
    if base_id in deep.columns:
        deep_id = base_id
    else:
        candidates = {normalize_column_name(value) for value in ROLE_CANDIDATES['id']}
        matches = [
            column for column in deep.columns
            if normalize_column_name(column) in candidates
        ]
        if len(matches) != 1:
            raise ValueError(
                f'Cannot resolve one ID column in deep-feature input; candidates={matches}.'
            )
        deep_id = matches[0]
    if base[base_id].duplicated().any() or deep[deep_id].duplicated().any():
        raise ValueError('Duplicate IDs detected in base or deep-feature input.')
    base_keys = base[base_id].astype(str)
    deep_keys = deep[deep_id].astype(str)
    if set(base_keys) != set(deep_keys):
        missing_deep = sorted(set(base_keys) - set(deep_keys))
        extra_deep = sorted(set(deep_keys) - set(base_keys))
        raise ValueError(f'ID mismatch: missing deep IDs={missing_deep[:5]}, extra deep IDs={extra_deep[:5]}')
    dl_columns = [c for c in deep.columns if str(c).startswith(prefix)]
    if not dl_columns:
        excluded = {deep_id, 'Label', 'label', 'target', base_label}
        candidate_columns = [c for c in deep.columns if c not in excluded]
        if not candidate_columns:
            raise ValueError(f'No raw deep-feature columns found with prefix {prefix!r}.')
        rename_map = {c: f'{prefix}{i:04d}' for i, c in enumerate(candidate_columns, 1)}
        deep = deep.rename(columns=rename_map)
        dl_columns = list(rename_map.values())
    overlap = sorted(set(base.drop(columns=[base_label]).columns).intersection(dl_columns))
    if overlap:
        raise ValueError(f'Deep-feature names overlap base columns: {overlap[:5]}')
    deep_indexed = deep.assign(__merge_id__=deep_keys.values).set_index('__merge_id__')
    aligned_deep = deep_indexed.loc[base_keys, dl_columns].reset_index(drop=True)
    if aligned_deep.isnull().any().any():
        raise ValueError('Raw deep-feature table contains missing values.')
    for candidate_label in ('Label', 'label', 'target', base_label):
        if candidate_label in deep.columns and candidate_label != deep_id:
            aligned_labels = deep_indexed.loc[base_keys, candidate_label].to_numpy()
            if not (aligned_labels == base[base_label].to_numpy()).all():
                raise ValueError(f'Label mismatch between base and deep-feature input ({candidate_label}).')
            break
    merged = pd.concat(
        [base.drop(columns=[base_label]).reset_index(drop=True), aligned_deep, base[[base_label]].reset_index(drop=True)],
        axis=1,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    merged.to_excel(output_path, index=False)
    return os.path.abspath(output_path)


def prepare_runtime_inputs(args: argparse.Namespace, Config):
    if not Config.USE_DL_PCA:
        return args.train, args.test, args.external
    input_dir = Config.OUTPUT_DIRS['data_processed']
    train_path = merge_base_and_dl(
        args.train,
        args.dl_train_features,
        os.path.join(input_dir, 'merged_train_input.xlsx'),
        Config.DL_FEATURE_PREFIX,
        args.id_col,
        args.target_col,
        args.center_col,
    )
    test_path = merge_base_and_dl(
        args.test,
        args.dl_test_features,
        os.path.join(input_dir, 'merged_test_input.xlsx'),
        Config.DL_FEATURE_PREFIX,
        args.id_col,
        args.target_col,
        args.center_col,
    )
    train_columns = pd.read_excel(train_path, nrows=0).columns.tolist()
    test_columns = pd.read_excel(test_path, nrows=0).columns.tolist()
    if train_columns != test_columns:
        raise ValueError('Merged training and test inputs do not have identical columns.')
    external_path = None
    if args.external:
        if not args.dl_external_features:
            raise ValueError('--dl-external-features is required when --external and DL features are used.')
        external_path = merge_base_and_dl(
            args.external,
            args.dl_external_features,
            os.path.join(input_dir, 'merged_external_input.xlsx'),
            Config.DL_FEATURE_PREFIX,
            args.id_col,
            args.target_col,
            args.center_col,
        )
        external_columns = pd.read_excel(external_path, nrows=0).columns.tolist()
        if train_columns != external_columns:
            raise ValueError('Merged training and external inputs do not have identical columns.')
    return train_path, test_path, external_path


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_dir).resolve()
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(
            f'Output directory is not empty: {output_path}. Use a new directory to avoid stale-file mixing.'
        )
    if not (0 < args.dca_threshold_min < args.dca_threshold_max < 1):
        raise ValueError('DCA thresholds must satisfy 0 < min < max < 1.')
    if args.dca_threshold_step <= 0 or args.n_bootstrap < 1:
        raise ValueError('DCA step and bootstrap iterations must be positive.')
    if args.low_variance_threshold < 0:
        raise ValueError('Low-variance threshold must be non-negative.')
    if not (0.0 <= args.model_selection_auc_tolerance <= 1.0):
        raise ValueError('Model-selection AUC tolerance must be between 0 and 1.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    from radiomics_config import Config, logger, reconfigure_logging
    from radiomics_sequential_nested import run_sequential_nested_workflow

    rscript = shutil.which('Rscript')
    if not rscript:
        raise RuntimeError('Rscript was not found; install R and glmnet.')
    dependency_check = subprocess.run(
        [rscript, '-e', "stopifnot(requireNamespace('glmnet',quietly=TRUE))"],
        check=False,
        capture_output=True,
        text=True,
    )
    if dependency_check.returncode != 0:
        raise RuntimeError('The R package glmnet is unavailable.')

    apply_runtime_config(Config, args)
    reconfigure_logging()
    with (Path(Config.OUTPUT_DIRS['parameters']) / 'command_arguments.json').open('w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    train_path, test_path, external_path = prepare_runtime_inputs(args, Config)
    start = time.time()
    logger.info('=' * 80)
    logger.info('Radiomics modeling pipeline')
    logger.info(f'Start time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info(f'Training data: {train_path}')
    logger.info(f'Test data: {test_path}')
    if external_path:
        logger.info(f'External validation data: {external_path}')
    logger.info(f'Output directory: {os.path.abspath(args.output_dir)}')
    logger.info(f'Analysis mode: {Config.ANALYSIS_MODE}')
    lasso_method = (
        'strict joint MI-LASSO across imputations and classes'
        if Config.USE_IMPUTATION and Config.N_IMPUTATIONS >= 2
        else 'R glmnet grouped multinomial LASSO'
    )
    logger.info(
        f'Sequential nested CV: outer={Config.N_SPLITS}; '
        f'inner={Config.INNER_CV_FOLDS}; LASSO internal={Config.LASSO_CV_FOLDS}; '
        f'LASSO method={lasso_method}'
    )
    logger.info(f'Clinical MICE enabled={Config.USE_IMPUTATION}; m={Config.N_IMPUTATIONS}; iterations={Config.MAX_ITER}; PMM donors={Config.PMM_N_DONORS}')
    logger.info(f'Univariate correction={Config.UNIVARIATE_CORRECTION}; adjusted alpha={Config.UNIVARIATE_ALPHA}')
    if Config.USE_DL_PCA:
        logger.info(f'DL PCA enabled: prefix={Config.DL_FEATURE_PREFIX}; components={Config.DL_PCA_COMPONENTS}')
    logger.info(f'Preprocessing: standardization={Config.USE_STANDARDIZATION}; low_variance={Config.USE_LOW_VARIANCE}; variance_threshold={Config.LOW_VARIANCE_THRESHOLD}')
    logger.info(f'Feature selection: Spearman={Config.USE_SPEARMAN}; univariate={Config.USE_UNIVARIATE}; LASSO={Config.USE_LASSO}')
    logger.info(f'Model-family selection: outer-fold mean macro-AUC tolerance={Config.MODEL_SELECTION_AUC_TOLERANCE}; then lower outer-fold log loss and stable priority; no fold-wise classifier splicing')
    logger.info(f'Stage-data saving level={Config.STAGE_DATA_LEVEL}')
    categorical_columns = [
        value.strip() for value in (args.categorical_columns or '').split(',') if value.strip()
    ] or None
    continuous_columns = [
        value.strip() for value in (args.continuous_columns or '').split(',') if value.strip()
    ] or None
    run_sequential_nested_workflow(
        train_path,
        test_path,
        external_path=external_path,
        id_column=args.id_col,
        target_column=args.target_col,
        center_column=args.center_col,
        categorical_columns=categorical_columns,
        continuous_columns=continuous_columns,
    )
    elapsed = time.time() - start
    logger.info(f'Pipeline completed in {elapsed / 60:.2f} minutes.')


if __name__ == '__main__':
    main()
