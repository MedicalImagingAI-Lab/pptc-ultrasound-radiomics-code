#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time
from datetime import datetime


def set_output_dir(Config, output_dir: str) -> None:
    output_dir = os.path.abspath(output_dir)
    Config.OUTPUT_DIRS.update({
        'base': output_dir,
        'logs': os.path.join(output_dir, 'logs'),
        'data_processed': os.path.join(output_dir, 'data_processed'),
        'imputation': os.path.join(output_dir, 'imputation'),
        'feature_selection': os.path.join(output_dir, 'feature_selection'),
        'models': os.path.join(output_dir, 'models'),
        'metrics': os.path.join(output_dir, 'metrics'),
        'predictions': os.path.join(output_dir, 'predictions'),
        'cv_val_pred': os.path.join(output_dir, 'predictions', 'cv_val'),
    })
    for path in Config.OUTPUT_DIRS.values():
        os.makedirs(path, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the radiomics model training and evaluation pipeline.')
    parser.add_argument('--train', required=True, help='Training Excel file. The first column is ID and the last column is the label.')
    parser.add_argument('--test', required=True, help='Independent test Excel file with the same schema as the training file.')
    parser.add_argument('--output-dir', default='outputs', help='Directory for generated models, metrics, and intermediate tables.')
    parser.add_argument('--n-splits', type=int, default=5, help='Outer stratified cross-validation folds.')
    parser.add_argument('--lasso-cv-folds', type=int, default=5, help='Inner folds for LASSO LogisticRegressionCV.')
    parser.add_argument('--n-bootstrap', type=int, default=1000, help='Bootstrap iterations for confidence intervals.')
    parser.add_argument('--n-jobs', type=int, default=None, help='Parallel jobs used where supported.')
    parser.add_argument('--use-imputation', action='store_true', help='Enable multiple imputation.')
    parser.add_argument('--disable-center-stratify', action='store_true', help='Stratify only by the target instead of center plus target.')
    parser.add_argument('--center-col', default='center', help='Center column name used only for stratification.')
    parser.add_argument('--fulltrain-strategy', default='use_cv_consensus', choices=['use_cv_consensus', 'refit_all', 'use_cv_mode'], help='Final model training strategy.')
    return parser.parse_args()


def apply_runtime_config(Config, args: argparse.Namespace) -> None:
    set_output_dir(Config, args.output_dir)
    Config.N_SPLITS = args.n_splits
    Config.LASSO_CV_FOLDS = args.lasso_cv_folds
    Config.N_BOOTSTRAP = args.n_bootstrap
    Config.USE_IMPUTATION = bool(args.use_imputation)
    Config.USE_CENTER_STRATIFY = not args.disable_center_stratify
    Config.CENTER_COL = args.center_col
    Config.FULLTRAIN_STRATEGY = args.fulltrain_strategy
    if args.n_jobs is not None:
        Config.N_JOBS = args.n_jobs


def main() -> None:
    args = parse_args()
    from radiomics_config import Config, logger
    from radiomics_workflow import main as main_pipeline

    apply_runtime_config(Config, args)
    start = time.time()
    logger.info('=' * 80)
    logger.info('Radiomics modeling pipeline')
    logger.info(f'Start time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info(f'Training data: {args.train}')
    logger.info(f'Test data: {args.test}')
    logger.info(f'Output directory: {os.path.abspath(args.output_dir)}')
    logger.info(f'CV folds: {Config.N_SPLITS}; LASSO folds: {Config.LASSO_CV_FOLDS}; bootstrap: {Config.N_BOOTSTRAP}')
    main_pipeline(args.train, args.test)
    elapsed = time.time() - start
    logger.info(f'Pipeline completed in {elapsed / 60:.2f} minutes.')


if __name__ == '__main__':
    main()
