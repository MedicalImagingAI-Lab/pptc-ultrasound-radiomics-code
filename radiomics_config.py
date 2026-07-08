#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import warnings
import logging
from datetime import datetime
from pathlib import Path
import joblib
import json
import time
from collections import Counter
import traceback
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import shapiro, levene, kruskal, chi2_contingency, fisher_exact
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, confusion_matrix, classification_report, brier_score_loss, log_loss
try:
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
except ImportError:
    from sklearn.impute import IterativeImputer
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', message='.*use_label_encoder.*')
warnings.filterwarnings('ignore', message='.*multi_class.*')

class Config:
    RANDOM_STATE = 42
    N_SPLITS = 5
    LASSO_CV_FOLDS = 3
    USE_IMPUTATION = False
    N_IMPUTATIONS = 5
    MAX_ITER = 10
    SPEARMAN_THRESHOLD = 0.9
    UNIVARIATE_P_CORE = 0.05
    UNIVARIATE_P_CANDIDATE = 0.1
    LAMBDA_CHOICE = 'min'
    USE_SPEARMAN = True
    USE_UNIVARIATE = True
    USE_LASSO = True
    USE_CENTER_STRATIFY = True
    CENTER_COL = 'center'
    LASSO_LAMBDA_MIN = 0.01
    LASSO_LAMBDA_MAX = 100
    LASSO_N_LAMBDAS = 50
    FULLTRAIN_STRATEGY = 'use_cv_consensus'
    FEATURE_CONSENSUS_THRESHOLD = 0.6
    USE_CLASS_WEIGHT = True
    N_BOOTSTRAP = 1000
    BOOTSTRAP_ALPHA = 0.05
    EXCEL_MAX_CELLS = 2000000
    N_JOBS = min(cpu_count() - 1, 8)
    OUTPUT_DIRS = {'base': 'outputs', 'logs': 'outputs/logs', 'data_processed': 'outputs/data_processed', 'imputation': 'outputs/imputation', 'feature_selection': 'outputs/feature_selection', 'models': 'outputs/models', 'metrics': 'outputs/metrics', 'predictions': 'outputs/predictions', 'cv_val_pred': 'outputs/predictions/cv_val'}
    MODELS = {'LogisticRegression': {'model': LogisticRegression, 'params': {'penalty': ['l2'], 'C': [0.01, 0.3, 0.4, 0.5, 1.0, 0.2, 0.05], 'solver': ['lbfgs'], 'max_iter': [5000], 'class_weight': ['balanced'], 'random_state': [RANDOM_STATE], 'tol': [0.0001]}}, 'SVM': {'model': SVC, 'params': {'C': [0.01, 0.1, 0.2, 0.5, 0.3, 0.4, 1.0, 0.05], 'kernel': ['linear'], 'gamma': ['scale'], 'probability': [True], 'class_weight': ['balanced'], 'random_state': [RANDOM_STATE]}}, 'KNN': {'model': KNeighborsClassifier, 'params': {'n_neighbors': [7, 8, 9, 10, 11, 12, 13], 'weights': ['uniform'], 'metric': ['euclidean']}}, 'Extra_Trees': {'model': ExtraTreesClassifier, 'params': {'n_estimators': [100, 120, 150], 'max_depth': [2, 3], 'min_samples_split': [10, 7], 'min_samples_leaf': [7, 10], 'max_features': [0.5, 'sqrt'], 'ccp_alpha': [0, 0.01], 'bootstrap': [True], 'max_samples': [0.6, 0.7], 'random_state': [RANDOM_STATE], 'class_weight': ['balanced']}}, 'RandomForest': {'model': RandomForestClassifier, 'params': {'n_estimators': [100, 80], 'max_depth': [2, 3], 'min_samples_split': [10, 7], 'min_samples_leaf': [7, 10], 'max_features': [0.5, 'sqrt'], 'bootstrap': [True], 'max_samples': [0.6, 0.7], 'ccp_alpha': [0.0, 0.01], 'class_weight': ['balanced'], 'random_state': [RANDOM_STATE], 'n_jobs': [-1]}}, 'Elastic_Net': {'model': LogisticRegression, 'params': {'penalty': ['elasticnet'], 'C': [0.05, 0.01, 0.03, 0.1, 1.0], 'l1_ratio': [0.6, 0.5, 0.7], 'solver': ['saga'], 'max_iter': [10000], 'class_weight': ['balanced'], 'random_state': [RANDOM_STATE], 'tol': [0.0001]}}, 'XGBoost': {'model': XGBClassifier, 'params': {'n_estimators': [120, 100], 'learning_rate': [0.02, 0.01], 'max_depth': [2, 3], 'min_child_weight': [10, 7], 'gamma': [0.5], 'subsample': [0.8, 0.7], 'colsample_bytree': [0.7, 0.8], 'reg_alpha': [7, 10], 'reg_lambda': [7, 10], 'random_state': [RANDOM_STATE], 'eval_metric': ['mlogloss'], 'verbosity': [0]}}, 'AdaBoost': {'model': AdaBoostClassifier, 'params': {'n_estimators': [100, 50, 80], 'learning_rate': [0.01, 0.02, 0.05, 0.1, 0.5, 0.3], 'random_state': [RANDOM_STATE]}}, 'NaiveBayes': {'model': GaussianNB, 'params': {'var_smoothing': [1e-09, 1e-08, 1e-07]}}}

def setup_logger():
    for dir_path in Config.OUTPUT_DIRS.values():
        os.makedirs(dir_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(Config.OUTPUT_DIRS['logs'], f'pipeline_{timestamp}.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler(sys.stdout)])
    logging.getLogger('fontTools').setLevel(logging.WARNING)
    logging.getLogger('fontTools.subset').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    return logging.getLogger(__name__)
logger = setup_logger()

def save_excel(df, path, sheet_name='Sheet1', index=False):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        (rows, cols) = df.shape
        total_cells = rows * cols
        if rows > 1048576 or cols > 16384 or total_cells > Config.EXCEL_MAX_CELLS:
            csv_path = os.path.splitext(path)[0] + '.csv'
            df.to_csv(csv_path, index=index)
            logger.info(f' : {csv_path}')
            return
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=index)
        logger.info(f' : {path}')
    except Exception as e:
        logger.error(f' {path}: {str(e)}')
        logger.error(traceback.format_exc())

logger.info('\n' + '=' * 80)
logger.info('Part1')
logger.info('=' * 80)
