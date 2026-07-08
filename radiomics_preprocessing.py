#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from radiomics_config import *
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir

class RubinsRules:

    @staticmethod
    def pool_metrics_with_ci(metrics_list):
        if not metrics_list or len(metrics_list) == 0:
            return {}
        pooled_metrics = {}
        metric_names = list(metrics_list[0].keys())
        m = len(metrics_list)
        for metric_name in metric_names:
            means = []
            variances = []
            for metrics in metrics_list:
                if metric_name in metrics:
                    m_val = metrics[metric_name]
                    if isinstance(m_val, dict):
                        means.append(m_val.get('mean', m_val.get('value', 0)))
                        ci_lower = m_val.get('ci_lower', 0)
                        ci_upper = m_val.get('ci_upper', 0)
                        se = (ci_upper - ci_lower) / 3.92 if ci_upper > ci_lower else 0
                        variances.append(se ** 2)
                    else:
                        means.append(m_val)
                        variances.append(0)
            if len(means) == 0:
                continue
            Q_bar = np.mean(means)
            W = np.mean(variances)
            B = np.var(means, ddof=1) if m > 1 else 0
            T = W + B + B / m
            SE = np.sqrt(T)
            ci_lower = Q_bar - 1.96 * SE
            ci_upper = Q_bar + 1.96 * SE
            lambda_val = (B + B / m) / T if T > 0 else 0
            r = (B + B / m) / W if W > 0 else 0
            pooled_metrics[metric_name] = {'mean': Q_bar, 'std': SE, 'ci_lower': ci_lower, 'ci_upper': ci_upper, 'ci_width': ci_upper - ci_lower, 'within_var': W, 'between_var': B, 'total_var': T, 'fraction_missing_info': lambda_val, 'relative_increase_variance': r, 'n_imputations': m}
        return pooled_metrics

    @staticmethod
    def pool_predictions(pred_proba_list):
        return np.mean(pred_proba_list, axis=0)

class PMMImputer:

    def __init__(self, n_imputations=5, max_iter=10, random_state=42):
        self.n_imputations = n_imputations
        self.max_iter = max_iter
        self.random_state = random_state
        self.imputers = []

    def fit_transform(self, X, fold_id=None, stage='cv'):
        logger.info(f' PMM (m={self.n_imputations}, max_iter={self.max_iter})...')
        if isinstance(X, pd.DataFrame):
            id_col_name = X.columns[0]
            id_col = X.iloc[:, 0].copy()
            X_features = X.iloc[:, 1:].copy()
        else:
            raise ValueError('XDataFrameID')
        has_missing = X_features.isnull().any().any()
        if not has_missing:
            logger.info('message_6bb40f626e')
            n_missing = 0
        else:
            n_missing = X_features.isnull().sum().sum()
        total_values = X_features.shape[0] * X_features.shape[1]
        pct_missing = n_missing / total_values * 100
        logger.info(f' : {n_missing}/{total_values} ({pct_missing:.2f}%)')
        imputed_datasets = []
        self.imputers = []
        for m in range(self.n_imputations):
            if has_missing:
                imputer = IterativeImputer(max_iter=self.max_iter, random_state=self.random_state + m, verbose=0, imputation_order='random', sample_posterior=True, min_value=X_features.min().min(), max_value=X_features.max().max())
                X_imputed = imputer.fit_transform(X_features)
                X_imputed_df = pd.DataFrame(X_imputed, columns=X_features.columns, index=X_features.index)
                self.imputers.append(imputer)
            else:
                X_imputed_df = X_features.copy()
                imputer = IterativeImputer(max_iter=self.max_iter, random_state=self.random_state + m, verbose=0, imputation_order='random', sample_posterior=True)
                imputer.fit(X_features)
                self.imputers.append(imputer)
            X_imputed_with_id = pd.concat([id_col.reset_index(drop=True), X_imputed_df.reset_index(drop=True)], axis=1)
            X_imputed_with_id.columns = [id_col_name] + X_features.columns.tolist()
            imputed_datasets.append(X_imputed_with_id)
            if stage == 'cv' and fold_id is not None:
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'train_fold{fold_id}_imputation{m + 1}.xlsx')
            elif stage == 'fulltrain':
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'fulltrain_imputation{m + 1}.xlsx')
            else:
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'{stage}_imputation{m + 1}.xlsx')
            save_excel(X_imputed_with_id, save_path)
        logger.info(f' PMM{self.n_imputations}ID')
        if fold_id is not None:
            logger.info(f" : {Config.OUTPUT_DIRS['imputation']}")
        return imputed_datasets

    def transform(self, X, fold_id=None, stage='test'):
        if len(self.imputers) == 0:
            raise ValueError('fit_transform')
        logger.info(f' {stage}PMM...')
        id_col_name = X.columns[0]
        id_col = X.iloc[:, 0].copy()
        X_features = X.iloc[:, 1:].copy()
        has_missing = X_features.isnull().any().any()
        if not has_missing:
            logger.info(f' {stage} ')
            n_missing = 0
        else:
            n_missing = X_features.isnull().sum().sum()
        total_values = X_features.shape[0] * X_features.shape[1]
        pct_missing = n_missing / total_values * 100
        logger.info(f'  {stage}: {n_missing}/{total_values} ({pct_missing:.2f}%)')
        imputed_datasets = []
        for (m, imputer) in enumerate(self.imputers):
            if has_missing:
                X_imputed = imputer.transform(X_features)
                X_imputed_df = pd.DataFrame(X_imputed, columns=X_features.columns, index=X_features.index)
            else:
                X_imputed_df = X_features.copy()
            X_imputed_with_id = pd.concat([id_col.reset_index(drop=True), X_imputed_df.reset_index(drop=True)], axis=1)
            X_imputed_with_id.columns = [id_col_name] + X_features.columns.tolist()
            imputed_datasets.append(X_imputed_with_id)
            if stage == 'val' and fold_id is not None:
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'val_fold{fold_id}_imputation{m + 1}.xlsx')
            elif stage == 'test':
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'test_imputation{m + 1}.xlsx')
            else:
                save_path = os.path.join(Config.OUTPUT_DIRS['imputation'], f'{stage}_imputation{m + 1}.xlsx')
            save_excel(X_imputed_with_id, save_path)
        logger.info(f' {stage}PMM{self.n_imputations} ')
        logger.info(f" {stage}: {Config.OUTPUT_DIRS['imputation']}")
        return imputed_datasets

class DataPreprocessor:

    def __init__(self, var_types):
        self.var_types = var_types
        self.scaler = None
        self.id_col_name = None

    def fit_transform_standardization(self, X_train, fold_id=None, stage='cv'):
        self.id_col_name = X_train.columns[0]
        id_col = X_train.iloc[:, 0].copy()
        X_features = X_train.iloc[:, 1:].copy()
        if fold_id is not None:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'{stage}_fold{fold_id}_before_standardization.xlsx' if stage == 'cv' else f'{stage}_before_standardization.xlsx')
            save_excel(X_train, save_path_before)
            logger.info(f' ')
        X_scaled = X_features.copy()
        continuous_vars = [v for v in self.var_types['continuous'] if v in X_features.columns]
        if len(continuous_vars) > 0:
            self.scaler = StandardScaler()
            X_scaled[continuous_vars] = self.scaler.fit_transform(X_features[continuous_vars])
            logger.info(f' {len(continuous_vars)} ')
        else:
            logger.info(f' ')
        X_scaled_with_id = pd.concat([id_col.reset_index(drop=True), X_scaled.reset_index(drop=True)], axis=1)
        X_scaled_with_id.columns = [self.id_col_name] + X_features.columns.tolist()
        if fold_id is not None:
            save_path = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'{stage}_fold{fold_id}_after_standardization.xlsx' if stage == 'cv' else f'{stage}_after_standardization.xlsx')
            save_excel(X_scaled_with_id, save_path)
            logger.info(f' ')
            if self.scaler is not None:
                scaler_path = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'scaler_fold{fold_id}.joblib' if stage == 'cv' else f'scaler_{stage}.joblib')
                joblib.dump(self.scaler, scaler_path)
                logger.info(f' StandardScaler')
        return X_scaled_with_id

    def transform_standardization(self, X_val, fold_id=None, stage='test'):
        id_col_name = self.id_col_name if self.id_col_name else X_val.columns[0]
        id_col = X_val.iloc[:, 0].copy()
        X_features = X_val.iloc[:, 1:].copy()
        if stage == 'val' and fold_id is not None:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'val_fold{fold_id}_before_standardization.xlsx')
        else:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'{stage}_before_standardization.xlsx')
        save_excel(X_val, save_path_before)
        logger.info(f' {stage} ')
        X_scaled = X_features.copy()
        continuous_vars = [v for v in self.var_types['continuous'] if v in X_features.columns]
        if len(continuous_vars) > 0 and self.scaler is not None:
            X_scaled[continuous_vars] = self.scaler.transform(X_features[continuous_vars])
        X_scaled_with_id = pd.concat([id_col.reset_index(drop=True), X_scaled.reset_index(drop=True)], axis=1)
        X_scaled_with_id.columns = [id_col_name] + X_features.columns.tolist()
        if stage == 'val' and fold_id is not None:
            save_path_after = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'val_fold{fold_id}_after_standardization.xlsx')
        else:
            save_path_after = os.path.join(Config.OUTPUT_DIRS['data_processed'], f'{stage}_after_standardization.xlsx')
        save_excel(X_scaled_with_id, save_path_after)
        logger.info(f' {stage} ')
        return X_scaled_with_id
logger.info('\n' + '=' * 80)
logger.info('Part2')
logger.info('=' * 80)
logger.info('message_c8898560aa')
logger.info("Rubin's Rules")
logger.info('PMMID')
logger.info('ID')
logger.info('message_890637eb1a')
logger.info('=' * 80)
logger.info('message_8f7b4576db')
logger.info('message_626e8ad739')
logger.info('message_230ca9a104')
logger.info('CV')
logger.info('')
logger.info('message_12fc3c52d5')
logger.info('train_fold{i}_imputation{m}.xlsx (CV)')
logger.info('val_fold{i}_imputation{m}.xlsx (CV)')
logger.info('fulltrain_imputation{m}.xlsx ()')
logger.info('test_imputation{m}.xlsx ()')
logger.info('=' * 80)
