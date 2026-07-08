#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from radiomics_preprocessing import *
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir

class SpearmanFilter:

    def __init__(self, threshold=0.9):
        self.threshold = threshold
        self.removed_features = []
        self.kept_features = []

    def fit_transform(self, X, y, fold_id=None, stage='cv'):
        logger.info(f' Spearman={self.threshold}...')
        id_col_name = X.columns[0]
        id_col = X.iloc[:, 0].copy()
        X_features = X.iloc[:, 1:].copy()
        if fold_id is not None:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_before_spearman.xlsx' if stage == 'cv' else f'{stage}_before_spearman.xlsx')
            save_excel(X, save_path_before)
            logger.info(f' Spearman')
        corr_matrix = X_features.corr(method='spearman').abs()
        if fold_id is not None:
            corr_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_spearman_corr_matrix.xlsx' if stage == 'cv' else f'{stage}_spearman_corr_matrix.xlsx')
            save_excel(corr_matrix, corr_path, index=True)
            logger.info(f' ')
        y_corr = X_features.corrwith(pd.Series(y), method='spearman').abs()
        removed = set()
        kept = list(X_features.columns)
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > self.threshold:
                    feat_i = corr_matrix.columns[i]
                    feat_j = corr_matrix.columns[j]
                    if y_corr[feat_i] >= y_corr[feat_j]:
                        if feat_j not in removed:
                            removed.add(feat_j)
                            if feat_j in kept:
                                kept.remove(feat_j)
                    elif feat_i not in removed:
                        removed.add(feat_i)
                        if feat_i in kept:
                            kept.remove(feat_i)
        self.removed_features = list(removed)
        self.kept_features = kept
        X_filtered = X_features[self.kept_features]
        X_filtered_with_id = pd.concat([id_col.reset_index(drop=True), X_filtered.reset_index(drop=True)], axis=1)
        X_filtered_with_id.columns = [id_col_name] + self.kept_features
        logger.info(f' {len(self.removed_features)} ')
        logger.info(f' {len(self.kept_features)} ')
        if fold_id is not None:
            save_path_after = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_after_spearman.xlsx' if stage == 'cv' else f'{stage}_after_spearman.xlsx')
            save_excel(X_filtered_with_id, save_path_after)
            logger.info(f' Spearman')
        if fold_id is not None:
            if len(self.removed_features) > 0:
                removed_df = pd.DataFrame({'Feature': self.removed_features, 'Reason': 'High_Correlation'})
                removed_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'spearman_removed_features_fold{fold_id}.xlsx')
                save_excel(removed_df, removed_path)
            kept_df = pd.DataFrame({'Feature': self.kept_features})
            kept_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'spearman_kept_features_fold{fold_id}.xlsx')
            save_excel(kept_df, kept_path)
        return X_filtered_with_id

class UnivariateAnalyzer:

    def __init__(self, p_core=0.05, p_candidate=0.1):
        self.p_core = p_core
        self.p_candidate = p_candidate
        self.core_features = []
        self.candidate_features = []
        self.all_selected_features = []
        self.results_df = None

    def analyze(self, X, y, var_types, fold_id=None, stage='cv'):
        logger.info(f' ...')
        id_col_name = X.columns[0]
        id_col = X.iloc[:, 0].copy()
        X_features = X.iloc[:, 1:].copy()
        if fold_id is not None:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_before_univariate.xlsx' if stage == 'cv' else f'{stage}_before_univariate.xlsx')
            save_excel(X, save_path_before)
            logger.info(f' ')
        core_features = []
        candidate_features = []
        test_results_list = []
        for feature in X_features.columns:
            if feature in var_types['continuous']:
                test_result = self._test_continuous(feature, X_features, y)
            else:
                test_result = self._test_categorical(feature, X_features, y)
            test_results_list.append({'Feature': feature, 'Variable_Type': 'Continuous' if feature in var_types['continuous'] else 'Categorical', 'Test_Method': test_result['method'], 'Test_Statistic': test_result['statistic'], 'P_Value': test_result['p_value']})
            if test_result['p_value'] < self.p_core:
                core_features.append(feature)
            elif test_result['p_value'] < self.p_candidate:
                candidate_features.append(feature)
        self.core_features = core_features
        self.candidate_features = candidate_features
        self.all_selected_features = core_features + candidate_features
        logger.info(f' (p<{self.p_core}): {len(core_features)} ')
        logger.info(f' ({self.p_core}p<{self.p_candidate}): {len(candidate_features)} ')
        logger.info(f' : {len(self.all_selected_features)} ')
        if fold_id is not None:
            self.results_df = pd.DataFrame(test_results_list)
            self.results_df = self.results_df.sort_values('P_Value')
            results_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'univariate_test_results_fold{fold_id}.xlsx')
            save_excel(self.results_df, results_path)
        if len(self.all_selected_features) == 0:
            logger.warning('message_58d7c23f55')
            return X
        X_selected = X_features[self.all_selected_features]
        X_selected_with_id = pd.concat([id_col.reset_index(drop=True), X_selected.reset_index(drop=True)], axis=1)
        X_selected_with_id.columns = [id_col_name] + self.all_selected_features
        if fold_id is not None:
            save_path_after = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_after_univariate.xlsx' if stage == 'cv' else f'{stage}_after_univariate.xlsx')
            save_excel(X_selected_with_id, save_path_after)
            logger.info(f' ')
        return X_selected_with_id

    def _test_continuous(self, feature, data, y):
        feature_data = data[feature].values
        groups = [feature_data[y == i] for i in sorted(np.unique(y))]
        normality_results = {}
        all_normal = True
        for (i, group) in enumerate(groups):
            if len(group) >= 3:
                (stat_shapiro, p_shapiro) = shapiro(group)
                normality_results[f'Class{i}_p'] = p_shapiro
                if p_shapiro < 0.05:
                    all_normal = False
            else:
                normality_results[f'Class{i}_p'] = np.nan
                all_normal = False
        if all_normal:
            try:
                (stat_levene, p_levene) = levene(*groups)
                if p_levene >= 0.05:
                    from scipy.stats import f_oneway
                    (stat, p_val) = f_oneway(*groups)
                    return {'method': 'One-way_ANOVA', 'statistic': stat, 'p_value': p_val, 'normality_pvalues': normality_results, 'variance_test': f'Levene_p={p_levene:.4f}_homogeneous'}
                else:
                    from scipy.stats import f as f_dist
                    n_groups = len(groups)
                    grand_mean = np.mean(feature_data)
                    means = [np.mean(g) for g in groups]
                    vars = [np.var(g, ddof=1) for g in groups]
                    ns = [len(g) for g in groups]
                    ws = [n / v for (n, v) in zip(ns, vars)]
                    numerator = sum((w * (m - grand_mean) ** 2 for (w, m) in zip(ws, means))) / (n_groups - 1)
                    denominator = 1 + 2 * (n_groups - 2) / (n_groups ** 2 - 1) * sum(((1 - w / sum(ws)) ** 2 / (n - 1) for (w, n) in zip(ws, ns)))
                    F_welch = numerator / denominator
                    df1 = n_groups - 1
                    df2 = 1 / (3 * sum(((1 - w / sum(ws)) ** 2 / (n - 1) for (w, n) in zip(ws, ns))) / (n_groups ** 2 - 1))
                    p_val = 1 - f_dist.cdf(F_welch, df1, df2)
                    return {'method': 'Welch_ANOVA', 'statistic': F_welch, 'p_value': p_val, 'normality_pvalues': normality_results, 'variance_test': f'Levene_p={p_levene:.4f}_heterogeneous'}
            except Exception as e:
                (stat, p_val) = kruskal(*groups)
                return {'method': 'Kruskal-Wallis', 'statistic': stat, 'p_value': p_val, 'normality_pvalues': normality_results, 'variance_test': 'Welch_failed_fallback_to_KW'}
        else:
            (stat, p_val) = kruskal(*groups)
            return {'method': 'Kruskal-Wallis', 'statistic': stat, 'p_value': p_val, 'normality_pvalues': normality_results, 'variance_test': 'Not_all_normal'}

    def _test_categorical(self, feature, data, y):
        from scipy.stats import chi2_contingency, fisher_exact
        feature_data = data[feature].values
        try:
            contingency_table = pd.crosstab(feature_data, y)
            if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
                return {'method': 'Chi-Square', 'statistic': np.nan, 'p_value': 1.0, 'expected_freq_check': 'Insufficient_cells'}
            (stat, p_val, dof, expected) = chi2_contingency(contingency_table)
            min_expected = expected.min()
            pct_below_5 = (expected < 5).sum() / expected.size * 100
            if min_expected >= 5:
                return {'method': 'Pearson_Chi-Square', 'statistic': stat, 'p_value': p_val, 'expected_freq_check': f'All5(min={min_expected:.2f})'}
            elif min_expected >= 1 and pct_below_5 <= 20:
                return {'method': 'Pearson_Chi-Square', 'statistic': stat, 'p_value': p_val, 'expected_freq_check': f'{pct_below_5:.1f}%<5(min={min_expected:.2f})'}
            elif contingency_table.shape == (2, 2):
                (odds_ratio, p_fisher) = fisher_exact(contingency_table)
                return {'method': 'Fisher_Exact', 'statistic': odds_ratio, 'p_value': p_fisher, 'expected_freq_check': f'Chi2_invalid(min={min_expected:.2f})_used_Fisher'}
            else:
                return {'method': 'Chi-Square_Warning', 'statistic': stat, 'p_value': p_val, 'expected_freq_check': f'Chi2_may_invalid(min={min_expected:.2f})_need_Fisher-Freeman-Halton'}
        except Exception as e:
            return {'method': 'Chi-Square', 'statistic': np.nan, 'p_value': 1.0, 'expected_freq_check': f'Error:{str(e)}'}

class LASSOSelector:

    def __init__(self, lambda_choice='min', cv_folds=5, random_state=42):
        self.lambda_choice = lambda_choice
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.selected_features = []
        self.best_lambda = None
        self.best_C = None
        self.lasso_model = None
        self.cv_results = None
        self.feature_names_ = None

    def fit_transform(self, X, y, fold_id=None, stage='cv'):
        logger.info(f' LASSOLogisticRegressionCV, lambda={self.lambda_choice}...')
        id_col_name = X.columns[0]
        id_col = X.iloc[:, 0].copy()
        X_features = X.iloc[:, 1:].copy()
        feature_names = X_features.columns.tolist()
        self.feature_names_ = feature_names
        if fold_id is not None:
            save_path_before = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_before_lasso.xlsx' if stage == 'cv' else f'{stage}_before_lasso.xlsx')
            save_excel(X, save_path_before)
            logger.info(f' LASSO')
        lambdas = np.logspace(np.log10(Config.LASSO_LAMBDA_MIN), np.log10(Config.LASSO_LAMBDA_MAX), Config.LASSO_N_LAMBDAS)
        Cs = 1.0 / lambdas
        logger.info(f' Lambda: {Config.LASSO_LAMBDA_MIN:.4f} - {Config.LASSO_LAMBDA_MAX:.2f}')
        logger.info(f' C: {Cs[-1]:.4f} - {Cs[0]:.2f}')
        logger.info(f' : {self.cv_folds} ')
        cv_splitter = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        lasso_cv = LogisticRegressionCV(Cs=Cs, cv=cv_splitter, penalty='l1', solver='saga', max_iter=5000, random_state=self.random_state, scoring='roc_auc_ovr', multi_class='multinomial', class_weight='balanced', n_jobs=Config.N_JOBS, verbose=0, tol=0.0001)
        lasso_cv.fit(X_features, y)
        self._extract_cv_results(lasso_cv, Cs, lambdas)
        if self.lambda_choice == 'min':
            best_idx = self.cv_results['best_idx']
            self.best_C = float(Cs[best_idx])
            self.best_lambda = 1.0 / self.best_C
            logger.info(f' lambda.min: {best_idx}')
            logger.info(f' lambda.min: {self.best_lambda:.6f} (C={self.best_C:.6f})')
        else:
            (self.best_lambda, self.best_C) = self._calculate_lambda_1se()
            logger.info(f' lambda.1se: {self.best_lambda:.6f} (C={self.best_C:.6f})')
        self.lasso_model = LogisticRegression(penalty='l1', C=self.best_C, solver='saga', max_iter=5000, random_state=self.random_state, multi_class='multinomial', class_weight='balanced', tol=0.0001, verbose=0)
        self.lasso_model.fit(X_features, y)
        coef = self.lasso_model.coef_
        non_zero_mask = np.any(coef != 0, axis=0)
        self.selected_features = [feature_names[i] for i in range(len(feature_names)) if non_zero_mask[i]]
        logger.info(f' LASSO: {len(self.selected_features)} ')
        if fold_id is not None:
            if len(self.selected_features) > 0:
                importance = np.linalg.norm(coef, axis=0)
                selected_df = pd.DataFrame({'Feature': self.selected_features, 'Importance': [importance[feature_names.index(f)] for f in self.selected_features]})
                selected_df = selected_df.sort_values('Importance', ascending=False)
                selected_data_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'lasso_selected_data_fold{fold_id}.xlsx')
                save_excel(selected_df, selected_data_path)
                logger.info(f' LASSO')
        if len(self.selected_features) == 0:
            logger.warning('LASSO')
            return X
        X_selected = X_features[self.selected_features]
        X_selected_with_id = pd.concat([id_col.reset_index(drop=True), X_selected.reset_index(drop=True)], axis=1)
        X_selected_with_id.columns = [id_col_name] + self.selected_features
        if fold_id is not None:
            save_path_after = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'{stage}_fold{fold_id}_after_lasso.xlsx' if stage == 'cv' else f'{stage}_after_lasso.xlsx')
            save_excel(X_selected_with_id, save_path_after)
            logger.info(f' LASSO')
        return X_selected_with_id

    def _extract_cv_results(self, lasso_cv, Cs, lambdas):
        scores_obj = lasso_cv.scores_
        if isinstance(scores_obj, dict):
            class_keys = list(scores_obj.keys())
            scores_stack = np.stack([scores_obj[k] for k in class_keys], axis=0)
            macro_scores = scores_stack.mean(axis=0)
        else:
            arr = np.asarray(scores_obj)
            if arr.ndim == 3:
                macro_scores = arr.mean(axis=0)
            elif arr.ndim == 2:
                macro_scores = arr
            else:
                raise ValueError(f'Unexpected scores_ shape: {arr.shape}')
        cv_means = macro_scores.mean(axis=0)
        cv_stds = macro_scores.std(axis=0, ddof=1)
        n_folds = macro_scores.shape[0]
        cv_ses = cv_stds / np.sqrt(n_folds)
        best_idx = int(np.argmax(cv_means))
        self.cv_results = {'Cs': Cs, 'lambdas': lambdas, 'cv_means': cv_means, 'cv_ses': cv_ses, 'cv_stds': cv_stds, 'scores_matrix': macro_scores, 'best_idx': best_idx, 'best_C_sklearn': lasso_cv.C_[0], 'best_lambda_sklearn': 1.0 / lasso_cv.C_[0]}

    def _calculate_lambda_1se(self):
        cv_means = self.cv_results['cv_means']
        cv_ses = self.cv_results['cv_ses']
        lambdas = self.cv_results['lambdas']
        Cs = self.cv_results['Cs']
        best_idx = self.cv_results['best_idx']
        best_mean = cv_means[best_idx]
        best_se = cv_ses[best_idx]
        logger.info(f' lambda.min: {best_idx}')
        logger.info(f'  lambda.min: {lambdas[best_idx]:.6f} (C={Cs[best_idx]:.6f})')
        logger.info(f' AUC (mean se): {best_mean:.4f} {best_se:.4f}')
        threshold = best_mean - best_se
        logger.info(f'  1se Threshold: {threshold:.4f}')
        valid_mask = cv_means >= threshold
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) == 0:
            logger.warning('lambda1selambda.min')
            return (lambdas[best_idx], Cs[best_idx])
        lambda_1se_idx = valid_indices[-1]
        lambda_1se = lambdas[lambda_1se_idx]
        C_1se = Cs[lambda_1se_idx]
        logger.info(f' lambda.1se: {lambda_1se_idx}')
        logger.info(f'  lambda.1se: {lambda_1se:.6f} (C={C_1se:.6f})')
        logger.info(f'  AUC at 1se: {cv_means[lambda_1se_idx]:.4f} {cv_ses[lambda_1se_idx]:.4f}')
        if lambda_1se < lambdas[best_idx]:
            logger.error(': lambda.1se < lambda.min!')
            logger.warning('lambda.min')
            return (lambdas[best_idx], Cs[best_idx])
        logger.info(f' : lambda.1se ({lambda_1se:.6f}) >= lambda.min ({lambdas[best_idx]:.6f})')
        self.cv_results['lambda_1se_idx'] = lambda_1se_idx
        return (lambda_1se, C_1se)

logger.info('\n' + '=' * 80)
logger.info('Part3LogisticRegressionCV')
logger.info('=' * 80)
logger.info('message_66b26c910c')
logger.info('LogisticRegressionCVsklearn')
logger.info('lambda')
logger.info('lambda.minlambda.1se')
logger.info('message_d99377e207')
logger.info('ID')
logger.info('message_ef6809544a')
logger.info('=' * 80)
