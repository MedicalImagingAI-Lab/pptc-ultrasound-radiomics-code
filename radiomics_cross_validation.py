#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from radiomics_feature_selection import *
from sklearn.model_selection import GridSearchCV
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir

class BootstrapCI:

    @staticmethod
    def calculate_metrics_single(y_true, y_pred, y_pred_proba):
        metrics = {}
        for class_idx in [0, 1, 2]:
            y_binary = (y_true == class_idx).astype(int)
            y_pred_binary = (y_pred == class_idx).astype(int)
            TP = np.sum((y_binary == 1) & (y_pred_binary == 1))
            TN = np.sum((y_binary == 0) & (y_pred_binary == 0))
            FP = np.sum((y_binary == 0) & (y_pred_binary == 1))
            FN = np.sum((y_binary == 1) & (y_pred_binary == 0))
            accuracy = (TP + TN) / (TP + TN + FP + FN) if TP + TN + FP + FN > 0 else 0
            precision = TP / (TP + FP) if TP + FP > 0 else 0
            recall = TP / (TP + FN) if TP + FN > 0 else 0
            specificity = TN / (TN + FP) if TN + FP > 0 else 0
            npv = TN / (TN + FN) if TN + FN > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
            auc_score = 0.5
            if len(np.unique(y_binary)) >= 2:
                try:
                    auc_score = roc_auc_score(y_binary, y_pred_proba[:, class_idx])
                    if np.isnan(auc_score):
                        auc_score = 0.5
                except:
                    auc_score = 0.5
            metrics[f'Class{class_idx}_Accuracy'] = accuracy
            metrics[f'Class{class_idx}_Precision'] = precision
            metrics[f'Class{class_idx}_Recall'] = recall
            metrics[f'Class{class_idx}_Sensitivity'] = recall
            metrics[f'Class{class_idx}_Specificity'] = specificity
            metrics[f'Class{class_idx}_NPV'] = npv
            metrics[f'Class{class_idx}_PPV'] = precision
            metrics[f'Class{class_idx}_F1'] = f1
            metrics[f'Class{class_idx}_AUC'] = auc_score
        for metric_name in ['Accuracy', 'Precision', 'Recall', 'Sensitivity', 'Specificity', 'NPV', 'PPV', 'F1', 'AUC']:
            values = [metrics[f'Class{i}_{metric_name}'] for i in [0, 1, 2]]
            metrics[f'Macro_{metric_name}'] = np.mean(values)
        return metrics

    @staticmethod
    def bootstrap_ci(y_true, y_pred, y_pred_proba, n_bootstrap=1000, alpha=0.05, random_state=42):
        np.random.seed(random_state)
        n_samples = len(y_true)
        bootstrap_metrics = []
        for i in range(n_bootstrap):
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            if len(np.unique(y_true[indices])) < 2:
                continue
            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]
            y_pred_proba_boot = y_pred_proba[indices]
            try:
                metrics = BootstrapCI.calculate_metrics_single(y_true_boot, y_pred_boot, y_pred_proba_boot)
                bootstrap_metrics.append(metrics)
            except:
                continue
        if len(bootstrap_metrics) == 0:
            logger.warning('Bootstrap')
            return {}
        results = {}
        metric_names = bootstrap_metrics[0].keys()
        for metric_name in metric_names:
            values = np.array([m[metric_name] for m in bootstrap_metrics])
            values = values[~np.isnan(values)]
            if len(values) == 0:
                results[metric_name] = {'mean': np.nan, 'std': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan, 'ci_width': np.nan}
                continue
            mean_value = np.mean(values)
            std_value = np.std(values, ddof=1)
            ci_lower = np.percentile(values, alpha / 2 * 100)
            ci_upper = np.percentile(values, (1 - alpha / 2) * 100)
            results[metric_name] = {'mean': mean_value, 'std': std_value, 'ci_lower': ci_lower, 'ci_upper': ci_upper, 'ci_width': ci_upper - ci_lower}
        return results

class CVManager:

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def run_cv(self, X_train, y_train, var_types):
        if len(X_train) != len(y_train):
            raise ValueError(f'X_trainy_train: X_train={len(X_train)}, y_train={len(y_train)}')
        y_train = np.asarray(y_train)
        (stratify_labels, stratify_mode) = self._build_stratify_labels(X_train, y_train, self.n_splits, stage='outer')
        class_counts = Counter(stratify_labels.tolist())
        min_class_count = min(class_counts.values()) if class_counts else 0
        logger.info(f': {stratify_mode}')
        if stratify_mode == 'center_target':
            logger.info(f'(+): {class_counts}')
        else:
            logger.info(f': {class_counts}')
        if len(class_counts) < 2:
            raise ValueError(f'y_train{len(class_counts)} {self.n_splits}: {class_counts}')
        if min_class_count < self.n_splits:
            raise ValueError(f'({min_class_count})n_splits({self.n_splits})K: {class_counts}')
        unique_ratio = len(class_counts) / max(len(y_train), 1)
        if len(class_counts) > max(20, self.n_splits * 3) and unique_ratio > 0.2:
            logger.warning(f'y_train(={len(class_counts)}={unique_ratio:.2%})y_train')
        logger.info(f"\n{'=' * 80}")
        logger.info(f' {self.n_splits} ')
        logger.info(f"{'=' * 80}")
        fold_results = []
        for (fold_id, (train_idx, val_idx)) in enumerate(self.cv_splitter.split(X_train, stratify_labels), 1):
            logger.info(f"\n{'=' * 80}")
            logger.info(f'Fold {fold_id}/{self.n_splits}')
            logger.info(f"{'=' * 80}")
            X_train_fold = X_train.iloc[train_idx].reset_index(drop=True)
            X_val_fold = X_train.iloc[val_idx].reset_index(drop=True)
            y_train_fold = y_train[train_idx]
            y_val_fold = y_train[val_idx]
            logger.info(f': {len(X_train_fold)} ')
            logger.info(f': {len(X_val_fold)} ')
            logger.info(f' - : {Counter(y_train_fold)}')
            logger.info(f' - : {Counter(y_val_fold)}')
            fold_result = self._run_single_fold(X_train_fold, y_train_fold, X_val_fold, y_val_fold, var_types, fold_id)
            fold_results.append(fold_result)
        logger.info(f"\n{'=' * 80}")
        logger.info(f' {self.n_splits} ')
        logger.info(f"{'=' * 80}")
        return fold_results

    def _build_stratify_labels(self, X, y, n_splits, stage='outer'):
        y = np.asarray(y)
        if getattr(Config, 'USE_CENTER_STRATIFY', False):
            center_col = getattr(Config, 'CENTER_COL', 'center')
            if center_col in X.columns:
                center_series = X[center_col].astype(str).fillna('NA')
                y_series = pd.Series(y).astype(str).fillna('NA')
                labels = (center_series.reset_index(drop=True) + '_' + y_series.reset_index(drop=True)).values
                counts = Counter(labels.tolist())
                min_count = min(counts.values()) if counts else 0
                if min_count < n_splits:
                    logger.warning(f'{stage}center+target({min_count})n_splits({n_splits})target')
                    return (y, 'target_only')
                return (labels, 'center_target')
            else:
                logger.warning(f"{stage}'{center_col}'target")
        return (y, 'target_only')

    def _run_single_fold(self, X_train_fold, y_train_fold, X_val_fold, y_val_fold, var_types, fold_id):
        logger.info(f' Fold {fold_id}...')
        inner_n_splits = Config.LASSO_CV_FOLDS
        (inner_labels, _) = self._build_stratify_labels(X_train_fold, y_train_fold, inner_n_splits, stage='inner')
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_train_fold.columns:
            X_train_fold = X_train_fold.drop(columns=[center_col])
        if center_col in X_val_fold.columns:
            X_val_fold = X_val_fold.drop(columns=[center_col])
        if Config.USE_IMPUTATION:
            logger.info(f' 1. ')
            imputer = PMMImputer(n_imputations=Config.N_IMPUTATIONS, max_iter=Config.MAX_ITER, random_state=Config.RANDOM_STATE)
            train_imputed_list = imputer.fit_transform(X_train_fold, fold_id=fold_id, stage='cv')
            val_imputed_list = imputer.transform(X_val_fold, fold_id=fold_id, stage='val')
        else:
            train_imputed_list = [X_train_fold]
            val_imputed_list = [X_val_fold]
        imputation_results = []
        for (imp_id, (X_train_imp, X_val_imp)) in enumerate(zip(train_imputed_list, val_imputed_list), 1):
            if Config.USE_IMPUTATION:
                logger.info(f' {imp_id}/{len(train_imputed_list)}')
            imp_result = self._process_single_imputation(X_train_imp, y_train_fold, X_val_imp, y_val_fold, var_types, fold_id, inner_labels=inner_labels)
            imputation_results.append(imp_result)
        if len(imputation_results) > 1:
            logger.info(f" Rubin's Rules{len(imputation_results)}...")
            aggregated = self.aggregate_imputation_results(imputation_results, fold_id)
            selected_features = aggregated['consensus_features']
            best_params = aggregated['consensus_params']
            logger.info(f' Fold {fold_id}:')
            logger.info(f" : {len(selected_features)} {aggregated['n_imputations']} ")
            logger.info(f' : {len(best_params)} ')
            train_metrics_list = [r['train_metrics_with_ci'] for r in imputation_results]
            train_metrics_with_ci = {}
            for model_name in Config.MODELS.keys():
                model_metrics_list = [m[model_name] for m in train_metrics_list if model_name in m]
                if model_metrics_list:
                    train_metrics_with_ci[model_name] = RubinsRules.pool_metrics_with_ci(model_metrics_list)
            val_metrics_list = [r['val_metrics_with_ci'] for r in imputation_results]
            val_metrics_with_ci = {}
            for model_name in Config.MODELS.keys():
                model_metrics_list = [m[model_name] for m in val_metrics_list if model_name in m]
                if model_metrics_list:
                    val_metrics_with_ci[model_name] = RubinsRules.pool_metrics_with_ci(model_metrics_list)
        else:
            selected_features = imputation_results[0]['selected_features']
            best_params = imputation_results[0]['best_params']
            train_metrics_with_ci = imputation_results[0]['train_metrics_with_ci']
            val_metrics_with_ci = imputation_results[0]['val_metrics_with_ci']
        try:
            val_ids = X_val_fold.iloc[:, 0].tolist()
            self._save_cv_val_predictions(imputation_results=imputation_results, val_ids=val_ids, y_val=y_val_fold, fold_id=fold_id)
        except Exception as e:
            logger.warning(f' Fold {fold_id}: {str(e)}')
        return {'fold_id': fold_id, 'train_metrics_with_ci': train_metrics_with_ci, 'val_metrics_with_ci': val_metrics_with_ci, 'selected_features': selected_features, 'best_params': best_params, 'n_train': len(y_train_fold), 'n_val': len(y_val_fold), 'imputation_results': imputation_results, 'aggregated_info': aggregated if len(imputation_results) > 1 else None}

    def _process_single_imputation(self, X_train, y_train, X_val, y_val, var_types, fold_id, inner_labels=None):
        logger.info(f' 2. ')
        preprocessor = DataPreprocessor(var_types)
        X_train_scaled = preprocessor.fit_transform_standardization(X_train, fold_id=fold_id, stage='cv')
        X_val_scaled = preprocessor.transform_standardization(X_val, stage='val')
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_train_scaled.columns:
            X_train_scaled = X_train_scaled.drop(columns=[center_col])
        if center_col in X_val_scaled.columns:
            X_val_scaled = X_val_scaled.drop(columns=[center_col])
        logger.info(f' 3. ')
        id_col_name = X_val_scaled.columns[0]
        if Config.USE_SPEARMAN:
            spearman_filter = SpearmanFilter(threshold=Config.SPEARMAN_THRESHOLD)
            X_train_spearman = spearman_filter.fit_transform(X_train_scaled, y_train, fold_id=fold_id, stage='cv')
            kept_features = spearman_filter.kept_features
            X_val_spearman = X_val_scaled[[id_col_name] + kept_features]
        else:
            logger.info('Spearman')
            X_train_spearman = X_train_scaled
            X_val_spearman = X_val_scaled
        if Config.USE_UNIVARIATE:
            univariate = UnivariateAnalyzer(p_core=Config.UNIVARIATE_P_CORE, p_candidate=Config.UNIVARIATE_P_CANDIDATE)
            X_train_univariate = univariate.analyze(X_train_spearman, y_train, var_types, fold_id=fold_id, stage='cv')
            selected_features_uni = univariate.all_selected_features
            if len(selected_features_uni) > 0:
                X_val_univariate = X_val_spearman[[id_col_name] + selected_features_uni]
            else:
                X_val_univariate = X_val_spearman
        else:
            logger.info('message_6ddc40b9df')
            X_train_univariate = X_train_spearman
            X_val_univariate = X_val_spearman
        if Config.USE_LASSO:
            lasso = LASSOSelector(lambda_choice=Config.LAMBDA_CHOICE, cv_folds=Config.LASSO_CV_FOLDS, random_state=Config.RANDOM_STATE)
            X_train_lasso = lasso.fit_transform(X_train_univariate, y_train, fold_id=fold_id, stage='cv')
            lasso_features = lasso.selected_features
            if len(lasso_features) > 0:
                X_val_lasso = X_val_univariate[[id_col_name] + lasso_features]
            else:
                X_val_lasso = X_val_univariate
            selected_features = lasso_features
        else:
            logger.info('LASSO')
            X_train_lasso = X_train_univariate
            X_val_lasso = X_val_univariate
            selected_features = X_train_lasso.columns[1:].tolist()
        logger.info(f' : {len(selected_features)} ')
        logger.info(f' 4. ')
        X_train_features = X_train_lasso.iloc[:, 1:]
        X_val_features = X_val_lasso.iloc[:, 1:]
        models = {}
        best_params = {}
        train_predictions = {}
        val_predictions = {}
        for (model_name, model_config) in Config.MODELS.items():
            logger.info(f' : {model_name}')
            param_grid = model_config['params']
            inner_n_splits = Config.LASSO_CV_FOLDS
            if inner_labels is None:
                inner_labels = y_train
            inner_cv = StratifiedKFold(n_splits=inner_n_splits, shuffle=True, random_state=Config.RANDOM_STATE)
            inner_splits = list(inner_cv.split(X_train_features, inner_labels))
            grid_search = GridSearchCV(estimator=model_config['model'](), param_grid=param_grid, cv=inner_splits, scoring='roc_auc_ovr', n_jobs=Config.N_JOBS, verbose=0)
            grid_search.fit(X_train_features, y_train)
            best_model = grid_search.best_estimator_
            models[model_name] = best_model
            best_params[model_name] = grid_search.best_params_
            logger.info(f' : {grid_search.best_params_}')
            logger.info(f' CV AUC: {grid_search.best_score_:.4f}')
            y_train_pred = best_model.predict(X_train_features)
            y_train_pred_proba = best_model.predict_proba(X_train_features)
            train_predictions[model_name] = {'y_pred': y_train_pred, 'y_pred_proba': y_train_pred_proba}
            y_val_pred = best_model.predict(X_val_features)
            y_val_pred_proba = best_model.predict_proba(X_val_features)
            val_predictions[model_name] = {'y_pred': y_val_pred, 'y_pred_proba': y_val_pred_proba}
        logger.info(f' 5. Bootstrap CI')
        train_metrics_with_ci = {}
        for model_name in Config.MODELS.keys():
            logger.info(f'    {model_name} - Bootstrap CI...')
            train_metrics_with_ci[model_name] = BootstrapCI.bootstrap_ci(y_train, train_predictions[model_name]['y_pred'], train_predictions[model_name]['y_pred_proba'], n_bootstrap=Config.N_BOOTSTRAP, alpha=Config.BOOTSTRAP_ALPHA, random_state=Config.RANDOM_STATE + fold_id)
        val_metrics_with_ci = {}
        for model_name in Config.MODELS.keys():
            logger.info(f'    {model_name} - Bootstrap CI...')
            val_metrics_with_ci[model_name] = BootstrapCI.bootstrap_ci(y_val, val_predictions[model_name]['y_pred'], val_predictions[model_name]['y_pred_proba'], n_bootstrap=Config.N_BOOTSTRAP, alpha=Config.BOOTSTRAP_ALPHA, random_state=Config.RANDOM_STATE + fold_id + 1000)
        return {'models': models, 'selected_features': selected_features, 'best_params': best_params, 'train_predictions': train_predictions, 'val_predictions': val_predictions, 'train_metrics_with_ci': train_metrics_with_ci, 'val_metrics_with_ci': val_metrics_with_ci}

    def _save_cv_val_predictions(self, imputation_results, val_ids, y_val, fold_id):
        os.makedirs(Config.OUTPUT_DIRS['cv_val_pred'], exist_ok=True)
        for model_name in Config.MODELS.keys():
            proba_list = []
            for imp_result in imputation_results:
                if model_name in imp_result.get('val_predictions', {}):
                    proba_list.append(imp_result['val_predictions'][model_name]['y_pred_proba'])
            if not proba_list:
                continue
            y_pred_proba = np.mean(proba_list, axis=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            pred_df = pd.DataFrame({'ID': val_ids, 'True_Label': y_val, 'Predicted_Label': y_pred, 'Prob_Class0': y_pred_proba[:, 0], 'Prob_Class1': y_pred_proba[:, 1], 'Prob_Class2': y_pred_proba[:, 2], 'Model': model_name, 'Fold': fold_id})
            save_path = os.path.join(Config.OUTPUT_DIRS['cv_val_pred'], f'{model_name}_fold{fold_id}.xlsx')
            save_excel(pred_df, save_path)

    def aggregate_imputation_results(self, imputation_results, fold_id):
        logger.info(f' Fold {fold_id} {len(imputation_results)}...')
        n_imputations = len(imputation_results)
        feature_counts = {}
        for imp_result in imputation_results:
            for feat in imp_result.get('selected_features', []):
                feature_counts[feat] = feature_counts.get(feat, 0) + 1
        threshold = max(1, int(n_imputations * 0.6))
        consensus_features = [feat for (feat, count) in feature_counts.items() if count >= threshold]
        logger.info(f' : {len(feature_counts)} ')
        logger.info(f' : {threshold}/{n_imputations} (60%)')
        logger.info(f' : {len(consensus_features)} ')
        if feature_counts:
            freq_report = pd.DataFrame([{'Feature': feat, 'Count': count, 'Frequency': f'{count}/{n_imputations}', 'Percentage': f'{count / n_imputations * 100:.0f}%', 'IsConsensus': 'Yes' if count >= threshold else 'No'} for (feat, count) in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)])
            freq_report.to_excel(os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'fold{fold_id}_imputation_feature_frequency.xlsx'), index=False)
        consensus_params = {}
        MODAL_THRESHOLD = max(2, int(n_imputations * 0.6))
        imp_aucs = []
        for imp_result in imputation_results:
            aucs = []
            for model_name in Config.MODELS.keys():
                if model_name in imp_result.get('val_metrics_with_ci', {}):
                    auc = imp_result['val_metrics_with_ci'][model_name].get('Macro_AUC', {}).get('mean', 0)
                    aucs.append(auc)
            imp_aucs.append(np.mean(aucs) if aucs else 0)
        best_imp_idx = np.argmax(imp_aucs)
        best_imp_auc = imp_aucs[best_imp_idx]
        logger.info(f' :')
        logger.info(f" AUC: {[f'{auc:.4f}' for auc in imp_aucs]}")
        logger.info(f' : {best_imp_idx + 1} (AUC={best_imp_auc:.4f})')
        for model_name in Config.MODELS.keys():
            model_params = {}
            first_imp_params = imputation_results[0].get('best_params', {}).get(model_name, {})
            if not first_imp_params:
                continue
            for param_name in first_imp_params.keys():
                param_values = []
                for imp_result in imputation_results:
                    if model_name in imp_result.get('best_params', {}):
                        value = imp_result['best_params'][model_name].get(param_name)
                        if value is not None:
                            param_values.append(value)
                if not param_values:
                    continue
                counter = Counter(param_values)
                (most_common_value, count) = counter.most_common(1)[0]
                if count >= MODAL_THRESHOLD:
                    selected_value = most_common_value
                    strategy = 'message_5bb05c152e'
                else:
                    best_imp_params = imputation_results[best_imp_idx].get('best_params', {}).get(model_name, {})
                    selected_value = best_imp_params.get(param_name, most_common_value)
                    strategy = f'AUC{best_imp_idx + 1}'
                model_params[param_name] = selected_value
            consensus_params[model_name] = model_params
            logger.info(f'      {model_name}: {len(model_params)} ')
        return {'consensus_features': consensus_features, 'consensus_params': consensus_params, 'feature_counts': feature_counts, 'best_imputation_idx': best_imp_idx, 'n_imputations': n_imputations}
logger.info('Part4')
logger.info('message_d0fe61bf11')
logger.info('Bootstrap CI+')
logger.info('ID')
logger.info("Rubin's Rules")
logger.info('message_bad39a9143')
