#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from radiomics_cross_validation import *
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir

class FullTrainModelTrainer:

    def __init__(self):
        self.models = {}
        self.selected_features = []
        self.preprocessor = None
        self.imputer = None
        self.id_col_name = None
        self.selector = None
        self.intermediate_data = {}
        self.models_list = []
        self.preprocessors_list = []
        self.selectors_list = []
        self.selected_features_list = []

    def train(self, X_train, y_train, var_types, best_params_dict=None):
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ')
        logger.info(f"{'=' * 80}")
        self.id_col_name = X_train.columns[0]
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_train.columns:
            X_train = X_train.drop(columns=[center_col])
        if Config.USE_IMPUTATION:
            logger.info(f' 1. - M={Config.N_IMPUTATIONS}')
            self.imputer = PMMImputer(n_imputations=Config.N_IMPUTATIONS, max_iter=Config.MAX_ITER, random_state=Config.RANDOM_STATE)
            train_imputed_list = self.imputer.fit_transform(X_train, stage='fulltrain')
        else:
            train_imputed_list = [X_train]
        imputation_results = []
        for (imp_id, X_train_imp) in enumerate(train_imputed_list, 1):
            if Config.USE_IMPUTATION:
                logger.info(f"\n{'=' * 60}")
                logger.info(f' {imp_id}/{len(train_imputed_list)}')
                logger.info(f"{'=' * 60}")
            imp_result = self._train_single_imputation(X_train_imp, y_train, var_types, best_params_dict, imp_id)
            imputation_results.append(imp_result)
            self.models_list.append(imp_result['models'])
            self.preprocessors_list.append(imp_result['preprocessor'])
            self.selectors_list.append(imp_result['selector'])
            self.selected_features_list.append(imp_result['selected_features'])
        if len(imputation_results) > 1:
            logger.info(f" Rubin's Rules{len(imputation_results)}...")
            train_metrics_list = [r['train_metrics_with_ci'] for r in imputation_results]
            train_metrics_with_ci = {}
            for model_name in Config.MODELS.keys():
                model_metrics_list = [m[model_name] for m in train_metrics_list if model_name in m]
                if model_metrics_list:
                    train_metrics_with_ci[model_name] = RubinsRules.pool_metrics_with_ci(model_metrics_list)
            proba_list = [r['train_pred_proba'] for r in imputation_results]
            train_pred_proba = RubinsRules.pool_predictions(proba_list)
            train_predictions = imputation_results[0]['train_predictions']
            self.models = imputation_results[0]['models']
            self.selected_features = imputation_results[0]['selected_features']
            self.preprocessor = imputation_results[0]['preprocessor']
            self.selector = imputation_results[0]['selector']
        else:
            result = imputation_results[0]
            self.models = result['models']
            self.selected_features = result['selected_features']
            self.preprocessor = result['preprocessor']
            self.selector = result['selector']
            train_metrics_with_ci = result['train_metrics_with_ci']
            train_pred_proba = result['train_pred_proba']
            train_predictions = result['train_predictions']
        logger.info(f' ID...')
        train_ids = X_train.iloc[:, 0].tolist()
        for model_name in Config.MODELS.keys():
            pred_df = pd.DataFrame({'ID': train_ids, 'True_Label': y_train, 'Predicted_Label': train_predictions[model_name]['y_pred'], 'Prob_Class0': train_predictions[model_name]['y_pred_proba'][:, 0], 'Prob_Class1': train_predictions[model_name]['y_pred_proba'][:, 1], 'Prob_Class2': train_predictions[model_name]['y_pred_proba'][:, 2], 'Model': model_name})
            pred_path = os.path.join(Config.OUTPUT_DIRS['predictions'], f'train_predictions_{model_name}.xlsx')
            save_excel(pred_df, pred_path)
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ')
        logger.info(f' : {len(self.selected_features)}')
        if Config.USE_IMPUTATION:
            logger.info(f' : {len(self.models_list)}')
        logger.info(f"{'=' * 80}")
        return {'models': self.models, 'selected_features': self.selected_features, 'train_metrics_with_ci': train_metrics_with_ci, 'train_pred_proba': train_pred_proba, 'train_predictions': train_predictions, 'imputation_results': imputation_results}

    def train_with_consensus(self, X_train, y_train, var_types, consensus_features, consensus_params):
        logger.info(f"\n{'=' * 80}")
        logger.info(f'CV')
        logger.info(f"{'=' * 80}")
        logger.info(f' : {len(consensus_features)} ')
        logger.info(f' : {len(consensus_params)} ')
        self.id_col_name = X_train.columns[0]
        self.selected_features = consensus_features
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_train.columns:
            X_train = X_train.drop(columns=[center_col])
        if Config.USE_IMPUTATION:
            logger.info(f' 1. - M={Config.N_IMPUTATIONS}')
            self.imputer = PMMImputer(n_imputations=Config.N_IMPUTATIONS, max_iter=Config.MAX_ITER, random_state=Config.RANDOM_STATE)
            train_imputed_list = self.imputer.fit_transform(X_train, stage='fulltrain')
        else:
            train_imputed_list = [X_train]
        imputation_results = []
        for (imp_id, X_train_imp) in enumerate(train_imputed_list, 1):
            if Config.USE_IMPUTATION:
                logger.info(f' {imp_id}/{len(train_imputed_list)}')
            imp_result = self._train_single_imputation_consensus(X_train_imp, y_train, var_types, consensus_features, consensus_params, imp_id)
            imputation_results.append(imp_result)
            self.models_list.append(imp_result['models'])
            self.preprocessors_list.append(imp_result['preprocessor'])
            self.selectors_list.append(None)
            self.selected_features_list.append(consensus_features)
        if len(imputation_results) > 1:
            logger.info(f" Rubin's Rules{len(imputation_results)}...")
            train_metrics_list = [r['train_metrics_with_ci'] for r in imputation_results]
            train_metrics_with_ci = {}
            for model_name in Config.MODELS.keys():
                model_metrics_list = [m[model_name] for m in train_metrics_list if model_name in m]
                if model_metrics_list:
                    train_metrics_with_ci[model_name] = RubinsRules.pool_metrics_with_ci(model_metrics_list)
            self.models = imputation_results[0]['models']
            self.preprocessor = imputation_results[0]['preprocessor']
            train_predictions = imputation_results[0]['train_predictions']
        else:
            result = imputation_results[0]
            self.models = result['models']
            self.preprocessor = result['preprocessor']
            train_metrics_with_ci = result['train_metrics_with_ci']
            train_predictions = result['train_predictions']
        logger.info(f' ...')
        train_ids = X_train.iloc[:, 0].tolist()
        for model_name in Config.MODELS.keys():
            if model_name in train_predictions:
                pred_df = pd.DataFrame({'ID': train_ids, 'True_Label': y_train, 'Predicted_Label': train_predictions[model_name]['y_pred'], 'Prob_Class0': train_predictions[model_name]['y_pred_proba'][:, 0], 'Prob_Class1': train_predictions[model_name]['y_pred_proba'][:, 1], 'Prob_Class2': train_predictions[model_name]['y_pred_proba'][:, 2], 'Model': model_name, 'Strategy': 'CV_Consensus'})
                pred_path = os.path.join(Config.OUTPUT_DIRS['predictions'], f'train_predictions_{model_name}_consensus.xlsx')
                save_excel(pred_df, pred_path)
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ')
        logger.info(f' : {len(self.selected_features)}CV')
        logger.info(f' : CV')
        logger.info(f"{'=' * 80}")
        return {'models': self.models, 'selected_features': self.selected_features, 'train_metrics_with_ci': train_metrics_with_ci, 'train_predictions': train_predictions, 'y_train': y_train, 'imputation_results': imputation_results}

    def _train_single_imputation_consensus(self, X_train, y_train, var_types, consensus_features, consensus_params, imp_id):
        logger.info(f' 1. CV')
        id_col = X_train.iloc[:, 0]
        if self.id_col_name in X_train.columns:
            available_features = [f for f in consensus_features if f in X_train.columns]
            X_train_consensus = X_train[[self.id_col_name] + available_features]
        else:
            available_features = [f for f in consensus_features if f in X_train.columns[1:]]
            X_train_consensus = pd.concat([X_train.iloc[:, [0]], X_train[available_features]], axis=1)
            X_train_consensus.columns = [self.id_col_name] + available_features
        logger.info(f' : {len(consensus_features)} ')
        logger.info(f' : {len(available_features)} ')
        logger.info(f' 2. ')
        preprocessor = DataPreprocessor(var_types)
        X_train_scaled = preprocessor.fit_transform_standardization(X_train_consensus, fold_id=0, stage='fulltrain_consensus')
        logger.info(f' 3. CV')
        X_train_features = X_train_scaled.iloc[:, 1:]
        models = {}
        train_predictions = {}
        for (model_name, model_config) in Config.MODELS.items():
            logger.info(f'\n  {model_name}:')
            if model_name in consensus_params:
                params = consensus_params[model_name]
                logger.info(f' CV: {params}')
            else:
                params = {k: v[0] if isinstance(v, list) else v for (k, v) in model_config['params'].items()}
                logger.warning(f' ')
            model = model_config['model'](**params)
            model.fit(X_train_features, y_train)
            models[model_name] = model
            y_pred = model.predict(X_train_features)
            y_pred_proba = model.predict_proba(X_train_features)
            train_predictions[model_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba}
            model_filename = f'{model_name}_final_consensus.joblib'
            model_path = os.path.join(Config.OUTPUT_DIRS['models'], model_filename)
            joblib.dump(model, model_path)
            logger.info(f' ')
        logger.info(f' 4. Bootstrap CI')
        train_metrics_with_ci = {}
        for model_name in Config.MODELS.keys():
            if model_name in train_predictions:
                train_metrics_with_ci[model_name] = BootstrapCI.bootstrap_ci(y_train, train_predictions[model_name]['y_pred'], train_predictions[model_name]['y_pred_proba'], n_bootstrap=Config.N_BOOTSTRAP, alpha=Config.BOOTSTRAP_ALPHA, random_state=Config.RANDOM_STATE)
        return {'models': models, 'preprocessor': preprocessor, 'train_metrics_with_ci': train_metrics_with_ci, 'train_predictions': train_predictions}

    def _train_single_imputation(self, X_train, y_train, var_types, best_params_dict, imp_id=1):
        logger.info('\n' + '=' * 80)
        logger.info('message_62fcda1bce')
        logger.info('=' * 80)
        preprocessor = DataPreprocessor(var_types)
        X_train_scaled = preprocessor.fit_transform_standardization(X_train, fold_id=0, stage='fulltrain')
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_train_scaled.columns:
            X_train_scaled = X_train_scaled.drop(columns=[center_col])
        logger.info(f' ...')
        standardized_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], 'fulltrain_step1_standardized_features.xlsx')
        save_excel(X_train_scaled, standardized_path)
        logger.info(f' 3. ')
        if Config.USE_SPEARMAN:
            spearman_filter = SpearmanFilter(threshold=Config.SPEARMAN_THRESHOLD)
            X_train_spearman = spearman_filter.fit_transform(X_train_scaled, y_train, fold_id=0, stage='fulltrain')
            logger.info(f' Spearman...')
            spearman_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], 'fulltrain_step2_spearman_filtered_features.xlsx')
            save_excel(X_train_spearman, spearman_path)
        else:
            logger.info('Spearman')
            X_train_spearman = X_train_scaled
        if Config.USE_UNIVARIATE:
            univariate = UnivariateAnalyzer(p_core=Config.UNIVARIATE_P_CORE, p_candidate=Config.UNIVARIATE_P_CANDIDATE)
            X_train_univariate = univariate.analyze(X_train_spearman, y_train, var_types, fold_id=0, stage='fulltrain')
            logger.info(f' ...')
            univariate_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], 'fulltrain_step3_univariate_filtered_features.xlsx')
            save_excel(X_train_univariate, univariate_path)
        else:
            logger.info('message_6ddc40b9df')
            X_train_univariate = X_train_spearman
        if Config.USE_LASSO:
            lasso = LASSOSelector(lambda_choice=Config.LAMBDA_CHOICE, cv_folds=Config.N_SPLITS, random_state=Config.RANDOM_STATE)
            X_train_lasso = lasso.fit_transform(X_train_univariate, y_train, fold_id=0, stage='fulltrain')
            self.selector = lasso
            lasso_feature_names = X_train_lasso.columns[1:].tolist()
            logger.info(f' LASSO: {lasso_feature_names}')
            logger.info(f' LASSO...')
            if Config.USE_IMPUTATION:
                lasso_filename = f'fulltrain_step4_lasso_selected_features_imputation{imp_id}.xlsx'
            else:
                lasso_filename = 'fulltrain_step4_lasso_selected_features.xlsx'
            lasso_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], lasso_filename)
            save_excel(X_train_lasso, lasso_path)
        else:
            logger.info('LASSO')
            X_train_lasso = X_train_univariate
            self.selector = None
        selected_features = X_train_lasso.columns[1:].tolist()
        logger.info(f' : {len(selected_features)} ')
        feature_df = pd.DataFrame({'Feature': selected_features, 'Rank': np.arange(1, len(selected_features) + 1)})
        feature_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], 'final_selected_features.xlsx')
        save_excel(feature_df, feature_path)
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        logger.info(f' 4. ')
        X_train_features = X_train_lasso.iloc[:, 1:]
        models = {}
        train_predictions = {}
        best_params_fulltrain = {}
        for (model_name, model_config) in Config.MODELS.items():
            logger.info(f' : {model_name}')
            if best_params_dict is None:
                logger.info(f' GridSearch...')
                param_grid = model_config['params']
                inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=Config.RANDOM_STATE)
                grid_search = GridSearchCV(estimator=model_config['model'](), param_grid=param_grid, cv=inner_cv, scoring='roc_auc_ovr', n_jobs=Config.N_JOBS, verbose=0)
                grid_search.fit(X_train_features, y_train)
                params = grid_search.best_params_
                best_params_fulltrain[model_name] = params
                logger.info(f' : {params}')
                logger.info(f' CV AUC: {grid_search.best_score_:.4f}')
                model = grid_search.best_estimator_
            elif best_params_dict and model_name in best_params_dict:
                params = best_params_dict[model_name]
                logger.info(f' : {params}')
                best_params_fulltrain[model_name] = params
                model = model_config['model'](**params)
                model.fit(X_train_features, y_train)
            else:
                params = {k: v[len(v) // 2] if isinstance(v, list) else v for (k, v) in model_config['params'].items()}
                logger.info(f' : {params}')
                best_params_fulltrain[model_name] = params
                model = model_config['model'](**params)
                model.fit(X_train_features, y_train)
            models[model_name] = model
            y_pred = model.predict(X_train_features)
            y_pred_proba = model.predict_proba(X_train_features)
            train_predictions[model_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba}
            if Config.USE_IMPUTATION:
                model_filename = f'{model_name}_final_imputation{imp_id}.joblib'
            else:
                model_filename = f'{model_name}_final.joblib'
            model_path = os.path.join(Config.OUTPUT_DIRS['models'], model_filename)
            joblib.dump(model, model_path)
            logger.info(f' : {model_path}')
        params_data = []
        for (model_name, params) in best_params_fulltrain.items():
            for (param_name, param_value) in params.items():
                params_data.append({'Model': model_name, 'Parameter': param_name, 'Value': str(param_value)})
        if params_data:
            params_df = pd.DataFrame(params_data)
            params_path = os.path.join(Config.OUTPUT_DIRS['metrics'], f'fulltrain_best_params_imputation{imp_id}.xlsx' if Config.USE_IMPUTATION else 'fulltrain_best_params.xlsx')
            save_excel(params_df, params_path)
            logger.info(f' : {params_path}')
        logger.info(f' 5. Bootstrap CI')
        train_metrics_with_ci = {}
        for model_name in Config.MODELS.keys():
            logger.info(f'  {model_name} Bootstrap CI...')
            train_metrics_with_ci[model_name] = BootstrapCI.bootstrap_ci(y_train, train_predictions[model_name]['y_pred'], train_predictions[model_name]['y_pred_proba'], n_bootstrap=Config.N_BOOTSTRAP, alpha=Config.BOOTSTRAP_ALPHA, random_state=Config.RANDOM_STATE)
        return {'models': models, 'selected_features': selected_features, 'preprocessor': preprocessor, 'selector': lasso, 'train_predictions': train_predictions, 'train_metrics_with_ci': train_metrics_with_ci, 'train_pred_proba': train_predictions[list(Config.MODELS.keys())[0]]['y_pred_proba']}

    def predict(self, X_test, y_test):
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ')
        logger.info(f"{'=' * 80}")
        test_id_col_name = X_test.columns[0]
        test_ids = X_test.iloc[:, 0].tolist()
        center_col = getattr(Config, 'CENTER_COL', 'center')
        if center_col in X_test.columns:
            X_test = X_test.drop(columns=[center_col])
        if Config.USE_IMPUTATION and self.imputer is not None:
            logger.info(f' 1. ')
            test_imputed_list = self.imputer.transform(X_test, stage='test')
        else:
            test_imputed_list = [X_test]
        imputation_predictions = []
        for (imp_id, X_test_imp) in enumerate(test_imputed_list):
            if Config.USE_IMPUTATION:
                logger.info(f"\n{'=' * 60}")
                logger.info(f' {imp_id + 1}/{len(test_imputed_list)}')
                logger.info(f"{'=' * 60}")
            if Config.USE_IMPUTATION and len(self.models_list) > imp_id:
                current_models = self.models_list[imp_id]
                current_preprocessor = self.preprocessors_list[imp_id]
                current_selector = self.selectors_list[imp_id]
                current_features = self.selected_features_list[imp_id]
                logger.info(f' {imp_id + 1} ')
            else:
                current_models = self.models
                current_preprocessor = self.preprocessor
                current_selector = self.selector
                current_features = self.selected_features
                logger.info(f' ')
            imp_pred = self._predict_single_imputation(X_test_imp, y_test, imp_id + 1, current_models, current_preprocessor, current_selector, current_features)
            imputation_predictions.append(imp_pred)
        if len(imputation_predictions) > 1:
            logger.info(f" Rubin's Rules{len(imputation_predictions)}...")
            test_metrics_list = [p['test_metrics_with_ci'] for p in imputation_predictions]
            test_metrics_with_ci = {}
            for model_name in Config.MODELS.keys():
                model_metrics_list = [m[model_name] for m in test_metrics_list if model_name in m]
                if model_metrics_list:
                    test_metrics_with_ci[model_name] = RubinsRules.pool_metrics_with_ci(model_metrics_list)
            proba_list = [p['test_pred_proba'] for p in imputation_predictions]
            test_pred_proba = RubinsRules.pool_predictions(proba_list)
            test_predictions = {}
            for model_name in Config.MODELS.keys():
                model_proba_list = [p['test_predictions'][model_name]['y_pred_proba'] for p in imputation_predictions]
                model_proba = np.mean(model_proba_list, axis=0)
                model_pred = np.argmax(model_proba, axis=1)
                test_predictions[model_name] = {'y_pred': model_pred, 'y_pred_proba': model_proba}
        else:
            result = imputation_predictions[0]
            test_predictions = result['test_predictions']
            test_metrics_with_ci = result['test_metrics_with_ci']
            test_pred_proba = result['test_pred_proba']
        logger.info(f' ID...')
        for model_name in Config.MODELS.keys():
            pred_df = pd.DataFrame({'ID': test_ids, 'True_Label': y_test, 'Predicted_Label': test_predictions[model_name]['y_pred'], 'Prob_Class0': test_predictions[model_name]['y_pred_proba'][:, 0], 'Prob_Class1': test_predictions[model_name]['y_pred_proba'][:, 1], 'Prob_Class2': test_predictions[model_name]['y_pred_proba'][:, 2], 'Model': model_name})
            pred_path = os.path.join(Config.OUTPUT_DIRS['predictions'], f'test_predictions_{model_name}.xlsx')
            save_excel(pred_df, pred_path)
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ')
        logger.info(f"{'=' * 80}")
        return {'test_ids': test_ids, 'test_predictions': test_predictions, 'test_metrics_with_ci': test_metrics_with_ci, 'test_pred_proba': test_pred_proba, 'y_test': y_test}

    def _predict_single_imputation(self, X_test, y_test, imp_id, current_models, current_preprocessor, current_selector, current_features):
        use_consensus = hasattr(Config, 'FULLTRAIN_STRATEGY') and Config.FULLTRAIN_STRATEGY == 'use_cv_consensus'
        if use_consensus:
            logger.info('\n' + '=' * 80)
            logger.info(f'Consensus: {imp_id} ')
            logger.info('=' * 80)
            id_col_name = X_test.columns[0]
            available_features = [f for f in current_features if f in X_test.columns]
            missing_features = [f for f in current_features if f not in X_test.columns]
            if missing_features:
                logger.warning(f' {len(missing_features)} ')
                logger.warning(f' : {missing_features[:5]}...')
            logger.info(f' : {len(current_features)} ')
            logger.info(f' : {len(available_features)} ')
            X_test_consensus = X_test[[id_col_name] + available_features]
            consensus_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'test_consensus_features_imp{imp_id}.xlsx' if Config.USE_IMPUTATION else 'test_consensus_features.xlsx')
            save_excel(X_test_consensus, consensus_path)
            logger.info('\n' + '=' * 80)
            logger.info(f'1: {imp_id} ')
            logger.info('=' * 80)
            X_test_scaled = current_preprocessor.transform_standardization(X_test_consensus, stage='test')
            standardized_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'test_step1_standardized_features_imp{imp_id}.xlsx' if Config.USE_IMPUTATION else 'test_step1_standardized_features.xlsx')
            save_excel(X_test_scaled, standardized_path)
            X_test_features = X_test_scaled.iloc[:, 1:]
        else:
            logger.info('\n' + '=' * 80)
            logger.info(f'1: {imp_id} ')
            logger.info('=' * 80)
            X_test_scaled = current_preprocessor.transform_standardization(X_test, stage='test')
            center_col = getattr(Config, 'CENTER_COL', 'center')
            if center_col in X_test_scaled.columns:
                X_test_scaled = X_test_scaled.drop(columns=[center_col])
            standardized_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'test_step1_standardized_features_imp{imp_id}.xlsx' if Config.USE_IMPUTATION else 'test_step1_standardized_features.xlsx')
            save_excel(X_test_scaled, standardized_path)
            id_col_name = X_test_scaled.columns[0]
            logger.info('\n' + '=' * 80)
            logger.info(f'2: Spearman')
            logger.info('=' * 80)
            spearman_kept_features = current_selector.feature_names_ if hasattr(current_selector, 'feature_names_') else []
            if len(spearman_kept_features) > 0:
                test_spearman_cols = [id_col_name] + [f for f in spearman_kept_features if f in X_test_scaled.columns]
                X_test_spearman = X_test_scaled[test_spearman_cols]
            else:
                X_test_spearman = X_test_scaled.copy()
            spearman_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'test_step2_spearman_filtered_features_imp{imp_id}.xlsx' if Config.USE_IMPUTATION else 'test_step2_spearman_filtered_features.xlsx')
            save_excel(X_test_spearman, spearman_path)
            logger.info('\n' + '=' * 80)
            logger.info(f'3: ')
            logger.info('=' * 80)
            if hasattr(current_selector, 'feature_names_'):
                univariate_features = current_selector.feature_names_
                test_univariate_cols = [id_col_name] + [f for f in univariate_features if f in X_test_spearman.columns]
                X_test_univariate = X_test_spearman[test_univariate_cols]
            else:
                X_test_univariate = X_test_spearman.copy()
            univariate_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], f'test_step3_univariate_filtered_features_imp{imp_id}.xlsx' if Config.USE_IMPUTATION else 'test_step3_univariate_filtered_features.xlsx')
            save_excel(X_test_univariate, univariate_path)
            logger.info('\n' + '=' * 80)
            logger.info(f'4: LASSO')
            logger.info('=' * 80)
            test_feature_cols = [id_col_name] + current_features
            X_test_selected = X_test_univariate[[col for col in test_feature_cols if col in X_test_univariate.columns]]
            lasso_filename = f'test_step4_lasso_selected_features_imputation{imp_id}.xlsx'
            lasso_path = os.path.join(Config.OUTPUT_DIRS['feature_selection'], lasso_filename)
            save_excel(X_test_selected, lasso_path)
            X_test_features = X_test_selected.iloc[:, 1:]
        logger.info('\n' + '=' * 80)
        logger.info(f'5: {imp_id} ')
        logger.info('=' * 80)
        test_predictions = {}
        for (model_name, model) in current_models.items():
            y_pred = model.predict(X_test_features)
            y_pred_proba = model.predict_proba(X_test_features)
            test_predictions[model_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba}
        logger.info('\n' + '=' * 80)
        logger.info(f'7: Bootstrap{imp_id} ')
        logger.info('=' * 80)
        test_metrics_with_ci = {}
        for model_name in Config.MODELS.keys():
            logger.info(f'  {model_name} Bootstrap CI...')
            test_metrics_with_ci[model_name] = BootstrapCI.bootstrap_ci(y_test, test_predictions[model_name]['y_pred'], test_predictions[model_name]['y_pred_proba'], n_bootstrap=Config.N_BOOTSTRAP, alpha=Config.BOOTSTRAP_ALPHA, random_state=Config.RANDOM_STATE + 10000 + imp_id)
        return {'test_predictions': test_predictions, 'test_metrics_with_ci': test_metrics_with_ci, 'test_pred_proba': test_predictions[list(Config.MODELS.keys())[0]]['y_pred_proba']}
    logger.info('Part5')
    logger.info('message_3d4cb38d53')
    logger.info('Bootstrap CI')
    logger.info('ID')
    logger.info('Excel')
    logger.info('message_8c96cdf8b5')
    logger.info('LASSO')
    logger.info("Rubin's Rules")
    logger.info('message_f64ad36c10')
    logger.info('ii')
