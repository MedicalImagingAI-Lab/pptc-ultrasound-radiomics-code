#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from radiomics_final_model import *
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
os.makedirs(temp_dir, exist_ok=True)
os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['JOBLIB_TEMP_FOLDER'] = temp_dir

class DeLongTest:

    @staticmethod
    def compute_midrank(x):
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N, dtype=np.float64)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1)
            i = j
        T2 = np.empty(N, dtype=np.float64)
        T2[J] = T + 1
        return T2

    @staticmethod
    def fastDeLong(predictions_sorted_transposed, label_1_count):
        m = label_1_count
        n = predictions_sorted_transposed.shape[1] - m
        positive_examples = predictions_sorted_transposed[:, :m]
        negative_examples = predictions_sorted_transposed[:, m:]
        k = predictions_sorted_transposed.shape[0]
        tx = np.empty([k, m], dtype=np.float64)
        ty = np.empty([k, n], dtype=np.float64)
        tz = np.empty([k, m + n], dtype=np.float64)
        for r in range(k):
            tx[r, :] = DeLongTest.compute_midrank(positive_examples[r, :])
            ty[r, :] = DeLongTest.compute_midrank(negative_examples[r, :])
            tz[r, :] = DeLongTest.compute_midrank(predictions_sorted_transposed[r, :])
        aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
        v01 = (tz[:, :m] - tx[:, :]) / n
        v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
        sx = np.cov(v01)
        sy = np.cov(v10)
        delongcov = sx / m + sy / n
        return (aucs, delongcov)

    @staticmethod
    def calc_pvalue(aucs, sigma):
        l = np.array([[1, -1]])
        z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(l, sigma), l.T))
        return np.log10(2) + scipy.stats.norm.logsf(z, loc=0, scale=1) / np.log(10)

    @staticmethod
    def compute_ground_truth_statistics(ground_truth):
        assert np.array_equal(np.unique(ground_truth), [0, 1])
        order = (-ground_truth).argsort()
        label_1_count = int(ground_truth.sum())
        return (order, label_1_count)

    @staticmethod
    def delong_roc_test(ground_truth, predictions_one, predictions_two):
        (order, label_1_count) = DeLongTest.compute_ground_truth_statistics(ground_truth)
        predictions_sorted_transposed = np.vstack((predictions_one, predictions_two))[:, order]
        (aucs, delongcov) = DeLongTest.fastDeLong(predictions_sorted_transposed, label_1_count)
        if np.isnan(delongcov).any() or np.isinf(delongcov).any():
            return {'log10_p_value': np.nan, 'p_value': np.nan, 'auc1': aucs[0], 'auc2': aucs[1]}
        log10_p_value = DeLongTest.calc_pvalue(aucs, delongcov)[0, 0]
        p_value = 10 ** log10_p_value
        return {'log10_p_value': log10_p_value, 'p_value': p_value, 'auc1': aucs[0], 'auc2': aucs[1]}

class ReclassificationMetrics:

    @staticmethod
    def calculate_idi(y_true, pred_proba_old, pred_proba_new):
        y_true = np.array(y_true)
        pred_proba_old = np.array(pred_proba_old)
        pred_proba_new = np.array(pred_proba_new)
        event_mask = y_true == 1
        nonevent_mask = y_true == 0
        P_new_event = np.mean(pred_proba_new[event_mask])
        P_old_event = np.mean(pred_proba_old[event_mask])
        IS_event = P_new_event - P_old_event
        P_new_nonevent = np.mean(pred_proba_new[nonevent_mask])
        P_old_nonevent = np.mean(pred_proba_old[nonevent_mask])
        IS_nonevent = P_new_nonevent - P_old_nonevent
        idi = IS_event - IS_nonevent
        return {'IDI': idi, 'IS_event': IS_event, 'IS_nonevent': IS_nonevent, 'P_new_event': P_new_event, 'P_old_event': P_old_event, 'P_new_nonevent': P_new_nonevent, 'P_old_nonevent': P_old_nonevent}

    @staticmethod
    def calculate_nri(y_true, pred_proba_old, pred_proba_new, thresholds=None, categories=None):
        y_true = np.array(y_true)
        pred_proba_old = np.array(pred_proba_old)
        pred_proba_new = np.array(pred_proba_new)
        event_mask = y_true == 1
        nonevent_mask = y_true == 0
        if thresholds is None:
            event_up = np.sum((pred_proba_new > pred_proba_old) & event_mask)
            event_down = np.sum((pred_proba_new < pred_proba_old) & event_mask)
            n_events = np.sum(event_mask)
            nonevent_down = np.sum((pred_proba_new < pred_proba_old) & nonevent_mask)
            nonevent_up = np.sum((pred_proba_new > pred_proba_old) & nonevent_mask)
            n_nonevents = np.sum(nonevent_mask)
            nri_event = (event_up - event_down) / n_events if n_events > 0 else 0
            nri_nonevent = (nonevent_down - nonevent_up) / n_nonevents if n_nonevents > 0 else 0
            nri = nri_event + nri_nonevent
            return {'NRI': nri, 'NRI_event': nri_event, 'NRI_nonevent': nri_nonevent, 'event_up': event_up, 'event_down': event_down, 'nonevent_up': nonevent_up, 'nonevent_down': nonevent_down, 'n_events': n_events, 'n_nonevents': n_nonevents, 'type': 'category-free'}
        else:

            def categorize(proba, thresholds):
                cat = np.zeros(len(proba), dtype=int)
                for (i, thresh) in enumerate(thresholds):
                    cat[proba >= thresh] = i + 1
                return cat
            old_cat = categorize(pred_proba_old, thresholds)
            new_cat = categorize(pred_proba_new, thresholds)
            event_up = np.sum((new_cat > old_cat) & event_mask)
            event_down = np.sum((new_cat < old_cat) & event_mask)
            n_events = np.sum(event_mask)
            nonevent_down = np.sum((new_cat < old_cat) & nonevent_mask)
            nonevent_up = np.sum((new_cat > old_cat) & nonevent_mask)
            n_nonevents = np.sum(nonevent_mask)
            nri_event = (event_up - event_down) / n_events if n_events > 0 else 0
            nri_nonevent = (nonevent_down - nonevent_up) / n_nonevents if n_nonevents > 0 else 0
            nri = nri_event + nri_nonevent
            n_categories = len(thresholds) + 1
            if categories is None:
                categories = [f'Cat_{i}' for i in range(n_categories)]
            event_table = np.zeros((n_categories, n_categories), dtype=int)
            for i in range(len(old_cat)):
                if event_mask[i]:
                    event_table[old_cat[i], new_cat[i]] += 1
            nonevent_table = np.zeros((n_categories, n_categories), dtype=int)
            for i in range(len(old_cat)):
                if nonevent_mask[i]:
                    nonevent_table[old_cat[i], new_cat[i]] += 1
            return {'NRI': nri, 'NRI_event': nri_event, 'NRI_nonevent': nri_nonevent, 'event_up': event_up, 'event_down': event_down, 'nonevent_up': nonevent_up, 'nonevent_down': nonevent_down, 'n_events': n_events, 'n_nonevents': n_nonevents, 'event_reclassification_table': event_table, 'nonevent_reclassification_table': nonevent_table, 'categories': categories, 'thresholds': thresholds, 'type': 'category-based'}

class ModelComparisonAnalyzer:

    @staticmethod
    def compare_models_comprehensive(y_true, predictions_dict, baseline_model=None, save_dir=None, dataset_type='Test'):
        if save_dir is None:
            save_dir = Config.OUTPUT_DIRS['metrics']
        logger.info(f"\n{'=' * 80}")
        logger.info(f' ({dataset_type})')
        logger.info(f"{'=' * 80}")
        results = {}
        for class_idx in range(3):
            class_name = f'Class_{class_idx}'
            logger.info(f' : {class_name}')
            y_binary = (y_true == class_idx).astype(int)
            if np.sum(y_binary) == 0 or np.sum(y_binary) == len(y_binary):
                logger.warning(f'  {class_name} ')
                continue
            model_probas = {}
            model_aucs = {}
            for (model_name, pred_data) in predictions_dict.items():
                proba = pred_data['y_pred_proba'][:, class_idx]
                model_probas[model_name] = proba
                try:
                    from sklearn.metrics import roc_auc_score
                    auc = roc_auc_score(y_binary, proba)
                    model_aucs[model_name] = auc
                except:
                    model_aucs[model_name] = np.nan
            if baseline_model is None:
                baseline = min(model_aucs, key=model_aucs.get)
            else:
                baseline = baseline_model
            logger.info(f' : {baseline} (AUC = {model_aucs[baseline]:.3f})')
            logger.info(f' DeLong Test...')
            delong_results = []
            for model_name in model_probas.keys():
                if model_name == baseline:
                    continue
                try:
                    delong_result = DeLongTest.delong_roc_test(y_binary, model_probas[baseline], model_probas[model_name])
                    delong_results.append({'Class': class_name, 'Baseline_Model': baseline, 'Comparison_Model': model_name, 'Baseline_AUC': delong_result['auc1'], 'Comparison_AUC': delong_result['auc2'], 'AUC_Difference': delong_result['auc2'] - delong_result['auc1'], 'p_value': delong_result['p_value'], 'log10_p_value': delong_result['log10_p_value'], 'Significant': 'Yes' if delong_result['p_value'] < 0.05 else 'No'})
                    logger.info(f"    {baseline} vs {model_name}: p = {delong_result['p_value']:.4f}")
                except Exception as e:
                    logger.error(f' DeLong ({baseline} vs {model_name}): {str(e)}')
            logger.info(f' IDI...')
            idi_results = []
            for model_name in model_probas.keys():
                if model_name == baseline:
                    continue
                try:
                    idi_result = ReclassificationMetrics.calculate_idi(y_binary, model_probas[baseline], model_probas[model_name])
                    idi_results.append({'Class': class_name, 'Baseline_Model': baseline, 'New_Model': model_name, 'IDI': idi_result['IDI'], 'IS_event': idi_result['IS_event'], 'IS_nonevent': idi_result['IS_nonevent'], 'P_new_event': idi_result['P_new_event'], 'P_old_event': idi_result['P_old_event'], 'P_new_nonevent': idi_result['P_new_nonevent'], 'P_old_nonevent': idi_result['P_old_nonevent']})
                    logger.info(f"    {baseline} vs {model_name}: IDI = {idi_result['IDI']:.4f}")
                except Exception as e:
                    logger.error(f' IDI ({baseline} vs {model_name}): {str(e)}')
            logger.info(f' NRI (Category-free)...')
            nri_results = []
            for model_name in model_probas.keys():
                if model_name == baseline:
                    continue
                try:
                    nri_result = ReclassificationMetrics.calculate_nri(y_binary, model_probas[baseline], model_probas[model_name], thresholds=None)
                    nri_results.append({'Class': class_name, 'Baseline_Model': baseline, 'New_Model': model_name, 'NRI': nri_result['NRI'], 'NRI_event': nri_result['NRI_event'], 'NRI_nonevent': nri_result['NRI_nonevent'], 'Event_Up': nri_result['event_up'], 'Event_Down': nri_result['event_down'], 'Nonevent_Up': nri_result['nonevent_up'], 'Nonevent_Down': nri_result['nonevent_down'], 'N_Events': nri_result['n_events'], 'N_Nonevents': nri_result['n_nonevents'], 'Type': 'Category-free'})
                    logger.info(f"    {baseline} vs {model_name}: NRI = {nri_result['NRI']:.4f}")
                except Exception as e:
                    logger.error(f' NRI ({baseline} vs {model_name}): {str(e)}')
            results[class_name] = {'delong': delong_results, 'idi': idi_results, 'nri': nri_results}
        logger.info(f' ...')
        all_delong = []
        all_idi = []
        all_nri = []
        for (class_name, class_results) in results.items():
            all_delong.extend(class_results['delong'])
            all_idi.extend(class_results['idi'])
            all_nri.extend(class_results['nri'])
        if all_delong:
            delong_df = pd.DataFrame(all_delong)
            delong_path = os.path.join(save_dir, f'{dataset_type.lower()}_delong_test.xlsx')
            save_excel(delong_df, delong_path)
            logger.info(f' DeLong')
        if all_idi:
            idi_df = pd.DataFrame(all_idi)
            idi_path = os.path.join(save_dir, f'{dataset_type.lower()}_idi.xlsx')
            save_excel(idi_df, idi_path)
            logger.info(f' IDI')
        if all_nri:
            nri_df = pd.DataFrame(all_nri)
            nri_path = os.path.join(save_dir, f'{dataset_type.lower()}_nri.xlsx')
            save_excel(nri_df, nri_path)
            logger.info(f' NRI')
        logger.info(f' ')
        return results

class CVDetailedMetricsSaver:

    @staticmethod
    def save_fold_detailed_metrics(fold_result, save_dir, fold_id):
        if 'train_metrics_with_ci' in fold_result:
            train_metrics = []
            for (model_name, metrics) in fold_result['train_metrics_with_ci'].items():
                for (metric_name, values) in metrics.items():
                    if isinstance(values, dict):
                        train_metrics.append({'Fold': fold_id, 'Model': model_name, 'Metric': metric_name, 'Mean': values.get('mean', np.nan), 'Std': values.get('std', np.nan), 'CI_Lower': values.get('ci_lower', np.nan), 'CI_Upper': values.get('ci_upper', np.nan), 'Dataset': 'Train'})
            if train_metrics:
                train_df = pd.DataFrame(train_metrics)
                train_path = os.path.join(save_dir, f'fold{fold_id}_train_metrics.xlsx')
                save_excel(train_df, train_path)
        if 'val_metrics_with_ci' in fold_result:
            val_metrics = []
            for (model_name, metrics) in fold_result['val_metrics_with_ci'].items():
                for (metric_name, values) in metrics.items():
                    if isinstance(values, dict):
                        val_metrics.append({'Fold': fold_id, 'Model': model_name, 'Metric': metric_name, 'Mean': values.get('mean', np.nan), 'Std': values.get('std', np.nan), 'CI_Lower': values.get('ci_lower', np.nan), 'CI_Upper': values.get('ci_upper', np.nan), 'Dataset': 'Validation'})
            if val_metrics:
                val_df = pd.DataFrame(val_metrics)
                val_path = os.path.join(save_dir, f'fold{fold_id}_validation_metrics.xlsx')
                save_excel(val_df, val_path)

def save_cv_detailed_metrics(fold_results, save_dir):
    logger.info(f' CV...')
    for fold_result in fold_results:
        fold_id = fold_result['fold_id']
        CVDetailedMetricsSaver.save_fold_detailed_metrics(fold_result, save_dir, fold_id)
    all_train_metrics = []
    for fold_result in fold_results:
        fold_id = fold_result['fold_id']
        if 'train_metrics_with_ci' in fold_result:
            for (model_name, metrics) in fold_result['train_metrics_with_ci'].items():
                for (metric_name, values) in metrics.items():
                    if isinstance(values, dict):
                        all_train_metrics.append({'Fold': fold_id, 'Model': model_name, 'Metric': metric_name, 'Mean': values.get('mean', np.nan), 'Std': values.get('std', np.nan), 'CI_Lower': values.get('ci_lower', np.nan), 'CI_Upper': values.get('ci_upper', np.nan), 'CI_Width': values.get('ci_width', np.nan), 'Dataset': 'CV_Train'})
    if all_train_metrics:
        train_df = pd.DataFrame(all_train_metrics)
        save_excel(train_df, os.path.join(save_dir, 'cv_train_metrics_all.xlsx'))
    all_val_metrics = []
    for fold_result in fold_results:
        fold_id = fold_result['fold_id']
        if 'val_metrics_with_ci' in fold_result:
            for (model_name, metrics) in fold_result['val_metrics_with_ci'].items():
                for (metric_name, values) in metrics.items():
                    if isinstance(values, dict):
                        all_val_metrics.append({'Fold': fold_id, 'Model': model_name, 'Metric': metric_name, 'Mean': values.get('mean', np.nan), 'Std': values.get('std', np.nan), 'CI_Lower': values.get('ci_lower', np.nan), 'CI_Upper': values.get('ci_upper', np.nan), 'CI_Width': values.get('ci_width', np.nan), 'Dataset': 'CV_Validation'})
    if all_val_metrics:
        val_df = pd.DataFrame(all_val_metrics)
        save_excel(val_df, os.path.join(save_dir, 'cv_validation_metrics_all.xlsx'))
    cv_summary = []
    for model_name in Config.MODELS.keys():
        for metric_name in ['Macro_AUC', 'Macro_Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'Macro_Specificity']:
            train_values = [fold['train_metrics_with_ci'][model_name][metric_name]['mean'] for fold in fold_results if 'train_metrics_with_ci' in fold and model_name in fold['train_metrics_with_ci'] and (metric_name in fold['train_metrics_with_ci'][model_name])]
            if train_values:
                cv_summary.append({'Model': model_name, 'Metric': metric_name, 'Dataset': 'CV_Train', 'Mean_Across_Folds': np.mean(train_values), 'Std_Across_Folds': np.std(train_values, ddof=1) if len(train_values) > 1 else 0, 'Min': np.min(train_values), 'Max': np.max(train_values), 'N_Folds': len(train_values)})
            val_values = [fold['val_metrics_with_ci'][model_name][metric_name]['mean'] for fold in fold_results if 'val_metrics_with_ci' in fold and model_name in fold['val_metrics_with_ci'] and (metric_name in fold['val_metrics_with_ci'][model_name])]
            if val_values:
                cv_summary.append({'Model': model_name, 'Metric': metric_name, 'Dataset': 'CV_Validation', 'Mean_Across_Folds': np.mean(val_values), 'Std_Across_Folds': np.std(val_values, ddof=1) if len(val_values) > 1 else 0, 'Min': np.min(val_values), 'Max': np.max(val_values), 'N_Folds': len(val_values)})
    if cv_summary:
        cv_summary_df = pd.DataFrame(cv_summary)
        save_excel(cv_summary_df, os.path.join(save_dir, 'cv_summary_across_folds.xlsx'))
    logger.info(f' CV')

def save_final_metrics_detailed(metrics_dict, save_dir, dataset_type):
    all_metrics = []
    for (model_name, metrics) in metrics_dict.items():
        for (metric_name, values) in metrics.items():
            if isinstance(values, dict):
                all_metrics.append({'Model': model_name, 'Metric': metric_name, 'Mean': values.get('mean', np.nan), 'Std': values.get('std', np.nan), 'CI_Lower': values.get('ci_lower', np.nan), 'CI_Upper': values.get('ci_upper', np.nan), 'CI_Width': values.get('ci_width', np.nan), 'Dataset': dataset_type})
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        filename = f'{dataset_type.lower()}_metrics_all.xlsx'
        save_excel(df, os.path.join(save_dir, filename))
        logger.info(f' {dataset_type} ')

def extract_cv_consensus(fold_results):
    logger.info(f"\n{'=' * 80}")
    logger.info(f'CVFoldCV')
    logger.info(f"{'=' * 80}")
    n_folds = len(fold_results)
    logger.info(f' 1. CV5')
    feature_counts = {}
    for fold_result in fold_results:
        for feat in fold_result.get('selected_features', []):
            feature_counts[feat] = feature_counts.get(feat, 0) + 1
    threshold = max(1, int(n_folds * Config.FEATURE_CONSENSUS_THRESHOLD))
    consensus_features = [feat for (feat, count) in feature_counts.items() if count >= threshold]
    logger.info(f' fold:')
    for i in range(n_folds, 0, -1):
        feats = [f for (f, c) in feature_counts.items() if c == i]
        if feats:
            logger.info(f'    {i}/{n_folds}: {len(feats)} ')
    logger.info(f' CV: {len(consensus_features)} ')
    logger.info(f' : {Config.FEATURE_CONSENSUS_THRESHOLD * 100:.0f}% = {threshold}/{n_folds} ')
    if feature_counts:
        stability_df = pd.DataFrame([{'Feature': feat, 'Frequency': f'{count}/{n_folds}', 'Count': count, 'Percentage': f'{count / n_folds * 100:.0f}%', 'IsConsensus': 'Yes' if count >= threshold else 'No'} for (feat, count) in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)])
        save_excel(stability_df, os.path.join(Config.OUTPUT_DIRS['feature_selection'], 'cv_feature_stability_report.xlsx'))
        logger.info(f' ')
    logger.info(f' 2. CV5')
    consensus_params = {}
    MODAL_THRESHOLD = max(2, int(n_folds * 0.4))
    for model_name in Config.MODELS.keys():
        logger.info(f'\n  {model_name}:')
        model_fold_aucs = []
        for fold_result in fold_results:
            if model_name in fold_result.get('val_metrics_with_ci', {}):
                auc = fold_result['val_metrics_with_ci'][model_name].get('Macro_AUC', {}).get('mean', 0)
            else:
                auc = 0
            model_fold_aucs.append(auc)
        model_best_fold_idx = model_fold_aucs.index(max(model_fold_aucs))
        model_best_fold_auc = model_fold_aucs[model_best_fold_idx]
        logger.info(f" foldAUC: {[f'{auc:.4f}' for auc in model_fold_aucs]}")
        logger.info(f' fold: Fold {model_best_fold_idx + 1} (AUC={model_best_fold_auc:.4f})')
        model_params = {}
        first_fold_params = fold_results[0].get('best_params', {}).get(model_name, {})
        if not first_fold_params:
            logger.warning(f' ')
            continue
        for param_name in first_fold_params.keys():
            param_values = []
            for fold_result in fold_results:
                if model_name in fold_result.get('best_params', {}):
                    value = fold_result['best_params'][model_name].get(param_name)
                    if value is not None:
                        param_values.append(value)
            if not param_values:
                continue
            counter = Counter(param_values)
            (most_common_value, count) = counter.most_common(1)[0]
            if count >= MODAL_THRESHOLD:
                selected_value = most_common_value
                logger.info(f'      {param_name}: {selected_value} (, {count}/{n_folds})')
            else:
                best_fold_params = fold_results[model_best_fold_idx].get('best_params', {}).get(model_name, {})
                selected_value = best_fold_params.get(param_name, most_common_value)
                logger.info(f'      {param_name}: {selected_value} (AUC fold)')
            model_params[param_name] = selected_value
        consensus_params[model_name] = model_params
    params_data = []
    for (model_name, params) in consensus_params.items():
        for (param_name, param_value) in params.items():
            params_data.append({'Model': model_name, 'Parameter': param_name, 'Consensus_Value': str(param_value), 'Source': f'CV Consensus (5-fold {Config.N_IMPUTATIONS}-imputation)'})
    if params_data:
        params_df = pd.DataFrame(params_data)
        save_excel(params_df, os.path.join(Config.OUTPUT_DIRS['metrics'], 'cv_consensus_params.xlsx'))
        logger.info(f' ')
    logger.info(f"\n{'=' * 80}")
    logger.info(f' ')
    logger.info(f' Fold: {Config.N_IMPUTATIONS} fold')
    logger.info(f' Fold: {n_folds}fold CV')
    logger.info(f' : {len(consensus_features)}, {len(consensus_params)} ')
    logger.info(f"{'=' * 80}")
    return (consensus_features, consensus_params)

def main(train_path, test_path, X_train_scaled=None):
    start_time = time.time()
    logger.info(f"\n{'=' * 80}")
    logger.info(f' - ')
    logger.info(f"{'=' * 80}")
    logger.info(f": {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"\n{'=' * 80}")
    logger.info(f'1: ')
    logger.info(f"{'=' * 80}")
    try:
        train_data = pd.read_excel(train_path)
        test_data = pd.read_excel(test_path)
    except Exception as e:
        logger.error(f' : {str(e)}')
        raise
    logger.info(f': {train_data.shape}')
    logger.info(f': {test_data.shape}')
    X_train = train_data.iloc[:, :-1]
    y_train = train_data.iloc[:, -1].values
    X_test = test_data.iloc[:, :-1]
    y_test = test_data.iloc[:, -1].values
    logger.info(f' :')
    logger.info(f' : {Counter(y_train)}')
    logger.info(f' : {Counter(y_test)}')
    feature_cols = X_train.columns[1:]
    center_col = getattr(Config, 'CENTER_COL', 'center')
    if center_col in feature_cols:
        feature_cols = [c for c in feature_cols if c != center_col]
    continuous_vars = []
    categorical_vars = []
    for col in feature_cols:
        unique_values = X_train[col].nunique()
        if unique_values <= 2:
            categorical_vars.append(col)
        else:
            continuous_vars.append(col)
    var_types = {'continuous': continuous_vars, 'categorical': categorical_vars}
    logger.info(f' :')
    logger.info(f' : {len(continuous_vars)} ')
    logger.info(f' : {len(categorical_vars)} ')
    logger.info(f"\n{'=' * 80}")
    logger.info(f'2: 5')
    logger.info(f"{'=' * 80}")
    cv_manager = CVManager(n_splits=Config.N_SPLITS, random_state=Config.RANDOM_STATE)
    fold_results = cv_manager.run_cv(X_train, y_train, var_types)
    save_cv_detailed_metrics(fold_results, Config.OUTPUT_DIRS['metrics'])
    logger.info(f"\n{'=' * 80}")
    logger.info(f'CV')
    logger.info(f"{'=' * 80}")
    for (i, fold) in enumerate(fold_results, 1):
        fold_aucs = []
        for model_name in Config.MODELS.keys():
            if model_name in fold['val_metrics_with_ci']:
                auc = fold['val_metrics_with_ci'][model_name].get('Macro_AUC', {}).get('mean', 0)
                fold_aucs.append(auc)
        if fold_aucs:
            logger.info(f'  Fold {i}: Macro-AUC = {np.mean(fold_aucs):.4f}')
    '+ AUC 1. radiomics_workflow.py 880-936 2.'
    '+ AUC - 5AUCfold - fold 1. radiomics_workflow.py 880-936 2.'
    logger.info(f"\n{'=' * 80}")
    logger.info(f' ')
    logger.info(f"{'=' * 80}")
    logger.info(f' + AUC')
    logger.info(f' - 152')
    logger.info(f' - 25AUCfold')
    logger.info(f' - fold')
    logger.info(f' - GridSearch')
    logger.info(f' - ')
    logger.info(f' ')
    best_params_dict = {}
    MODAL_THRESHOLD = 2
    for model_name in Config.MODELS.keys():
        logger.info(f"\n{'message_4264a8c1c6' * 60}")
        logger.info(f'  {model_name} ')
        logger.info(f"{'message_4264a8c1c6' * 60}")
        model_fold_aucs = []
        for (fold_idx, fold) in enumerate(fold_results):
            if model_name in fold.get('val_metrics_with_ci', {}):
                auc = fold['val_metrics_with_ci'][model_name].get('Macro_AUC', {}).get('mean', 0)
            else:
                auc = 0
            model_fold_aucs.append(auc)
        model_best_fold_idx = model_fold_aucs.index(max(model_fold_aucs))
        model_best_fold_auc = model_fold_aucs[model_best_fold_idx]
        logger.info(f" foldAUC: {[f'{auc:.4f}' for auc in model_fold_aucs]}")
        logger.info(f' fold: Fold {model_best_fold_idx + 1} (AUC={model_best_fold_auc:.4f})')
        model_params = {}
        param_selection_log = {}
        first_fold_params = fold_results[0].get('best_params', {}).get(model_name, {})
        if not first_fold_params:
            logger.warning(f' {model_name} ')
            continue
        for param_name in first_fold_params.keys():
            param_values = []
            for (fold_idx, fold) in enumerate(fold_results):
                if model_name in fold.get('best_params', {}):
                    value = fold['best_params'][model_name].get(param_name)
                    if value is not None:
                        param_values.append(value)
            if not param_values:
                continue
            counter = Counter(param_values)
            (most_common_value, count) = counter.most_common(1)[0]
            stability = count / len(param_values) * 100
            if count >= MODAL_THRESHOLD:
                selected_value = most_common_value
                strategy = 'message_5bb05c152e'
                model_params[param_name] = selected_value
                param_selection_log[param_name] = {'strategy': strategy, 'value': selected_value, 'count': count, 'stability': stability, 'all_values': param_values}
                logger.info(f'\n    {param_name}:')
                logger.info(f' 5: {param_values}')
                logger.info(f' : {selected_value} ({count}/{len(param_values)}, {stability:.0f}%)')
            else:
                model_best_fold_params = fold_results[model_best_fold_idx].get('best_params', {}).get(model_name, {})
                selected_value = model_best_fold_params.get(param_name, most_common_value)
                strategy = 'AUC fold'
                model_params[param_name] = selected_value
                param_selection_log[param_name] = {'strategy': strategy, 'value': selected_value, 'best_fold': model_best_fold_idx + 1, 'best_fold_auc': model_best_fold_auc, 'stability': stability, 'all_values': param_values}
                logger.info(f'\n    {param_name}:')
                logger.info(f' 5: {param_values}')
                logger.info(f' ({count}, {stability:.0f}%)')
                logger.info(f' Fold {model_best_fold_idx + 1} = {selected_value}')
                logger.info(f' (Fold {model_best_fold_idx + 1}AUC={model_best_fold_auc:.4f})')
        best_params_dict[model_name] = model_params
        modal_count = sum((1 for log in param_selection_log.values() if log['strategy'] == 'message_5bb05c152e'))
        auc_count = sum((1 for log in param_selection_log.values() if log['strategy'] == 'AUC fold'))
        logger.info(f' : {model_params}')
        logger.info(f' : {modal_count}, AUC{auc_count}')
    logger.info(f"\n{'=' * 80}")
    logger.info(f' ')
    logger.info(f"{'=' * 80}")
    logger.info(f"\n{'=' * 80}")
    logger.info(f'3: ')
    logger.info(f"{'=' * 80}")
    if Config.FULLTRAIN_STRATEGY == 'use_cv_consensus':
        logger.info(': CV')
        logger.info('- : CV')
        logger.info('- : CVAUC fold')
        logger.info('- : CV')
        logger.info('- : Nature/Radiology')
        (consensus_features, consensus_params) = extract_cv_consensus(fold_results)
        trainer = FullTrainModelTrainer()
        train_results = trainer.train_with_consensus(X_train, y_train, var_types, consensus_features=consensus_features, consensus_params=consensus_params)
    elif Config.FULLTRAIN_STRATEGY == 'refit_all':
        logger.info(': GridSearch')
        logger.info('message_813c7d9879')
        logger.info('message_7b4cd979d5')
        logger.info('- : n>500')
        params_to_use = None
        trainer = FullTrainModelTrainer()
        train_results = trainer.train(X_train, y_train, var_types, params_to_use)
    elif Config.FULLTRAIN_STRATEGY == 'use_cv_mode':
        logger.info(': CV')
        logger.info('- : LASSO')
        logger.info('- : CV')
        logger.info('message_13dd3d177a')
        params_to_use = best_params_dict
        trainer = FullTrainModelTrainer()
        train_results = trainer.train(X_train, y_train, var_types, params_to_use)
    else:
        logger.warning(f' : {Config.FULLTRAIN_STRATEGY} ')
        (consensus_features, consensus_params) = extract_cv_consensus(fold_results)
        trainer = FullTrainModelTrainer()
        train_results = trainer.train_with_consensus(X_train, y_train, var_types, consensus_features, consensus_params)
    save_final_metrics_detailed(train_results['train_metrics_with_ci'], Config.OUTPUT_DIRS['metrics'], 'FullTrain')
    logger.info(f"\n{'=' * 80}")
    logger.info(f'4: ')
    logger.info(f"{'=' * 80}")
    test_results = trainer.predict(X_test, y_test)
    save_final_metrics_detailed(test_results['test_metrics_with_ci'], Config.OUTPUT_DIRS['metrics'], 'Test')
    logger.info('Step 5: performance summary')
    logger.info('=' * 80)
    logger.info('Independent test-set Macro-AUC:')
    for model_name, metrics in test_results['test_metrics_with_ci'].items():
        if 'Macro_AUC' in metrics:
            auc_mean = metrics['Macro_AUC']['mean']
            auc_ci_lower = metrics['Macro_AUC']['ci_lower']
            auc_ci_upper = metrics['Macro_AUC']['ci_upper']
            logger.info(f'  {model_name}: {auc_mean:.3f} (95% CI: {auc_ci_lower:.3f}-{auc_ci_upper:.3f})')
    elapsed_time = time.time() - start_time
    elapsed_minutes = int(elapsed_time // 60)
    elapsed_seconds = int(elapsed_time % 60)
    logger.info('=' * 80)
    logger.info('Pipeline completed successfully.')
    logger.info(f'Elapsed time: {elapsed_minutes} min {elapsed_seconds} sec')
    logger.info(f"Outputs saved to: {Config.OUTPUT_DIRS['base']}")
    logger.info('=' * 80)


logger.info('Part7 loaded: workflow integration and metric export')
