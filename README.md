# Radiomics Feature Extraction and Modeling Code

This repository contains the custom code used for radiomics feature extraction, feature selection, model training, cross-validation, independent test-set evaluation, and model export.

The release version is limited to the analysis code needed to reproduce the reported modeling workflow. Patient-level data, medical images, masks, trained model files, runtime logs, intermediate tables, and manuscript-unreported visualization scripts are not included.

## Files to Upload

```text
.
|-- extract_radiomics_features.py      # 2D PyRadiomics feature extraction from paired NIfTI images and masks
|-- run_radiomics_modeling.py          # Command-line entry point for model training and test-set evaluation
|-- radiomics_config.py                # Global configuration, model grids, random seed, output paths, logging, and IO helpers
|-- radiomics_preprocessing.py         # Data loading support, variable typing, standardization, and optional imputation
|-- radiomics_feature_selection.py     # Spearman filtering, univariate screening, and LASSO-based feature selection
|-- radiomics_cross_validation.py      # Stratified cross-validation, model tuning, fold-level metrics, and bootstrap CIs
|-- radiomics_final_model.py           # Final model fitting, prediction, model export, and independent test-set metrics
|-- radiomics_workflow.py              # End-to-end workflow orchestration and metric-table export
|-- requirements.txt                   # Python package requirements
|-- LICENSE                            # MIT license for reuse of the released code
|-- CODE_AVAILABILITY.md               # Suggested manuscript wording
|-- data/README.md                     # Placeholder explaining that patient-level data are not included
`-- .gitignore                         # Excludes data, outputs, caches, logs, and local IDE files
```

## Input Data

The modeling pipeline expects Excel files with this layout:

1. The first column is the case identifier.
2. Feature columns are placed between the ID column and the label column.
3. The final column is the class label.
4. If a `center` column is present, it is used only for stratified splitting and is removed before model fitting.
5. Training and test files must have the same feature columns.

Patient-level data are not included in this repository because the study data are subject to institutional ethics and privacy restrictions.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux or macOS users should activate the environment with `source .venv/bin/activate`.

## Feature Extraction

Example command:

```bash
python extract_radiomics_features.py \
  --image-dir data/images \
  --mask-dir data/masks \
  --output outputs/features.xlsx \
  --label 1 \
  --bin-width 16 \
  --log-sigma 1 2 3 \
  --resample \
  --spacing 1 1 \
  --rescale-to-255
```

Implemented extraction settings:

- PyRadiomics feature classes: `shape2D`, `firstorder`, `glcm`, `glrlm`, `glszm`, `gldm`, `ngtdm`
- Image types: `Original`, `Wavelet`, and `LoG`
- Fixed bin width discretization
- True 2D extraction with `force2D=True`
- Optional in-plane resampling
- Optional local percentile clipping and 0-255 rescaling
- ROI bounding-box cropping with configurable margin

## Model Training and Evaluation

Example command:

```bash
python run_radiomics_modeling.py \
  --train data/train.xlsx \
  --test data/test.xlsx \
  --output-dir outputs \
  --n-splits 5 \
  --lasso-cv-folds 5 \
  --n-bootstrap 1000 \
  --fulltrain-strategy use_cv_consensus
```

Main workflow:

1. Load training and independent test Excel files.
2. Identify continuous and categorical variables.
3. Run stratified cross-validation on the training cohort.
4. Apply preprocessing and feature selection within training folds.
5. Train candidate machine-learning classifiers.
6. Select final features and model parameters using the configured strategy.
7. Fit final models on the training cohort.
8. Evaluate models on the independent test cohort.
9. Save selected features, predictions, trained models, and metric tables.

## Leakage Control

The default final model strategy is `use_cv_consensus`. In this mode, final features and hyperparameters are derived from cross-validation fold results rather than being re-selected on the full training cohort. This is preferable for small radiomics datasets because it reduces optimistic bias from feature-selection reuse.

The alternative `refit_all` and `use_cv_mode` options are retained for sensitivity analyses but should be reported cautiously because they can introduce mild information leakage if validation-fold information is reused during final feature selection.

## Outputs

The output directory contains:

- `models/`: trained model files
- `metrics/`: cross-validation, final training, and test-set metric tables
- `predictions/`: per-case predicted labels and class probabilities
- `feature_selection/`: selected feature lists and intermediate feature-selection tables
- `data_processed/`: preprocessing outputs and scalers
- `logs/`: runtime logs

Generated outputs are intentionally excluded from version control.

## Reproducibility Notes

- Random seeds are controlled by `Config.RANDOM_STATE`.
- Preprocessing, imputation, feature selection, and model fitting should be run only on the training cohort before independent test-set evaluation.
- External users should record the PyRadiomics, SimpleITK, scikit-learn, xgboost, numpy, scipy, and pandas versions used for the final run.
