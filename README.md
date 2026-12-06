# Ultrasound radiomics and deep learning for pediatric papillary thyroid carcinoma

Code for the radiomics and deep learning models in the accompanying manuscript.

## Radiomics

Install \`radiomics/requirements.txt\` and the R package \`glmnet\`. Use Excel tables
with ICC-screened original radiomic features and columns \`Case\`, \`center\`, and
\`target\` (0, 1, or 2).

\`\`\`sh
python radiomics/run_radiomics_modeling.py --train data/train.xlsx --test data/test.xlsx --output-dir outputs/rad --id-col Case --center-col center --target-col target --univariate-alpha 0.10 --stage-data-level none
\`\`\`

## Deep learning

Install \`deep_learning/requirements.txt\`. Set local paths in
\`deep_learning/config.json\`. Use \`train_phase1_tn5000.py\` for pretraining
(environment variables \`TN5000_DATA\`, \`TN5000_INITIAL_WEIGHTS\`, \`TN5000_OUTPUT\`).
The scripts in \`deep_learning/scripts\` include input preparation and fold alignment.

\`\`\`sh
python deep_learning/scripts/train_nested_cv.py --config deep_learning/config.json
\`\`\`

Use \`predict_locked_dl_292.py\` for the expanded external cohort. Set
\`PPTC_WORKSPACE\` to the local study input root and \`PPTC_DL_WEIGHTS\` to the
local TN5000 weights directory. Study inputs and trained weights are required locally.
