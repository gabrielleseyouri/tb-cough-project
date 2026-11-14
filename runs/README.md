# Baseline comparison

## Setup

Results are taken from the saved outputs in [baseline1](../models/baseline1.ipynb), [baseline2](../models/baseline2.ipynb), and [baseline3](../models/baseline3.ipynb). The earlier baseline1 F1/balanced-accuracy run is retained below for a like-objective comparison; its outputs were reviewed before the current accuracy-selected run replaced them. No models were rerun for this report.

All experiments use the same 9,574 QC-usable clips from 1,071 participants: 648 train, 134 validation, 132 test_in, and 157 test_country (Madagascar). TB-positive counts are 151, 31, 32, and 75 respectively. Audio is converted to 16 kHz and 20 MFCCs. Standardization and classifier fitting use train only; parameters and thresholds are selected on validation. All metrics are participant-level.

| Experiment | Participant input | Classifier and selected settings | Selection objective |
|---|---|---|---|
| B1-Accuracy | 40 temporal mean/std features, averaged across clips | Logistic regression: C=0.1, no class weights, threshold=0.60 | Accuracy |
| B1-F1/BA (earlier run) | Same 40 features | Logistic regression: C=0.01, balanced weights, threshold=0.45 | F1 and balanced accuracy independently selected the same configuration |
| B2 | 1,020 padded MFCC coordinates, averaged across clips at each coefficient/time position | Logistic regression: C=0.001, no class weights, threshold=0.25 | F1 |
| B3 | Same 1,020 coordinates as B2 | Random forest: 300 trees, max_depth=8, min_samples_leaf=1, max_features=sqrt, balanced weights, threshold=0.30 | F1 |

B1 caches clip summaries in CSV. B2/B3 share a full, unpadded matrix NPZ cache. For model input, short matrices are right-padded by repeating the last frame to 51 frames; 156 clips were padded. Matrices are flattened in coefficient-major order. Cross-clip averaging remains in B2/B3: temporal coordinates are retained, but individual cough events are still mixed. RF retains StandardScaler for preprocessing/output consistency.

## Representative test results

Accuracy, balanced accuracy (BA), sensitivity, and specificity are percentages. AUROC and positive-class F1 are on a 0-1 scale. Earlier B1-F1/BA F1 values are calculated from its recorded confusion matrices.

| Split | Experiment | Accuracy | BA | AUROC | F1 | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|---:|---:|
| test_in | B1-Accuracy | 73.48 | 48.50 | 0.6519 | 0.0000 | 0.00 | 97.00 |
| test_in | B1-F1/BA | 50.00 | 60.62 | 0.6466 | 0.4407 | 81.25 | 40.00 |
| test_in | B2 | 62.12 | 61.19 | 0.6734 | 0.4318 | 59.38 | 63.00 |
| test_in | B3 | 70.45 | 67.75 | 0.7056 | 0.5063 | 62.50 | 73.00 |
| test_country | B1-Accuracy | 50.32 | 49.02 | 0.5180 | 0.2778 | 20.00 | 78.05 |
| test_country | B1-F1/BA | 49.04 | 50.93 | 0.5146 | 0.6364 | 93.33 | 8.54 |
| test_country | B2 | 52.87 | 54.14 | 0.5608 | 0.6263 | 82.67 | 25.61 |
| test_country | B3 | 52.87 | 53.97 | 0.6010 | 0.6146 | 78.67 | 29.27 |

## Supported conclusions

- **The selection objective changes the error trade-off.** B1-Accuracy misses all 32 positives in test_in despite 73.48% accuracy. B1-F1/BA detects 26/32 but produces 60 false positives among 100 negatives. Accuracy improvement alone is not evidence of better positive detection.
- **Full MFCC coordinates provide a mixed improvement over summaries.** Against B1-F1/BA, B2 increases test_in AUROC from 0.6466 to 0.6734 and specificity from 40.00% to 63.00%, but sensitivity falls from 81.25% to 59.38% and F1 falls slightly. On test_country, AUROC rises from 0.5146 to 0.5608. These are outcomes of separately tuned pipelines, not an isolated causal proof that temporal compression caused the original limitations. B2 selects the smallest searched C, consistent with the importance of strong regularization for its higher-dimensional input.
- **Random forest improves test_in performance on the same inputs.** Relative to B2, B3 gains 8.33 percentage points in accuracy, 6.56 points in BA, 0.0745 in F1, and 0.0322 in AUROC. Its confusion matrix changes from TN/FP/FN/TP=63/37/13/19 to 73/27/12/20: ten fewer false positives and one fewer missed positive. Validation AUROC also increases from 0.6574 to 0.7269, although validation F1 is essentially unchanged (0.4828 versus 0.4819).
- **Cross-country generalization remains weak.** B3 increases test_country AUROC over B2 by 0.0402, but both correctly classify 83/157 participants. B3 has three more true negatives and three fewer true positives; BA decreases slightly from 54.14% to 53.97%. Its 58 false positives among 82 negatives show that the selected threshold does not transfer well. Better score ranking has not yielded a better operating point.
- **Single metrics can be misleading.** Always predicting negative gives 75.76% accuracy on test_in and 52.23% on test_country; B3 remains below the former and only one correct prediction above the latter. Always predicting positive gives test_country F1=0.6466, higher than all selected models there. The held-out country's higher positive prevalence (47.77%, versus 23.13% in validation) makes its higher F1 insufficient evidence of stronger discrimination.

These are single-split results without confidence intervals or significance tests. Validation was used for selection, and test sets have been inspected repeatedly during development. The observed differences are descriptive, not established population effects.

## Improvement directions

1. **Predeclare the operating objective.** Compare validation-selected balanced accuracy with a prespecified sensitivity constraint plus specificity optimization. Retain AUROC and both class recalls; do not choose thresholds from test results. Threshold changes cannot improve fixed-model AUROC.
2. **Check regularization and forest complexity.** Extend the validation search around B2's boundary choice C=0.001 and B3's depth/leaf settings. Evaluate feature-count reduction using train-fitted transformations to test whether the 1,020 coordinates add noise as well as signal.
3. **Test temporal handling explicitly.** Compare current edge padding and cross-clip averaging with alternative alignment/pooling strategies or clip-level prediction followed by participant aggregation. Preserve participant splits and account for unequal clip counts. No current result establishes which alternative is better.
4. **Prioritize country robustness and uncertainty.** Examine per-country validation errors and score distributions within the training countries, and assess participant-level uncertainty. Use a new untouched evaluation cohort for final confirmation rather than further adapting to the existing Madagascar test results.

Detailed parameter searches, predictions, models, and configurations remain in the corresponding Drive run directories. Both B2 and B3 keep the same 11-file output layout; this report does not duplicate participant-level artifacts in Git.
