# Models

## Baseline 3: random forest on full MFCC matrices

`baseline3.ipynb` retains baseline2's Colab/VS Code setup, embedded sources,
Drive CSV validation, full-matrix cache, edge padding, flattened participant
inputs, and evaluation. It reuses `DATA/baseline2_mfcc_matrices.npz` and its
metadata when valid; no duplicate feature cache or new extraction is required.
The model pipeline is StandardScaler + RandomForestClassifier. Scaling is retained
to keep preprocessing and saved embeddings consistent with baseline2.

Validation selects from 8 forests: 300 trees, max_features='sqrt', max_depth
None/8, min_samples_leaf 1/5, and class_weight None/balanced. Bootstrap sampling,
seed 42, and n_jobs=-1 are fixed. The same 17 thresholds and accuracy, balanced
accuracy, or binary-positive F1 objectives are supported; F1 is the default.
Every fit uses train only. The internal reference is a 300-tree, unlimited-depth,
balanced forest with min_samples_leaf=1 and threshold 0.5, not logistic regression.

The final directory is `MyDrive/TB_Cough_Project/runs/baseline3_<timestamp>/`.
It contains exactly the same 11 filenames as baseline2: `scores.csv`,
`embeddings.npy`, `predictions.csv`, `metrics.csv`, `validation_search.csv`,
`reference_metrics.csv`, `comparison.csv`, `excluded_participants.csv`,
`model.joblib`, `config.json`, and `confusion_matrices.png`. Config records
`model_type`, `random_forest` parameters, and the forest parameter grid instead
of logistic regression settings. All input, padding, feature ordering, and output
alignment conventions remain unchanged.

Synthetic verification covered the full workflow and a 300-tree fit; repeated
grid/leakage smoke tests used 20 trees per candidate for speed. Real-data results
must be obtained by running in Colab against the shared Drive dataset.

## Baseline 2: full MFCC matrices

`baseline2.ipynb` keeps the baseline1 data/QC/split checks, participant-level
training, StandardScaler + logistic regression, validation-only search, F1
selection default, and evaluation/output formats. It also bundles local model
sources for VS Code connected to Colab, without browser upload widgets.

The first run extracts complete, unpadded `(n_mfcc, frames)` matrices into
`DATA/baseline2_mfcc_matrices.npz`, with offsets, original frame counts, and
clip/participant keys. The companion metadata JSON validates the cache; subsequent
runs reuse it. This cache is independent of baseline1's summary CSV and requires
one initial extraction from audio. There is no temporal mean/std in baseline2.

Short matrices are padded on the right by repeating their final frame. The target
is the larger of the configured 0.5-second frame count (normally 51) and the
longest training clip's frame count. Validation/test lengths do not determine the
target. Longer evaluation clips raise an error rather than being truncated.
The original cached matrices are never padded or modified in place.

To keep the baseline1 training unit unchanged, padded matrices are averaged across
clips at each coefficient/time coordinate within a participant, then represented
in coefficient-major flattened order. Thus a default participant input has
20*51=1020 features rather than 40. Cross-clip pooling still mixes events; it does
not average over time, learn alignment, or provide time-shift invariance. Padding
adds synthetic frames and may introduce duration cues.

Outputs go to a fresh Drive `runs/baseline2_*` directory. `config.json` records
padding, flatten order, feature names, cache settings, selected parameters and
threshold. `embeddings.npy` has one standardized flattened feature row per
participant in `scores.csv` order. The internal C=1/balanced/0.5 reference uses
the same baseline2 input, not baseline1's summaries. Real-data results have not
been generated locally; synthetic WAV verification covered exact cache recovery,
cache reuse, padding, pooling, selection, and output reload.

## Baseline 1: temporal MFCC summaries

Open `baseline1.ipynb` in VS Code connected to a Colab kernel or in browser Colab.
The notebook bundles snapshots of `features.py`, `config.py`, and `requirements.txt`
from this directory and restores them into a temporary runtime directory.
No browser upload widget or local-to-remote filesystem access is required.
If model files change, update the notebook's `EMBEDDED_MODEL_FILES` snapshots.

Audio and prepared CSVs remain on Google Drive. The notebook reads the QC-enriched
manifest, participant table, and frozen splits, trains participant-level MFCC
logistic regression on train only, and reports validation and test metrics.
Outputs are saved to a new Drive run directory.

MFCC clip statistics are cached in `DATA/baseline1_mfcc_features.csv`, with
`clip_path`, `participant`, and the temporal means/stds of each coefficient.
The companion `baseline1_mfcc_features.meta.json` records cache settings and a
checksum. The first run extracts and saves features; subsequent runs load the
CSV, pool by participant, and retrain without reading audio when the cache is
valid. Configuration, source, dependency, or usable-clip changes invalidate it.
If audio is replaced at the same paths, set `FORCE_REEXTRACT=True` for one run,
then restore False. Labels and splits always come from the current CSV metadata;
standardization remains fitted on train only.

Training keeps the same MFCC pooling + StandardScaler + logistic regression
architecture. A validation-only search compares C values 0.001 through 100,
class weights None/balanced, and thresholds 0.1 through 0.9 in steps of 0.05.
Supported selection objectives are `accuracy`, `balanced_accuracy` (current
notebook default), and `f1`. F1 is binary TB-positive F1, with zero_division=0;
precision and F1 are reported in the search and evaluation CSVs for every objective.
Accuracy/F1 ties prefer balanced accuracy, while balanced-accuracy ties prefer
accuracy; subsequent ties use AUROC, distance from 0.5, and smaller C.
Both classes must be present in validation. The original
C=1/balanced/0.5 configuration remains a reference. Test data do not select
parameters or thresholds. Validation scores after selection are optimistic;
test improvement is not guaranteed, particularly across countries.

Runs additionally save `validation_search.csv`, `reference_metrics.csv`, and
`comparison.csv`. Use the selected threshold in `config.json` with
`model.predict_proba`; `model.predict` still uses its default decision rule.
Inspect sensitivity and specificity alongside accuracy, and avoid repeated
test-driven tuning after inspecting an earlier test result.

For local dependency installation: `python -m pip install -r models/requirements.txt`.
Colab supplies its own Drive mount/upload APIs. The MFCC source copies match the
features directory at the time of copying; synchronize them explicitly if changed.
