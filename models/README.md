# Models

## HeAR Augmented: train-only phone simulation before the frozen encoder

`hear_aug.ipynb` retains `hear.ipynb`'s encoder, two-second/32,000-sample windows,
right zero padding, long-clip window mean, 512-D embeddings, participant-weighted
StandardScaler and L2 logistic regression. The six C values, two class-balancing
options, seed 42, validation-only model selection and separate participant/cough
thresholds are unchanged. Both scoring levels, metrics/confusion matrices,
embedding exports and head reload verification remain available; HeAR is never
fine-tuned. Setup bundles original and augmentation sources for remote Colab.

Unlike MFCC-based models, first extraction needs source WAVs. Decode/downmix/
resample with the baseline helper, apply common DC removal to all splits with
`prepare(target_seconds=None)`, and call `transform_train` only for training clips
before any HeAR windowing or padding. This preserves original waveform lengths.
Use the seed/epoch/clean fraction from existing baseline3_aug MFCC metadata when
available; otherwise default to 20261109/0/0.30. Reuse the full-manifest
`baseline3_aug_phone_plan.csv`, or deterministically create it if missing.
Incompatible existing plans are rejected without overwriting. About 30% of training
participants stay clean; all validation/test participants stay clean. No held-out
profiles or duplicated coughs are introduced.

Cache independent `DATA/hear_aug_embeddings.npz` and `.meta.json`, including
per-clip augmentation logs, original lengths/window counts, exact row keys,
model/source/manifest/plan/split hashes, resolved HeAR revision, extraction versions
and FFmpeg provenance. Valid caches bypass audio, augmentation, TensorFlow, model
downloads, authentication and FFmpeg. Missing/invalid caches rebuild; force once
after replacing audio at unchanged paths. Existing MFCC and clean HeAR caches are
untouched. First extraction requires the same authorized `google/hear` access as
the original notebook, plus FFmpeg/libopus when a selected training view uses Opus.
Codec preflight occurs before model loading and audio reads.

Runs go to `runs/hear_aug_<timestamp>/` with all original participant and `cough_*`
outputs, plus the phone plan, augmentation logs, cache metadata and exact sources.
For new-audio inference, use the recorded common waveform preparation and the
resolved frozen encoder revision; normal inference receives no phone simulation.
Python dependencies combine `models/requirements-hear.txt` and
`augment/requirements.txt` (the notebook installs the bundled wrapper).

Synthetic checks use real non-Opus phone transforms and a deterministic **test
encoder**, not pretrained HeAR results. They cover exact baseline3 augmentation
views, short/long/resampled audio, both selection/scoring levels, exports/reload,
cache-only training, cache corruption/split-log rejection, full-manifest allocation
before QC, source snapshots and missing-codec preflight:
`python -m unittest discover -s models -p test_hear_aug.py -v`.
Actual HeAR weights, Opus encoding and real-data classification require the
corresponding model/data/runtime access.

## HeAR: frozen pretrained audio embeddings + linear head

Open `hear.ipynb` in Colab (GPU recommended for the first extraction), or VS Code
connected to Colab. Setup embeds `hear_utils.py`, the existing audio helpers and
requirements, restoring them into a temporary runtime directory. No repository
clone or file upload is required. Local dependencies:
`python -m pip install -r models/requirements-hear.txt`.

Use the same Drive `CODA_Dataset` audio root, `TB_Cough_Project/data` CSVs,
QC `usable` filtering and frozen participant splits as the baselines/ResNet.
Decode float32, average stereo channels and resample to 16 kHz with the baseline
audio helper. **Right zero-pad short audio to 32,000 samples (2 seconds)**.
Longer audio uses nonoverlapping 2-second windows, zero-padding the final window;
average their embeddings equally to retain all audio in one 512-D vector per cough.
There is no MFCC transform, amplitude normalization, repetition or time stretching.

The frozen `google/hear` SavedModel is called through
`serving_default(x=audio_batch)['output_0']`. Loading uses Hugging Face
`snapshot_download` and `tf.saved_model.load`, without the removed
`from_pretrained_keras` helper or legacy Keras. Before the first extraction, accept
access terms at <https://huggingface.co/google/hear> and provide an authorized read
token via the Colab secret/environment variable `HF_TOKEN` or
`huggingface_hub.login()`. No token is embedded or saved in run configuration.
The requested revision defaults to `main`; the exact resolved commit is recorded.
Use a full commit SHA for a pinned experiment. Force extraction to refresh a moving
revision; valid caches deliberately do not query the Hub for updates.

Features are independently cached on Drive as `DATA/hear_embeddings.npz` and
`DATA/hear_embeddings.meta.json`, preserving ordered clip/participant keys,
unpadded resampled audio lengths, window counts and finite float32 `(N, 512)`
embeddings. Validate preprocessing/model settings, source hashes, audio-root
provenance, usable keys, row order, shape and checksum before reuse. Record
extraction package versions separately from training versions. Cache hits need
neither audio, TensorFlow imports, model downloads nor Hugging Face credentials.
Missing/invalid caches rebuild; replacing audio at unchanged paths requires
`FORCE_REEXTRACT=True` for one run. Labels/splits always come from current CSVs.
MFCC caches are never changed.

Train StandardScaler + L2 logistic regression as the linear head
(`sigmoid(w*x+b)`, no hidden layers); only train coughs fit the scaler/head.
Inverse within-participant clip counts give people equal total weight in scaling
and loss. Optional class balancing uses training participant counts. Validation
selects among six C values and two class-weight choices, then freezes separate
participant/cough thresholds before test predictions. F1 at participant level is
the default objective; accuracy/BA and cough-level selection are configurable.
The encoder is never fine-tuned.

Save fresh runs to `runs/hear_<timestamp>/` on Drive. Retain the participant
`scores.csv`, `predictions.csv`, `metrics.csv`, `embeddings.npy` and `config.json`
handoff, plus ResNet-style `cough_*` outputs, validation searches, exclusions,
confusion plots, exact sources, and `model.joblib` (scaler + head). Participant
scores average cough probabilities. Exported embeddings are raw frozen 512-D HeAR
vectors, averaged across coughs for participants, aligned to the matching scores.
The final cell verifies reloaded probabilities and threshold decisions.

Synthetic checks cover resampling/stereo, short/exact/long clips, strict model
signature and batch output, path checks, cache reuse/invalidation/integrity,
train-only fitting, participant weighting, validation-only threshold selection,
remote setup and a full notebook run/export/reload followed by cache-only retraining:
`python -m unittest discover -s models -p test_hear.py -v`.
These use a deterministic test encoder; real HeAR weights, shared Drive audio and
real-data classification results must be exercised in Colab with model access.

## ResNet-18: cached MFCC matrices, per-cough and per-participant evaluation

Open `resnet.ipynb` in Colab (GPU recommended) or VS Code connected to Colab.
It follows the baseline Drive paths, embedded-source setup, QC filtering and
frozen participant splits. The notebook embeds `resnet_utils.py`, the baseline
audio helpers, and both requirement files. Refresh the embedded snapshots when
those files change. For local dependencies, run
`python -m pip install -r models/requirements-resnet.txt`.

For a remote Colab kernel, run the notebook's setup cell and dependency cell
instead. Setup restores all five bundled files into a temporary `MODELS_DIR`;
installation uses `sys.executable -m pip` and an absolute requirements path with
that runtime directory as its working directory. The nested requirements include
therefore also works when the notebook's working directory is unrelated to the
repository. No local Windows path, browser upload, or repository on Drive is
needed. CSVs, MFCC caches and saved runs use the Drive paths printed by
setup. The original audio directory is not needed for ResNet training.

Read `DATA/baseline2_mfcc_matrices.npz` and
`DATA/baseline2_mfcc_matrices.meta.json` created by baseline2 and shared with
baseline3. Both files must already exist. The loader checks the baseline schema,
MFCC configuration, source hashes, audio-root provenance, usable-clip keys,
checksum, frame offsets/lengths and finite float32 matrix values. Extraction
package versions are preserved from the cache metadata; runtime training versions
are recorded separately, so a newer environment does not trigger re-extraction.
Missing/incompatible caches stop with an error; run baseline2 caching first.
The shared cache is never overwritten and no audio is opened.

Each cached matrix has 20 MFCC coefficients and all original time frames. Use its
signed values directly, with no additional log transform or DCT. Fit one mean/std per MFCC coefficient over unpadded training frames only
(population variance, ddof=0, standard deviation floor 1e-6), then right edge-pad to the larger
of 0.5 seconds and the longest training clip. Longer evaluation clips raise an
error. Inputs have shape `(batch, 1, 20, target_frames)`, normally 51 frames.
Unlike baseline2/3, do not average participant inputs or flatten the matrices.
Baseline1's temporal-summary CSV cannot replace this full-matrix cache.

The torchvision ResNet-18 residual stages use a single-channel 3x3/stride-1 stem,
no initial max pool, and one output logit. It trains from scratch on coughs using
AdamW and weighted BCE. Inverse within-participant clip counts give people equal
total loss weight; positive-class weighting uses training participant counts only.
The classification head uses Dropout(p=0.3) before its linear layer, and
AdamW weight decay is 1e-3. Exported embeddings remain the 512-D vectors before
dropout; evaluation disables dropout. Defaults: batch 32, learning rate 1e-5,
30 epochs, patience 7. Regularization aims to reduce overfitting; its effect must
be assessed on validation rather than judging the speed of training loss alone.
Validation selects the checkpoint using participant F1 by default; selection level
and accuracy/BA/F1 are configurable. After restoring that checkpoint, separate
participant and cough thresholds are selected on validation and frozen before test
inference. The grid is 0.10 through 0.90 in steps of 0.05.

Every usable manifest clip receives its own TB-positive probability. Participant
scores are the arithmetic mean of that person's cough probabilities. Both levels
report val/test_in/test_country accuracy, BA, AUROC, F1, precision, sensitivity,
specificity and confusion counts. Per-cough labels inherit participant TB status;
coughs from one person are correlated and are not independent clinical diagnoses.
No confidence intervals or real-data results are provided in the notebook.

Runs go to a fresh Drive `runs/resnet_<timestamp>/` directory. Existing
`scores.csv` (`participant, split, score`), `predictions.csv`, `metrics.csv`,
`embeddings.npy`, `excluded_participants.csv`, `config.json`, and confusion figure
retain participant-level handoff conventions. New `cough_scores.csv`
(`clip_path, participant, split, score`), `cough_predictions.csv`,
`cough_metrics.csv`, and `cough_embeddings.npy` provide clip-level results.
Embeddings are learned 512-D vectors: one per cough or their mean per participant,
aligned with the corresponding score CSV. `model.pt` replaces `model.joblib`;
the exact source files, training history and validation searches are also saved.
No baseline reference model is trained. `config.json` keeps `threshold` for
participant consumers and adds `cough_threshold`. Existing scripts in `eval/`
consume participant outputs; cough evaluation is implemented in this notebook.

Config and checkpoint record the dropout probability and the 20 normalization
mean/std pairs for reproducible inference. The final cell reloads the state dict
and saved preprocessing, then verifies
validation probabilities and embeddings. Synthetic checks create a cache with the
actual baseline2 extraction cell (including resampling/stereo audio), then forbid
audio reads throughout ResNet training, verify the cache stays unchanged, and cover
cache reuse/invalidation, signed MFCC values, train-only normalization, two-level
aggregation/metrics, two training epochs, exports, checkpoint reload and the
existing participant evaluator's input checks. Run:
`python -m unittest discover -s models -p test_resnet.py -v`.
Real-data training still requires the shared Drive dataset.

## ResNet-18 Augmented: reuse the baseline3_aug cache

`resnet_aug.ipynb` uses `DATA/baseline3_aug_mfcc_matrices.npz`, its `.meta.json`,
and `DATA/baseline3_aug_phone_plan.csv` created by `baseline3_aug.ipynb`.
It reads these artifacts without changing them, reading WAVs, calling augmentation,
running FFmpeg, or falling back to the original baseline2 MFCC cache. Missing or
incompatible artifacts stop with an instruction to run baseline3_aug caching first.
Setup embeds the original ResNet/model sources plus the exact augmentation sources
for provenance checks and saved inference preprocessing; no repository upload is needed.

All original `resnet.ipynb` functionality and training defaults remain: single-channel
ResNet-18 from scratch, train-only per-coefficient normalization, right edge padding,
participant loss weights, AdamW/BCE, dropout 0.3, batch 32, learning rate 1e-5,
weight decay 1e-3, maximum 30 epochs and patience 7. Both selection levels are
supported. Retain **per-cough** sigmoid scores and **per-participant** mean cough
probabilities, separate validation-selected thresholds, both metrics/confusion
matrices and aligned 512-D embeddings. Checkpoint selection is validation-only;
reload verification is unchanged.

The loader validates full-manifest/allocation hashes, clip keys/splits, source/profile
hashes, original numeric cache integrity and every log's participant, condition,
profile, seed and fixed view. Validation/test must remain clean. The cached seed,
epoch and clean fraction are consumed directly; historical extraction package
versions are preserved separately from current training versions.

Runs go to `runs/resnet_aug_<timestamp>/`, keeping every original participant and
`cough_*` output plus `phone_plan.csv`, `augmentation_logs.csv`,
`feature_cache.meta.json` and augmentation source snapshots. Config/checkpoint
record augmentation provenance. For new-audio inference, use baseline decoding/
16 kHz resampling, common DC removal with `prepare(target_seconds=None)`, then
MFCC extraction; do not apply phone simulation to normal inference audio.

Synthetic verification produces a real baseline3_aug cache, forbids audio reads,
augmentation and FFmpeg during ResNet training, runs two epochs for each selection
level, and checks two-level outputs, cache immutability, export/reload, dependencies,
unchanged original training cells and invalid/missing-cache handling:
`python -m unittest discover -s models -p test_resnet_aug.py -v`.
Real-data training requires the prepared Drive artifacts; dependencies match
`models/requirements-resnet.txt`.

## Baseline 3 Augmented: cached phone simulation + full MFCC random forest

`baseline3_aug.ipynb` follows baseline3's Colab/VS Code setup and bundles the
current model and `augment/` sources. Keep the same Drive audio/CSV locations.
It retains the exact MFCC configuration, participant pooling/padding, scaler,
300-tree forest grid, seed 42, 17 thresholds, validation-only F1 selection and
participant evaluation. No existing notebook or raw MFCC cache is changed.

Use `augment.pipeline.plan` on the full manifest before usable filtering, with
seed 20261109 and clean fraction 0.30. Training participants are consistently
clean or simulated; one deterministic view (`AUG_EPOCH=0`) replaces each simulated
source clip, without duplicating participants or changing clip weights. All
splits use the baseline decoder/16 kHz resampler followed by common DC removal
via `prepare(target_seconds=None)`, preserving waveform lengths. Only train
clips enter `transform_train`; validation/test never receive phone simulation.
Held-out phone profiles are excluded. System FFmpeg with libopus is required on
a cache miss if a selected view uses the Opus training profile; a preflight check
fails explicitly before audio loading if unavailable.

Cache `DATA/baseline3_aug_mfcc_matrices.npz` and its `.meta.json` independently
of baseline2/3. The baseline numeric layout (`mfcc_values`, `offsets`,
`frame_lengths`, `clip_paths`, `participants`) is retained, with Unicode JSON
`augmentation_logs` aligned to clips. Metadata validates allocation, full manifest,
clip splits/keys, MFCC/preparation settings, seed/epoch, source/profile hashes,
package versions and checksum. Valid caches require no audio reads or FFmpeg.
Use `FORCE_REEXTRACT=True` once after replacing audio at unchanged paths.
Other MFCC models can explicitly adopt this cache and metadata; their existing
notebooks do not automatically switch. HeAR uses waveforms and requires a separate
augmentation-before-encoder path rather than an MFCC cache.

Runs use `runs/baseline3_aug_<timestamp>/` with the original participant outputs,
plus `phone_plan.csv`, `augmentation_logs.csv`, `feature_cache.meta.json`, and
exact sources under `sources/`. The reference forest uses the same augmented
inputs, rather than a separately trained clean baseline. Refresh embedded source
snapshots after editing their repository originals.

Synthetic checks execute the actual notebook, real non-Opus phone transforms and
MFCC extraction, the unchanged eight-forest/300-tree grid, exports/reload,
cache-only reuse, allocation before QC, split isolation and cache invalidation:
`python -m unittest discover -s models -p test_baseline3_aug.py -v`.
They also verify missing-FFmpeg preflight; actual Opus encoding and real-data
training require the corresponding runtime/data. Python dependencies are the
combined `models/requirements.txt` and `augment/requirements.txt`.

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
