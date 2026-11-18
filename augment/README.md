# augment/ (owner: Zhiyu) — CODA preprocessing and phone simulation

This is the **pre-model waveform pipeline** for Zhiyu's T6/T19 work. It reads Gabrielle's frozen CODA manifest, checks the audio, assigns a participant-level clean/phone-simulation condition, and supplies 16 kHz waveforms for the team's shared feature extractor. It can also generate paired, synthetic phone stress examples from a selected test partition.

**It does not download data, create train/validation/test splits, compute MFCCs or log-mel features, train a TB classifier, or upload anything to the shared Google Drive folders.** Work in a local directory or an approved training environment with a read-only data mount. This directory contains no CODA WAVs or participant-level data.

## 1. What you need

| Requirement | Purpose |
| --- | --- |
| Python 3.10+ | Run the scripts and import the waveform modules. |
| NumPy and SciPy | WAV reading, QC, resampling, filtering, noise and simulation. Install from `requirements.txt`. |
| FFmpeg with the `libopus` encoder | Required for the included `train_opus_bright` and `holdout_hollow_compressed` profiles. `ffprobe` is also needed if you use non-WAV input. Install FFmpeg as a system program; pip does not install it. |
| Gabrielle's current `data/manifest.csv` | Source of clip paths, participant IDs, country, TB label, frozen split and `usable` flag. |
| Selected CODA `Solicited_coughs/*.wav` files | Needed for audio QC, simulation and model input. A metadata-only audit/plan needs no WAVs. |
| A shared feature extractor/model pipeline | Yuchen's feature code consumes the output waveforms; it is not bundled here. |

The pilot WAVs inspected on 2026-11-11 were 44.1 kHz, 16-bit PCM, mono, 0.5 s. The loader also handles other integer/float WAV formats; check each file rather than hard-coding the source sample format.

### Install

From the repository root, first run `cd augment`. This folder contains the work
previously kept in the fork's `zhiyu_tasks/` directory. Its README and requirements
are specific to augmentation; the repository-root files and the team's other
work folders are unchanged.

Run the commands from the directory containing this README (`augment/`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ffmpeg -hide_banner -h encoder=libopus
python smoke_test.py
```

On Windows PowerShell, use `py -3 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, then the same `python -m pip install ...` and `python smoke_test.py`. The FFmpeg command should show `Encoder libopus`; if it cannot find the encoder, the default Opus profiles will fail explicitly. Four synthetic smoke tests should finish with `OK`. They use generated signals, not CODA data.

## 2. Files in this package

| File | Role | Input → output |
| --- | --- | --- |
| `README.md` | This installation, input/output and run guide. | Documentation. |
| `requirements.txt` | Python package versions/ranges. | Used by `pip install -r`. |
| `manifest_template.csv` | Schema illustration for a different dataset or a manually assembled manifest. **Placeholder row only**; Gabrielle's real CSV can be used directly. | No executable output. |
| `preprocess.py` | Load WAV/optional non-WAV, downmix to mono, compute QC flags, remove DC, anti-alias resample, and preserve onset while padding/cropping to 0.5 s. | Source file → 16,000 Hz mono `float32` array of 8,000 samples plus QC information. |
| `phone_profiles.json` | Provisional parameter ranges for three training phone profiles and fixed parameters for two held-out stress profiles. | Read by `augment.py`; profile names/parameters are logged. |
| `__init__.py` | Expose the shared `from augment import augment` API from the repository root. | Python package entry point. |
| `augment.py` | Deterministic virtual-phone signal chain: band-pass, microphone EQ, short impulse response, noise, gain/clipping, optional 8 kHz round-trip and optional μ-law/Opus. | Prepared waveform + profile/seed → same-length `float32` waveform and optional parameter log. |
| `phone_plan.py` | Load a frozen participant allocation and apply training-time augmentation. A clean participant receives an exact copy of the prepared waveform. | Prepared train waveform + participant/clip/epoch + plan → clean or simulated waveform and log. |
| `pipeline.py` | Command-line entry point: `audit`, `sample`, `plan`, `qc`, `stress`. It does not change Gabrielle's frozen split. | Manifest and, for audio commands, local WAVs → local CSV/JSON/WAV outputs. |
| `realdata_check.py` | Small local signal-path QA: clean identity, repeatability, waveform shape and paired held-out examples. | Pilot manifest + plan + available WAVs/stress output → **aggregate** JSON. |
| `smoke_test.py` | Four synthetic integration checks, including split leakage, deterministic augmentation and clean control. | Synthetic fixtures → terminal test result; no CODA files. |
| `realdata_pilot_aggregate_2026-11-11.json` | Results from the earlier 12-WAV Uganda smoke subset. **Reference result, not a training set.** | Aggregate counts/measurements only. |
| `PHONE_SIM_FOR_TEAM.md` | Short English explanation of the motivation and evaluation design for group discussion. | Documentation. |
| `CODA_ACCESS_AND_RUN_PLAN.md` | Access context, data handling and the larger server-side plan. | Documentation. |
| `.gitignore` | Avoid accidentally committing common local data/output paths and audio when this folder is used in a Git repository. | Git ignore rules; still review staged files. |

## 3. Inputs, outputs, and directory layout

Gabrielle's `manifest.csv` already contains `clip_path`, `participant`, `country`, `tb_label`, `split`, and `usable`. The reader also accepts `participant_id` instead of `participant`. `site` and `recording_type` are optional. Valid split names are `train`, `val`, `test_in`, and `test_country` (a generic `test` is also supported). The current `test_country` country is Madagascar (`MG`). A participant must keep the same country, label and split across all clips. The accepted binary label values are `0` and `1`; confirm the exact clinical reference-standard definition with Gabrielle.

**Path rule:** if a manifest row says `Solicited_coughs/example.wav`, then `--data-root /approved/CODA` must resolve to `/approved/CODA/Solicited_coughs/example.wav`. You can copy or mount **only selected WAVs**, provided the same relative paths exist. Keep outputs separate from the two shared source folders:

```text
working_directory/
├── augment/                 # this code; run commands here
│   └── run_outputs/                    # locally generated CSV/JSON/WAV
├── source_metadata/
│   └── manifest.csv                   # local read-only copy of Gabrielle's CSV
└── CODA/                               # local subset or read-only mount
    └── Solicited_coughs/
        └── example.wav                 # only WAVs referenced by your pilot
```

The exact output contract before model training is:

| Stage | Input | Output |
| --- | --- | --- |
| Manifest audit | Full frozen `manifest.csv`, no audio | Split/country/label counts and leakage checks; optional `audit.json`. |
| Participant allocation | **Full** manifest, not the pilot | `phone_plan.csv`: `participant_id,split,country,tb_label,phone_condition,allocation_seed`. |
| Audio QC | Pilot manifest + available source WAVs | `pilot_qc.csv`: status, sample rate, duration, peak/RMS, clipping fraction and warnings. |
| Common waveform preparation | One raw WAV | Mono 16,000 Hz `float32` NumPy array, 8,000 samples for 0.5 s; original QC dictionary. |
| Training transform | Prepared train array + frozen plan + clip/participant/epoch | Same-shape clean or simulated array and a profile/seed/parameter dictionary **in memory**. It does not automatically write one WAV per epoch. |
| Test stress generation | Prepared source from one frozen test partition | Local `audio/*.wav` at 16 kHz plus `stress_manifest.csv` linking each distorted clip to its source/profile/seed. |
| Shared feature extraction | Prepared or transformed array | Yuchen's features, then the model's chosen training input; this package has **no feature implementation**. |

The `clean` condition means **no added phone simulation after the common preparation**, not untouched source PCM. Both training arms use the same sample rate and duration. `qc` flags clips but does not remove them. `sample --usable-only` and `stress --usable-only` explicitly use Gabrielle's `usable` flag; `plan` deliberately uses all training participants with a manifest row so that the allocation is frozen independently of a later QC choice. Decide the final training eligibility rule with Gabrielle, then apply it consistently to both model arms.

## 4. Why the simulation is designed this way

The source coughs were **already captured on phones**. The synthetic transform probes sensitivity to an *additional* change in recording or transmission conditions:

```text
source WAV
  → shared mono/DC removal/anti-alias resampling and onset-preserving 0.5 s
  → [clean: return this exact array]
  → [phone_sim: band-pass and EQ → short IR → noise at chosen SNR
       → gain and optional clipping → optional 8 kHz down/up → μ-law or Opus]
  → the same shared feature extractor → model
```

The band-pass/EQ approximates variation in microphone frequency response. Convolution with a short synthetic impulse response approximates a recording path or room; optional measured IR WAVs can replace these taps when available. White/pink noise and an SNR setting vary the background. Gain and clipping simulate level and saturation. The 8 kHz round-trip and μ-law/Opus branches test narrower bandwidth or transmission/compression. They are **not** assertions about CODA's original encoding, and profile names do not represent actual phone brands.

The plan assigns roughly 30% of training **participants** to `clean`, balanced within country and TB-label strata (plus site if a real site column exists). In the current full manifest, 198 of 654 training participants with at least one clip were clean (30.3%); 456 were phone-sim. After filtering to `usable=True` clips, 197 clean and 451 simulated participants still have a usable training clip. All clips from one participant remain in the same condition. For a simulated participant, the virtual-phone family is stable within an epoch; clip-level noise/gain and later epochs can vary. Seeds are deterministic and do not use the TB label or country to choose a profile.

The three **train** profiles are `train_wide_clean`, `train_budget_soft` and `train_opus_bright`. The two fixed **heldout** profiles are `holdout_narrow_noisy` and `holdout_hollow_compressed`. Held-out profiles are rejected by ordinary training augmentation and can be requested only in test stress generation. A held-out *synthetic profile* and the Madagascar *country holdout* are different evaluation axes.

## 5. Run a small local pilot, step by step

The commands below are for Bash on Linux/cluster/macOS, from `augment/`. Replace the two paths with your **local copies or approved read-only mounts**. `CODA_ROOT` is the directory immediately above `Solicited_coughs/`. On PowerShell, set `$env:MANIFEST` and `$env:CODA_ROOT` to the corresponding Windows paths and replace `"$MANIFEST"` with `"$env:MANIFEST"` and `"$CODA_ROOT"` with `"$env:CODA_ROOT"`.

```bash
export MANIFEST="/approved/source_metadata/manifest.csv"
export CODA_ROOT="/approved/CODA"
mkdir -p run_outputs
```

### Step A — validate metadata (no WAVs needed)

```bash
python pipeline.py audit \
  --manifest "$MANIFEST" --heldout-country MG \
  --out run_outputs/audit.json
```

The command checks duplicate clip paths and inconsistent participant country/label/split, reports counts and confirms that `MG` occurs only in `test_country`. It does **not** reassign any participant. A blank split may be used while drafting a manifest, but do not continue to `plan` or `stress` until the split is frozen.

### Step B — freeze the 30% clean allocation on the **full** manifest

```bash
python pipeline.py plan \
  --manifest "$MANIFEST" \
  --out run_outputs/phone_plan.csv \
  --clean-fraction 0.30 --seed 20261109
```

Keep this one CSV for all epochs and both comparisons. The 2026-11-11 run printed `198/654` clean training participants. A pilot-only plan would change the allocation and is **not** the intended experiment. Validation and both normal test partitions are assigned `clean`.

### Step C — choose a tiny metadata-only subset

```bash
python pipeline.py sample \
  --manifest "$MANIFEST" \
  --out run_outputs/pilot_manifest.csv \
  --split train --split test_in \
  --participants-per-stratum 1 --clips-per-participant 1 \
  --usable-only --seed 20261109
```

This selects at most one participant/clip for each available split/country/TB-label stratum. On the current full manifest, the example writes 24 clips from 24 participants, including 12 `test_in` clips. It creates a CSV, **not audio**. Inspect the needed relative filenames:

```bash
python - <<'PY'
import csv
with open("run_outputs/pilot_manifest.csv", newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        print(row["clip_path"])
PY
```

Use the approved read-only mount or fetch **only these WAVs** into `$CODA_ROOT`, preserving `Solicited_coughs/<filename>.wav`. If you already have a different local subset, you can supply a pilot CSV containing only its corresponding rows, with Gabrielle's header unchanged. Do not use `--max-clips` on the full test manifest to assume it will choose the files you happened to download.

**If you already have only a partial local WAV copy**, first create a local manifest of files that are actually present. This does not alter Gabrielle's CSV or the full `phone_plan.csv`:

```bash
python - "$MANIFEST" "$CODA_ROOT" <<'PY'
import csv
import sys
from pathlib import Path

source, root = Path(sys.argv[1]), Path(sys.argv[2])
with source.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    available = [row for row in reader if (root / row["clip_path"]).is_file()]
with Path("run_outputs/available_manifest.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(available)
print(f"Locally available: {len(available)} clips")
PY

python pipeline.py sample \
  --manifest run_outputs/available_manifest.csv \
  --out run_outputs/pilot_manifest.csv \
  --split train --split test_in \
  --participants-per-stratum 2 --clips-per-participant 1 \
  --usable-only --seed 20261109
```

Use the full `$MANIFEST`, **not** `available_manifest.csv`, for Step B's participant allocation. If no local `test_in` files exist, collect a few selected test WAVs before Steps E/F.

### Step D — check the actual source audio

```bash
python pipeline.py qc \
  --manifest run_outputs/pilot_manifest.csv \
  --data-root "$CODA_ROOT" \
  --out run_outputs/pilot_qc.csv
```

Review `status=missing`, `error`, or `flagged` rows before proceeding. `qc` logs a problem; it does not silently exclude, normalize or overwrite the source. In the earlier local Uganda pilot, 12/12 source files matched CODA's inventory MD5 and 12/12 passed QC.

### Step E — create a **test-only** paired stress pilot

```bash
python pipeline.py stress \
  --manifest run_outputs/pilot_manifest.csv \
  --data-root "$CODA_ROOT" --test-split test_in --usable-only \
  --out-dir run_outputs/stress_in --dry-run

python pipeline.py stress \
  --manifest run_outputs/pilot_manifest.csv \
  --data-root "$CODA_ROOT" --test-split test_in --usable-only \
  --out-dir run_outputs/stress_in
```

The first command prints the planned output count without opening audio or writing files. The second creates `run_outputs/stress_in/audio/*.wav` and `run_outputs/stress_in/stress_manifest.csv`. For each selected test clip there are two new files, one per held-out profile; the clean source remains at its original path. The generated manifest's `clip_path` is **relative to `run_outputs/stress_in`**, whereas `source_clip_path` refers to the original manifest path. Keep the clean and synthetic versions paired for evaluation.

For an unseen-country run **after the full Madagascar audio is available on the training server**, change the split to `--test-split test_country` and use a separate `--out-dir run_outputs/stress_country`. A full-manifest dry run projected 1,293 source clips × two profiles = 2,586 local synthetic WAVs; no Madagascar WAVs were processed in the 2026-11-11 pilot.

### Step F — optional end-to-end signal QA on your pilot

```bash
python realdata_check.py \
  --manifest run_outputs/pilot_manifest.csv \
  --phone-plan run_outputs/phone_plan.csv \
  --data-root "$CODA_ROOT" \
  --stress-manifest run_outputs/stress_in/stress_manifest.csv \
  --stress-root run_outputs/stress_in \
  --out run_outputs/pilot_report_aggregate.json
```

This requires an available WAV for **every** selected row and completed stress output. Include both clean and simulated training participants for a meaningful comparison. It checks finite 8,000-sample waveforms, deterministic repeats and exact clean identity; it writes aggregate counts/statistics. The supplied aggregate JSON documents a separate 12-WAV Uganda pilot (four clean train, four simulated train, two validation, two `test_in`); it is not the expected output count of every future `sample` command.

## 6. Hand the waveform to training

From the **repository root**, import the package without modifying `sys.path`:

```python
from augment import augment
from augment.preprocess import load_prepared
from augment.phone_plan import load_phone_plan, transform_train

# Low-level transform of an already prepared mono waveform:
# simulated = augment(wave, 16_000, seed=20261109)
```

The shared `augment(audio, sr, seed=...)` interface preserves the sample rate and
sample count. Use `transform_train` below when applying the frozen participant
allocation. For root-level command-line use, `python -m augment.pipeline --help`
and `python -m augment.smoke_test` are also supported. Relative data and output
paths resolve from your current working directory. The remaining examples in
this README run from inside `augment/`.

The transformation is intended to run **after** `load_prepared` and **before** Yuchen's common feature code. The following is the per-clip integration pattern; `shared_features` stands for the team's actual function, which is not in this archive:

```python
from pathlib import Path
from preprocess import load_prepared
from phone_plan import load_phone_plan, transform_train

plan = load_phone_plan("run_outputs/phone_plan.csv")  # load once per worker/run
source = Path(CODA_ROOT) / row["clip_path"]
wave, qc = load_prepared(source)                       # float32, (8000,), 16000 Hz

if row["split"] == "train" and training_arm == "augmented":
    wave, phone_log = transform_train(
        wave, 16_000,
        participant_id=row.get("participant_id", row.get("participant")),
        clip_id=row["clip_path"],
        epoch=epoch,
        phone_plan=plan,
        global_seed=20261109,
    )
else:
    phone_log = {"phone_condition": "clean", "profile": "none"}

features = shared_features(wave, sample_rate=16_000)  # team's existing function
```

For the **all-clean baseline**, skip `transform_train` for every train clip. For the **augmented arm**, the frozen plan makes some train participants exactly clean and transforms the rest. Do not augment `val`, `test_in` or `test_country` in the ordinary model pass. Apply the agreed `usable` policy and the same feature/model configuration to both arms. For an offline MFCC/classical baseline, `epoch=0` produces one reproducible view; a neural loader can use different epoch values online. Multiple views of one participant must not multiply that person's effective weight. Aggregate predictions and uncertainty by **participant**, select operating thresholds on validation only, and compare clean and held-out-profile versions of the **same** test clips.

Save the plan, profile JSON/hash, seed, split/eligibility rules and waveform/feature settings with each model run. The profile is chosen without using country or TB label; the label is used only to balance the *clean allocation*. No model metrics are produced by this package.

## 7. Limits and troubleshooting

- `Missing manifest columns`: use Gabrielle's actual `manifest.csv`; it must have `clip_path,country,tb_label,split` and `participant` or `participant_id`. The included template is not real data.
- `status=missing` in QC or `FileNotFoundError`: ensure `--data-root` plus `clip_path` points to the selected WAV. `sample` never downloads it.
- `--usable-only requires Gabrielle's usable column`: omit that flag for a different manifest, or add a reviewed eligibility field. `plan` intentionally has no such flag.
- Opus/FFmpeg error: install an FFmpeg build with `libopus`; do not silently substitute another codec because it would change the experiment.
- `Choose --test-split ... explicitly`: Gabrielle has both `test_in` and `test_country`; generate them separately.
- A full training run should use an approved read-only mount or selected local copies. The 2026-11-11 pilot reached only Uganda WAVs through the first shared-folder listing, so it validates signal processing, **not** country generalization or TB performance.
- The phone profiles are provisional synthetic scenarios applied to phone-recorded source audio. Establishing robustness to a real new handset requires independent or paired device recordings; the present code and pilot cannot make that claim.

Background: Huddart et al., *Scientific Data* (2024), [CODA data descriptor](https://doi.org/10.1038/s41597-024-03972-z); [SciPy polyphase resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html). Review the team's CODA access conditions before larger data movement.
