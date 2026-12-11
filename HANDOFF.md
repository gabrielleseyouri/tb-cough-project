# AI Agent Handoff: TB Cough Project (Group 1)

This file is for an AI coding agent (or a new team member) picking up this repository. Read it before changing anything.

## 1. What this project is

We test whether smartphone cough recordings can help triage tuberculosis (TB), and whether cough models learn TB or just the country/phone they were recorded on. Data: the public (training) part of the CODA TB DREAM Challenge dataset (solicited coughs only).

Research questions:
- **RQ1.** Do cough-only models rely on country or recording shortcuts?
- **RQ2.** Does training with simulated phone distortions, or a pretrained encoder (HeAR), help on an unseen country (Madagascar)?
- **RQ3.** Does cough audio add information beyond a symptom questionnaire?

Main results (participant level):
- Country only: test-in AUROC 0.682. No audio-only model beat it with a 95% CI above zero (best: HeAR + aug, +0.048, CI −0.052 to +0.148).
- Audio-only on Madagascar: AUROC 0.52–0.60. Phone augmentation helped HeAR slightly; it hurt random forest and ResNet.
- Symptoms only: 0.830 (test-in), 0.756 (Madagascar). Adding HeAR + aug audio: 0.853 and 0.771. Gains beat 99–100% of shuffled-audio controls but their 95% CIs include zero.

The paper is `Group01_tuberculosis_report` and the supplement is `Group01_tuberculosis_report_SI` (target journal: Scientific Reports).

## 2. Where things are

| Path | Contents | Owner |
|---|---|---|
| `data/` | Manifest, splits, audio QC, control models, country-confound and symptoms + audio analyses | Gabrielle |
| `features/` | MFCC extraction (16 kHz, 20 coefficients; settings in `features/config.py`) | Yuchen |
| `augment/` | Phone-distortion simulation (profiles in `augment/phone_profiles.json`) | Zhiyu |
| `models/` | Baselines B1–B3, ResNet-18, frozen HeAR, and their augmented versions | Yuchen |
| `eval/` | Participant-level metrics, bootstrap CIs, paired AUROC comparisons | Carter |
| `runs/` | Model outputs live on Drive; only small summaries are committed | – |

Each folder has its own README with more detail.

## 3. Data access (not in this repo)

Audio and clinical CSVs are on Google Drive and must never be committed.
1. Add the `CODA_Dataset` shortcut and the `TB_Cough_Project` folder to `MyDrive`.
2. In Colab: `drive.mount('/content/drive')`.
3. Key files in `MyDrive/TB_Cough_Project/data/`:
   - `manifest.csv`: one row per cough (`clip_path`, `participant`, `country`, `tb_label`, `split`, QC columns, `usable`)
   - `participants.csv`: one row per person (symptoms, vitals, split)
   - `qc.csv`: per-clip audio measurements

`clip_path` is relative to `MyDrive/CODA_Dataset`. `data/splits.csv` (participant ID → split) is the only data file in GitHub.

HeAR needs a Hugging Face token with access to `google/hear` (set `HF_TOKEN` as a Colab secret). Opus profiles need FFmpeg with `libopus`.

## 4. Setup

```bash
python -m pip install -r requirements.txt
pip install -r models/requirements-hear.txt     # HeAR runs
pip install -r models/requirements-resnet.txt   # ResNet runs
pip install -r augment/requirements.txt         # phone simulation
```

Everything was run in Google Colab. Use Runtime → Run all for each notebook.

## 5. How to reproduce each result

Run in this order:

| Step | Run | Produces | Used in paper |
|---|---|---|---|
| 1 | `data/build_manifest.ipynb` | `manifest.csv`, `participants.csv`, splits | Fig. 1, Table 1 |
| 2 | `data/qc_and_controls.ipynb` | `qc.csv`, `usable` flag, `controls_results.csv` | QC numbers, control models |
| 3 | `models/baseline1.ipynb`, `baseline2.ipynb`, `baseline3.ipynb`, `baseline3_aug.ipynb`, `resnet.ipynb`, `resnet_aug.ipynb`, `hear.ipynb`, `hear_aug.ipynb` | `runs/<model>/predictions.csv` | Table 2, Supp. Table 5 |
| 4 | `eval/evaluate.py`, `eval/paired_auroc.py` | `eval/results/baseline_evaluation/` | Supp. Table 6 |
| 5 | `data/t11_country_confound.ipynb` | `eval_results/t11_country_confound/` | RQ1, Supp. Table 7 |
| 6 | `data/symptoms_plus_audio.ipynb` | `eval_results/symptoms_plus_audio/` | Table 3, Fig. 3, Supp. Tables 8–10 |

Phone profile settings (Supp. Tables 3–4) are in `augment/phone_profiles.json`.

## 6. Rules that must not be broken

- **Splits are frozen.** Use the `split` column only (`train`, `val`, `test_in`, `test_country`). Never re-split or change `SEED = 42` in `build_manifest.ipynb`.
- **Madagascar (`test_country`) is never used for training, tuning or choosing cutoffs.**
- **Use `usable == True` clips only.** QC removed 194 clipped coughs (mostly from the Philippines), which also removed 10 participants.
- **Score per participant**, not per cough (mean of cough-level probabilities). Bootstrap participants, not coughs.
- **Phone augmentation is applied to the training split only.** Validation and test use original recordings.
- **Fit scalers and the symptoms + audio combiner on the allowed split only** (scalers on train; combiner on val).
- Bootstrap: 5,000 class-stratified participant resamples; seeds 42 (val), 43 (test-in), 44 (Madagascar).
- Never commit audio, `manifest.csv`, `participants.csv` or any clinical data.

## 7. Cohort numbers (for checking)

| Split | Participants after QC | TB-positive |
|---|---:|---:|
| train | 648 | 151 (23.3%) |
| val | 134 | 31 (23.1%) |
| test_in | 132 | 32 (24.2%) |
| test_country (Madagascar) | 157 | 75 (47.8%) |

Total after QC: 1,071 participants, 9,574 coughs.

## 8. Known issues and limitations

- Phone model is confounded with country (each site used its own phones, and per-participant phone was not recorded).
- Only 32 TB-positive participants in test-in, so confidence intervals are wide.
- Within-country AUROC only uses Uganda and Vietnam (the only test-in countries with ≥5 TB+ and ≥5 TB−).
- Test sets were looked at during development, so results are exploratory rather than strictly confirmatory.
- The H1/H2 stress-test profiles were checked on 28 waveforms only; the classifier stress test on the full paired test sets has not been run.
- The B1 results reported in the paper come from the Drive run with C = 1, balanced, cutoff 0.5 (`B1_Drive_C1_balanced`), not the setting selected in `baseline1.ipynb` (C = 0.1, cutoff 0.6). Check which one is intended before rerunning.
- At the ≥90%-sensitivity cutoff, adding audio lowered specificity in Madagascar (24.4% → 17.1%).

## 9. Suggested next steps

1. Run the classifier stress test under H1/H2 on the full paired test cohorts.
2. Repeat the symptoms + audio analysis with more held-out countries (leave-one-country-out).
3. Collect recordings on the same phone models at every site to separate device from country.

## 10. Contacts

Gabrielle Seyouri (data, controls, symptoms + audio; gseyour1@jh.edu) · Yuchen Ai (features, models; yai5@jh.edu) · Zhiyu Song (phone simulation; zsong47@jh.edu) · Carter Chui (evaluation; cchui2@jh.edu)
