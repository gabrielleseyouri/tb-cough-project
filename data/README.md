# data/

Builds the project's dataset from CODA TB: the clip manifest, the participant table, the frozen train/val/test splits, audio quality control, and the control models that every cough model must beat.

**Owner:** Gabrielle

## What's in this folder

| File | What it does |
|---|---|
| `build_manifest.ipynb` | Reads the CODA metadata, assigns TB labels, links every solicited cough to its participant, picks the held-out country and makes the participant-level splits. |
| `qc_and_controls.ipynb` | Freezes `splits.csv`, scans every clip for audio problems, adds a `usable` flag, and trains the control models (country only, symptoms only, recording quality only, shuffled labels). |
| `t11_country_confound.ipynb` | Checks whether each model in `runs/` beats "just knowing the country", overall and within each country. |
| `symptoms_plus_audio.ipynb` | Tests whether cough audio adds information beyond symptoms (combiner fit on val, tested once, with shuffled-audio controls). |
| `splits.csv` | Participant ID → split. The only data file committed to GitHub. |

## Run order

Everything runs in Google Colab and reads from Google Drive. Add the `CODA_Dataset` shortcut to your MyDrive first.

1. `build_manifest.ipynb`
2. `qc_and_controls.ipynb` (the first audio scan takes 10–20 min, then it reuses `qc.csv`)
3. Train the models in `models/` (they write `runs/<model>/predictions.csv`)
4. `t11_country_confound.ipynb`
5. `symptoms_plus_audio.ipynb` (about 5 min)

Use **Runtime → Run all** for each notebook.

## Outputs (on Google Drive, not in GitHub)

All outputs are written to `MyDrive/TB_Cough_Project/`. They are not committed because they contain clinical data.

| File | Contents |
|---|---|
| `data/manifest.csv` | One row per solicited cough: `clip_path`, `participant`, `country`, `tb_label`, `split`, QC columns and `usable`. |
| `data/manifest_v1.csv` | Backup of the manifest before QC columns were added. |
| `data/participants.csv` | One row per participant: country, TB label, HIV status, symptoms, vitals, split. |
| `data/qc.csv` | Per-clip audio measurements (duration, loudness, peak, clipping, silence, SNR). |
| `data/country_summary.csv` | Participants, coughs and TB prevalence per country. |
| `data/controls_results.csv` | AUROC (with 95% CIs) for the control models. |
| `eval_results/t11_country_confound/` | Country-confound results and figure. |
| `eval_results/symptoms_plus_audio/` | Symptoms vs symptoms + audio results, shuffled controls and figure. |

## Key definitions

**Data used.** Only the **solicited** coughs from the public (training) part of the CODA TB DREAM Challenge. Longitudinal recordings are not used.

**TB label.** `Microbiologicreferencestandard` from `CODA_TB_additional_variables_train.csv` (Positive = 1, Negative = 0). One participant without a result is excluded.

**Held-out country.** Eligible countries need at least 40 TB-positive and 40 TB-negative participants (Uganda, Vietnam, Madagascar). The largest country (Uganda) is excluded so training keeps the most data, and the remaining country with the most TB-positives is chosen: **Madagascar (`MG`)**.

**Splits** (`SEED = 42`). All Madagascar participants → `test_country`. The other six countries are split 70/15/15 into `train`, `val` and `test_in`, stratified by country × TB label. No participant appears in more than one split. **Do not re-run the split step with a different seed.**

**Audio QC.** A clip is flagged and marked `usable = False` if it is:
- too short (< 0.3 s)
- silent (loudness < −50 dBFS)
- clipped (> 1% of samples at full scale)
- unreadable

CODA's own `sound_prediction_score` is kept as a column but not used to drop clips. **Train and evaluate on `usable == True` only.**

## Numbers at a glance

| Stage | Participants | Coughs |
|---|---:|---:|
| CODA public release | 1,105 | 9,772 |
| With a TB label | 1,104 | 9,768 |
| With at least one cough recording (`splits.csv`) | 1,081 | 9,768 |
| After QC (`usable == True`) | **1,071** | **9,574** |

QC removed 194 clipped coughs, 178 of them from the Philippines, where clipping was also more common in TB-positive participants. This removed all coughs from 10 participants.

| Split | `splits.csv` | After QC | TB-positive after QC |
|---|---:|---:|---:|
| `train` | 654 | 648 | 151 (23.3%) |
| `val` | 136 | 134 | 31 (23.1%) |
| `test_in` | 134 | 132 | 32 (24.2%) |
| `test_country` (Madagascar) | 157 | 157 | 75 (47.8%) |

## Controls

Each control is a deliberately limited logistic regression, trained on `train` and scored per participant. A cough model only counts if it clearly beats them.

- **Country only:** one-hot country. Sets the bar on `test_in` (AUROC ≈ 0.68). Within-country AUROC is 0.5 by design.
- **Symptoms only:** questionnaire answers and vitals (HIV status and the label are excluded). The free baseline a clinic already has.
- **Recording quality only:** per-person loudness, length, noise, clipping and number of coughs. If this scores well, recording setup is leaking TB status.
- **Shuffled labels:** a pipeline check; should land near 0.5.

## Privacy

Never commit audio, `manifest.csv`, `participants.csv` or any file with clinical data. The repo `.gitignore` blocks `data/*.csv` except `splits.csv`, which contains only participant IDs and split names.
