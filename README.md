# TB Cough Project (Group T1)

Can a TB cough classifier stay reliable on phones and countries it has never seen?
We train with simulated phone distortions and test on a held-out country (Madagascar)
and on held-out virtual phones, with controls to check the signal is real.

**Team:** Gabrielle Seyouri (data), Yuchen Ai (models), Zhiyu Song (phone simulation), Carter Chui (evaluation)

## Data
Audio and CSVs live on Google Drive, **not** in this repo.
1. Add the `CODA_Dataset` shortcut and the `TB_Cough_Project` folder to your MyDrive.
2. In Colab: `drive.mount('/content/drive')`
3. Read the shared files:
   - `MyDrive/TB_Cough_Project/data/manifest.csv`: one row per cough clip
   - `MyDrive/TB_Cough_Project/data/participants.csv`: one row per person (symptoms, split)

`clip_path` is relative to `MyDrive/CODA_Dataset`.

## Shared formats (don't change without telling the team)
| File / function | Owner | Format |
|---|---|---|
| `manifest.csv` | Gabrielle | `clip_path, filename, participant, country, tb_label, split, sound_prediction_score` |
| `features/` | Yuchen | audio -> 16 kHz log-mel, settings in one config |
| `augment/augment(audio, sr)` | Zhiyu | returns distorted audio at same sample rate, seedable |
| `runs/<run_name>/` | Yuchen -> Carter | `scores.csv` (`participant, split, score`) + `embeddings.npy` in the same row order |

**Splits:** `train` / `val` / `test_in` (other countries, 70/15/15) and `test_country` (Madagascar).
Always use the `split` column. Never make your own splits. Scores are reported **per participant**.

## Folders
- `data/`: building the manifest and splits (`build_manifest.ipynb`)
- `features/`: feature extraction
- `augment/`: phone-distortion simulation
- `models/`: baselines, ResNet18, HeAR
- `eval/`: metrics, leakage probes, figures
- `runs/`: results go to Drive; only small summaries are committed

## Workflow
- Pull before you start, commit small and often, and write clear messages ("add MFCC baseline").
- Work in your own folder, so nobody edits the same file at the same time.
- Notebooks: clear large outputs before committing.
