# features/ (owner: Yuchen)

To visualize the real sample `features/test_cough.wav`, run
`python features/test_mfcc.py` from the repository root. This extracts MFCCs
using `config.py` and saves `features/test_cough_mfcc.png` with time on the
horizontal axis and coefficient index on the vertical axis. Paths are resolved
relative to the script, so the command also works from other working directories.

MFCC baseline requested for this stage. The root README's log-mel interface
is a separate representation: this module returns MFCCs, not log-mel features.

Install from the repository root:

```bash
pip install -r features/requirements.txt
```

```python
from features.config import MFCCConfig
from features.features import load_audio, extract_mfcc, extract_file_mfcc, iter_manifest_mfcc

coda = "/content/drive/MyDrive/CODA_Dataset"
manifest = "/content/drive/MyDrive/TB_Cough_Project/data/manifest.csv"

# A single file, or an array after augmentation:
audio, sr = load_audio(f"{coda}/Solicited_coughs/example.wav")
mfcc = extract_mfcc(audio, sr)
# Equivalent: extract_file_mfcc(path)

# Stream the QC-enriched manifest; retain metadata and existing splits.
for row, mfcc in iter_manifest_mfcc(manifest, coda):
    participant, split = row["participant"], row["split"]
    # Feed mfcc to the model / accumulate per-participant outputs.

# Override baseline settings explicitly when running an experiment.
config = MFCCConfig(n_mfcc=13)
```

`config.py` is the single source of extraction settings: 16 kHz mono,
20 MFCCs, 64 Slaney mel bands over 0–8 kHz, 512-point FFT, a 25 ms Hann
window, 10 ms hop, power spectrogram, dB reference 1.0 and 80 dB clipping,
orthonormal type-II DCT, no liftering. These are initial baseline settings,
not tuned hyperparameters. Record `dataclasses.asdict(config)` with each run.

Input arrays must be floating point with shape `(samples,)` or
`(samples, channels)` (soundfile convention). Stereo channels are averaged,
matching `data/qc_and_controls.ipynb`. Source sample rates are read from the
file, never assumed. No amplitude normalization or silence trimming is done.

Output is a finite-duration `float32` matrix `(n_mfcc, frames)`.
With defaults, a 0.5 s clip becomes 8,000 samples and `(20, 51)` MFCCs.
Lengths remain variable: batch padding/masking or temporal pooling belongs
in the model pipeline. Empty/nonfinite audio is rejected; silent audio is
valid and produces finite coefficients.

The data QC notebook reports 9,768 clips at 44.1 kHz, mostly 0.5 s long,
and 9,574 usable clips. `iter_manifest_mfcc` respects `usable` by default
and preserves row order, metadata and participant splits. It requires the
QC-enriched manifest; use `usable_only=False` explicitly for pre-QC data.
`clip_path` is relative to `CODA_Dataset`. Audio and generated features
belong on Drive, not in Git. Any later learned normalization must be fitted
on `train` only; participant aggregation belongs in modeling/evaluation.
