"""Local-only paired QA on a small CODA pilot; emits aggregate results only.

The input manifest and WAVs are never copied into the package. No model
performance or handset-generalization claim follows from this signal check.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal

if __package__:
    from .phone_plan import load_phone_plan, transform_train
    from .pipeline import audio_path, read_manifest
    from .preprocess import load_audio, prepare, quality_flags
else:  # Support direct script execution from this directory.
    from phone_plan import load_phone_plan, transform_train
    from pipeline import audio_path, read_manifest
    from preprocess import load_audio, prepare, quality_flags


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def high_band_fraction(x: np.ndarray, sr: int = 16_000) -> float:
    f, pxx = signal.welch(x, fs=sr, nperseg=min(1024, len(x)))
    return float(np.sum(pxx[f >= 4000]) / max(float(np.sum(pxx)), 1e-20))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--phone-plan", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--stress-manifest", required=True)
    parser.add_argument("--stress-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    _, rows = read_manifest(Path(args.manifest))
    plan = load_phone_plan(args.phone_plan)
    root = Path(args.data_root)
    qc_status = Counter()
    condition_count = Counter()
    profile_count = Counter()
    rms_changes = []
    hi_changes = []
    all_good = True
    original = {}
    for row in rows:
        raw, sr = load_audio(audio_path(row, root))
        flags = quality_flags(raw, sr)
        qc_status["ok" if not flags["warnings"] else "flagged"] += 1
        clean = prepare(raw, sr)
        good = clean.dtype == np.float32 and len(clean) == 8000 and np.isfinite(clean).all()
        all_good &= bool(good)
        original[row["clip_path"]] = clean
        if row["split"] != "train":
            continue
        altered, info = transform_train(
            clean, 16_000, participant_id=row["participant_id"],
            clip_id=row["clip_path"], epoch=0, phone_plan=plan)
        repeated, _ = transform_train(
            clean, 16_000, participant_id=row["participant_id"],
            clip_id=row["clip_path"], epoch=0, phone_plan=plan)
        all_good &= bool(len(altered) == 8000 and np.isfinite(altered).all()
                         and np.array_equal(altered, repeated))
        condition_count[info["phone_condition"]] += 1
        if info["phone_condition"] == "clean":
            all_good &= bool(np.array_equal(clean, altered))
        else:
            all_good &= bool(not np.array_equal(clean, altered))
            profile_count[info["profile"]] += 1
            rms_changes.append(20 * np.log10(max(rms(altered), 1e-12) / max(rms(clean), 1e-12)))
            hi_changes.append(high_band_fraction(altered) - high_band_fraction(clean))

    with Path(args.stress_manifest).open(newline="", encoding="utf-8-sig") as f:
        stress = list(csv.DictReader(f))
    stress_profiles = Counter()
    for row in stress:
        wave, sr = load_audio(audio_path(row, Path(args.stress_root)))
        source = original[row["source_clip_path"]]
        all_good &= bool(sr == 16_000 and len(wave) == len(source)
                         and np.isfinite(wave).all() and not np.array_equal(wave, source))
        stress_profiles[row["phone_profile"]] += 1
    summary = {
        "n_original_clips": len(rows), "qc": dict(qc_status),
        "train_conditions": dict(condition_count),
        "train_profiles": dict(profile_count),
        "heldout_profile_clips": dict(stress_profiles),
        "mean_train_sim_rms_delta_db": round(float(np.mean(rms_changes)), 3) if rms_changes else None,
        "mean_train_sim_high_band_fraction_delta": round(float(np.mean(hi_changes)), 5) if hi_changes else None,
        "preserved_length_finite_repeatable_and_clean_exact": bool(all_good),
        "note": "Signal-path QA on a tiny selected subset; no TB classification results.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all_good:
        raise SystemExit("Real-data signal-path QA failed; inspect local inputs")


if __name__ == "__main__":
    main()
