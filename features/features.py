"""16 kHz audio and MFCC extraction, following data/qc_and_controls.ipynb."""

import csv
from pathlib import Path
from typing import Iterator

import librosa
import numpy as np
import soundfile as sf

if __package__:
    from .config import DEFAULT_CONFIG, MFCCConfig
else:  # Also allow importing from a notebook running inside features/.
    from config import DEFAULT_CONFIG, MFCCConfig


def resample_audio(audio: np.ndarray, sr: int, config: MFCCConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Average channels and resample to 16 kHz, returning mono float32.

    Input must be floating-point samples, shaped (samples,) or
    (samples, channels), as returned by soundfile.read. Integer PCM must
    be decoded/scaled first; it is rejected to avoid changing its loudness.
    No trimming, amplitude normalization, padding or QC filtering is applied.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("sr must be a positive integer sample rate in Hz.")
    y = np.asarray(audio)
    if y.ndim not in (1, 2) or y.size == 0:
        raise ValueError("audio must be nonempty, shaped (samples,) or (samples, channels).")
    if not np.issubdtype(y.dtype, np.floating):
        raise ValueError("audio must contain floating-point samples, not integer PCM.")
    if not np.isfinite(y).all():
        raise ValueError("audio contains NaN or infinite values.")
    y = y.astype(np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != config.sample_rate:
        y = librosa.resample(
            y, orig_sr=int(sr), target_sr=config.sample_rate, res_type=config.res_type
        )
    return np.ascontiguousarray(y, dtype=np.float32)


def load_audio(path: str | Path, config: MFCCConfig = DEFAULT_CONFIG) -> tuple[np.ndarray, int]:
    """Read a file using the same decoder/float32 convention as the QC notebook."""
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    return resample_audio(audio, sr, config), config.sample_rate


def extract_mfcc(audio: np.ndarray, sr: int, config: MFCCConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Resample audio and return float32 MFCCs shaped (n_mfcc, frames).

    Compute a power mel spectrogram, convert to dB with fixed reference 1.0,
    then apply a DCT. Variable clip lengths produce variable frame counts.
    No statistics are fitted across clips or data splits.
    """
    y = resample_audio(audio, sr, config)
    if not config.center and len(y) < config.n_fft:
        raise ValueError("With center=False, audio must contain at least n_fft samples.")
    mel = librosa.feature.melspectrogram(
        y=y, sr=config.sample_rate, n_fft=config.n_fft,
        hop_length=config.hop_length, win_length=config.win_length,
        window=config.window, center=config.center, pad_mode=config.pad_mode,
        power=config.power, n_mels=config.n_mels, fmin=config.fmin,
        fmax=config.fmax, htk=config.htk, norm=config.mel_norm,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, amin=config.amin, top_db=config.top_db)
    mfcc = librosa.feature.mfcc(
        S=log_mel, n_mfcc=config.n_mfcc, dct_type=config.dct_type,
        norm=config.norm, lifter=config.lifter,
    )
    return np.ascontiguousarray(mfcc, dtype=np.float32)


def extract_file_mfcc(path: str | Path, config: MFCCConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Read a clip and extract MFCCs; decoder errors propagate to the caller."""
    audio, sr = load_audio(path, config)
    return extract_mfcc(audio, sr, config)


def iter_manifest_mfcc(
    manifest_path: str | Path,
    audio_root: str | Path,
    config: MFCCConfig = DEFAULT_CONFIG,
    *,
    usable_only: bool = True,
) -> Iterator[tuple[dict[str, str], np.ndarray]]:
    """Yield (original CSV row, MFCC) in manifest order without changing splits.

    audio_root is CODA_Dataset, NOT Solicited_coughs. By default require
    the QC-enriched manifest and keep only usable=True rows. For the
    pre-QC manifest, explicitly pass usable_only=False. Errors include
    the clip path and abort iteration rather than silently dropping clips.
    """
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"clip_path", "participant", "split"}
        if usable_only:
            required.add("usable")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
        for row in reader:
            if usable_only:
                flag = row["usable"].strip().lower()
                if flag not in {"true", "false", "1", "0"}:
                    raise ValueError(f"Invalid usable flag for {row['clip_path']}: {flag!r}")
                if flag in {"false", "0"}:
                    continue
            # Accept paths written by either Windows or Colab notebooks.
            relative = row["clip_path"].replace("\\", "/")
            try:
                mfcc = extract_file_mfcc(Path(audio_root) / relative, config)
            except Exception as exc:
                raise RuntimeError(f"MFCC extraction failed for {row['clip_path']}") from exc
            yield row, mfcc
