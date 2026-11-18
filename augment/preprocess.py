"""CODA-compatible waveform loading and deterministic, label-blind QC.

This module deliberately leaves the cough onset in place. CODA's solicited
events are already onset-anchored 0.5-second snippets; trimming or centering
each clip independently would discard meaningful early cough information.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


TARGET_SR = 16_000


def resample_exact(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample with an exact rounded output length."""
    x = np.asarray(audio, dtype=np.float64)
    if source_sr <= 0 or target_sr <= 0 or x.ndim != 1 or not len(x):
        raise ValueError("Expected a nonempty mono waveform and positive rates")
    if source_sr == target_sr:
        return x.astype(np.float32)
    divisor = math.gcd(int(source_sr), int(target_sr))
    y = signal.resample_poly(x, target_sr // divisor, source_sr // divisor)
    target_length = round(len(x) * target_sr / source_sr)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    return y[:target_length].astype(np.float32)


def _decode_non_wav(path: Path) -> tuple[np.ndarray, int]:
    """Optional ffmpeg path for non-WAV audio; ffprobe preserves source rate."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate", "-of", "default=nw=1:nk=1", str(path)],
            check=True, capture_output=True, text=True,
        )
        sr = int(probe.stdout.strip().splitlines()[0])
        decoded = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "pipe:1"],
            check=True, capture_output=True,
        )
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not decode {path}; install ffmpeg/ffprobe: {exc}") from exc
    return np.frombuffer(decoded.stdout, dtype="<f4").copy(), sr


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Return float32 audio from integer/float WAV; ffmpeg for other formats."""
    path = Path(path)
    if path.suffix.lower() != ".wav":
        x, sr = _decode_non_wav(path)
    else:
        sr, raw = wavfile.read(path)
        if np.issubdtype(raw.dtype, np.floating):
            x = np.asarray(raw, dtype=np.float32)
        elif raw.dtype == np.uint8:
            x = (raw.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(raw.dtype, np.signedinteger):
            x = raw.astype(np.float64) / float(2 ** (raw.dtype.itemsize * 8 - 1))
        else:
            raise ValueError(f"Unsupported WAV sample format: {raw.dtype}")
        if x.ndim == 2:
            x = x.mean(axis=1)  # average channels, do not sum and clip
        if x.ndim != 1:
            raise ValueError(f"Expected mono/stereo audio, found {x.shape}")
    x = np.asarray(x, dtype=np.float32)
    if not len(x) or not np.isfinite(x).all() or sr <= 0:
        raise ValueError(f"Empty or non-finite audio: {path}")
    return x, int(sr)


def quality_flags(audio: np.ndarray, sr: int) -> dict:
    """Flags only: never silently drop, normalize, or alter a clip."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Expected nonempty mono audio")
    rms = np.sqrt(np.mean(x * x))
    peak = np.max(np.abs(x))
    duration_s = len(x) / sr
    clipped = float(np.mean(np.abs(x) >= 0.999))
    warnings = []
    if duration_s < 0.3 or duration_s > 0.8:
        warnings.append("duration_outside_solicited_range")
    if rms < 10 ** (-45 / 20):
        warnings.append("low_rms")
    if clipped > 0.01:
        warnings.append("clipping_over_1pct")
    return {
        "sample_rate": int(sr), "duration_s": round(duration_s, 6),
        "peak_dbfs": round(float(20 * np.log10(max(peak, 1e-12))), 3),
        "rms_dbfs": round(float(20 * np.log10(max(rms, 1e-12))), 3),
        "clipped_fraction": round(clipped, 6),
        "warnings": ";".join(warnings),
    }


def prepare(audio: np.ndarray, sr: int, target_sr: int = TARGET_SR,
            target_seconds: float | None = 0.5) -> np.ndarray:
    """Remove DC, resample, and right-pad/crop to preserve the cough onset.

    The default 0.5 s is specifically CODA solicited. Set target_seconds=None
    for other datasets or longer events; audit duration before any crop.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite mono waveform")
    x = x - np.mean(x, dtype=np.float64)
    y = resample_exact(x, sr, target_sr)
    if target_seconds is not None:
        target_n = round(target_seconds * target_sr)
        if target_n <= 0:
            raise ValueError("target_seconds must be positive")
        if len(y) < target_n:
            y = np.pad(y, (0, target_n - len(y)))
        y = y[:target_n]
    return y.astype(np.float32)


def load_prepared(path: str | Path, target_seconds: float | None = 0.5) -> tuple[np.ndarray, dict]:
    original, sr = load_audio(path)
    qc = quality_flags(original, sr)
    return prepare(original, sr, target_seconds=target_seconds), qc
