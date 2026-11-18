"""Seedable, label-blind virtual phone acquisition/codec perturbations.

Call augment(audio, sr, seed=..., profile=..., return_metadata=True) after
preprocess.prepare() and before the shared features.py. Output has precisely
the same sample rate, number of samples, and one channel as input.

These are synthetic test conditions, not measured phone-specific transfer
functions. A per-site device model cannot be inferred from these profiles.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

if __package__:
    from .preprocess import load_audio, resample_exact
else:  # Support direct script execution from this directory.
    from preprocess import load_audio, resample_exact


DEFAULT_PROFILES = Path(__file__).with_name("phone_profiles.json")


def load_profiles(path: str | Path = DEFAULT_PROFILES) -> dict:
    with open(path, encoding="utf-8") as handle:
        profiles = json.load(handle)
    if not profiles.get("train") or not profiles.get("heldout"):
        raise ValueError("Profiles must have nonempty train and heldout mappings")
    overlap = set(profiles["train"]) & set(profiles["heldout"])
    if overlap:
        raise ValueError(f"Profile names overlap across partitions: {overlap}")
    return profiles


def stable_seed(*parts: object) -> int:
    """Deterministic across processes; use clip identity and epoch, never label."""
    import hashlib

    message = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], "big")


def _draw(value: float | list[float], rng: np.random.Generator) -> float:
    if isinstance(value, list):
        if len(value) != 2:
            raise ValueError("A numeric range must contain [min, max]")
        return float(rng.uniform(float(value[0]), float(value[1])))
    return float(value)


def _apply_eq(x: np.ndarray, sr: int, frequencies: list, gains_db: list) -> np.ndarray:
    """Smooth frequency-domain microphone response with reflective edges."""
    if len(frequencies) != len(gains_db) or sorted(frequencies) != frequencies:
        raise ValueError("eq_hz and eq_db must be ordered, equal-length vectors")
    pad = min(len(x) // 4, max(1, sr // 50))
    extended = np.pad(x, (pad, pad), mode="reflect")
    bins = np.fft.rfftfreq(len(extended), d=1.0 / sr)
    gain = np.interp(bins, frequencies, gains_db,
                     left=gains_db[0], right=gains_db[-1])
    response = 10 ** (gain / 20.0)
    y = np.fft.irfft(np.fft.rfft(extended) * response, n=len(extended))
    return y[pad:pad + len(x)]


def _apply_synthetic_ir(x: np.ndarray, sr: int, taps: list[list[float]]) -> np.ndarray:
    """A short, explicitly synthetic path/room IR; output length preserved."""
    if not taps or float(taps[0][0]) != 0:
        raise ValueError("IR taps must start at t=0 ms")
    offsets = [round(float(delay_ms) * sr / 1000) for delay_ms, _ in taps]
    if max(offsets) > round(0.08 * sr):
        raise ValueError("Default virtual IR must be at most 80 ms")
    ir = np.zeros(max(offsets) + 1)
    for offset, (_, gain) in zip(offsets, taps):
        ir[offset] += float(gain)
    return signal.lfilter(ir, [1], x)


def _apply_measured_ir(x: np.ndarray, sr: int, ir_path: Path) -> np.ndarray:
    """Optional externally measured/calibrated WAV IR; no such files bundled."""
    ir, ir_sr = load_audio(ir_path)
    ir = resample_exact(ir, ir_sr, sr).astype(np.float64)
    ir = ir[: min(len(ir), round(0.08 * sr))]
    if len(ir) == 0 or np.max(np.abs(ir)) < 1e-6:
        raise ValueError(f"Invalid measured impulse response: {ir_path}")
    # Trim pre-trigger silence. Relative tap heights, not absolute calibration.
    ir = ir[np.argmax(np.abs(ir)) :]
    ir = ir / np.max(np.abs(ir))
    return signal.lfilter(ir, [1], x)


def _colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if color == "white":
        noise = white
    elif color == "pink":
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n)
        # Floor at approximately 80 Hz at 16 kHz; prevents LF divergence.
        spectrum *= 1 / np.sqrt(np.maximum(freqs, 0.005))
        noise = np.fft.irfft(spectrum, n=n)
    else:
        raise ValueError(f"Unknown noise color: {color}")
    noise -= noise.mean()
    return noise / max(np.sqrt(np.mean(noise * noise)), 1e-12)


def _mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """G.711-style 8-bit mu-law quantization, with no network packet loss."""
    mu = 255.0
    v = np.clip(x, -1, 1)
    companded = np.sign(v) * np.log1p(mu * np.abs(v)) / np.log1p(mu)
    quantized = np.round((companded + 1) * 127.5) / 127.5 - 1
    return np.sign(quantized) * np.expm1(np.abs(quantized) * np.log1p(mu)) / mu


def _opus_roundtrip(x: np.ndarray, sr: int, bitrate_kbps: int) -> np.ndarray:
    """Encode/decode real Opus with ffmpeg; fail explicitly if unavailable."""
    original_n = len(x)
    work = resample_exact(x, sr, 16_000)
    try:
        encoded = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le",
             "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-c:a", "libopus",
             "-application", "audio", "-b:a", f"{bitrate_kbps}k", "-vbr", "off",
             "-f", "ogg", "pipe:1"],
            input=work.astype("<f4").tobytes(), capture_output=True, check=True,
        )
        decoded = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1",
             "-ar", "16000", "pipe:1"],
            input=encoded.stdout, capture_output=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", b"")
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")[:300]
        raise RuntimeError(f"Opus profile requires ffmpeg with libopus: {detail}") from exc
    pcm = np.frombuffer(decoded.stdout, dtype="<f4")
    if not len(pcm):
        raise RuntimeError("Opus decode returned no audio")
    result = resample_exact(pcm, 16_000, sr)
    if len(result) < original_n:
        result = np.pad(result, (0, original_n - len(result)))
    return result[:original_n]


def augment(audio: np.ndarray, sr: int, profile: str | None = None,
            seed: int | None = None, *, return_metadata: bool = False,
            allow_heldout: bool = False,
            profile_path: str | Path = DEFAULT_PROFILES) -> np.ndarray | tuple[np.ndarray, dict]:
    """Simulate a virtual phone without changing sr or duration.

    profile=None draws uniformly from TRAIN profiles only. A heldout name
    requires allow_heldout=True, used by the test-only stress generator.
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or len(x) < 32 or not np.isfinite(x).all() or sr <= 0:
        raise ValueError("Expected finite mono audio (>=32 samples) and a positive sr")
    config = load_profiles(profile_path)
    rng = np.random.default_rng(seed)
    if profile is None:
        profile = str(rng.choice(sorted(config["train"])))
    if profile in config["train"]:
        group = "train"
    elif profile in config["heldout"]:
        if not allow_heldout:
            raise ValueError("Held-out profiles require allow_heldout=True for test-only stress")
        group = "heldout"
    else:
        raise ValueError(f"Unknown virtual phone profile: {profile}")
    params = config[group][profile]
    highpass = _draw(params["highpass_hz"], rng)
    lowpass = min(_draw(params["lowpass_hz"], rng), sr * 0.47)
    if not 0 < highpass < lowpass:
        raise ValueError("High-pass must be below low-pass and Nyquist")
    sos = signal.butter(3, [highpass, lowpass], btype="bandpass", fs=sr,
                        output="sos")
    y = signal.sosfiltfilt(sos, x)
    y = _apply_eq(y, sr, params["eq_hz"], params["eq_db"])
    if params.get("ir_wav"):
        y = _apply_measured_ir(y, sr, Path(profile_path).parent / params["ir_wav"])
        ir_mode = "measured"
    else:
        y = _apply_synthetic_ir(y, sr, params["ir_taps_ms_gain"])
        ir_mode = "synthetic"
    snr_db = _draw(params["snr_db"], rng)
    signal_rms = np.sqrt(np.mean(y * y))
    noise = _colored_noise(len(y), params["noise_color"], rng)
    # Skip noise on genuinely silent input; quality_flags marks it separately.
    if signal_rms > 1e-8:
        y += noise * signal_rms / (10 ** (snr_db / 20))
    gain_db = _draw(params["gain_db"], rng)
    y *= 10 ** (gain_db / 20)
    threshold = _draw(params["clip_threshold"], rng)
    clipped_fraction = float(np.mean(np.abs(y) > threshold))
    y = np.clip(y, -threshold, threshold)
    roundtrip_hz = params.get("roundtrip_hz")
    if roundtrip_hz:
        y = resample_exact(resample_exact(y, sr, int(roundtrip_hz)),
                           int(roundtrip_hz), sr).astype(np.float64)
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        y = y[:len(x)]
    codec = params.get("codec", "none")
    if codec == "mulaw":
        y = _mulaw_roundtrip(y)
    elif codec == "opus":
        y = _opus_roundtrip(y, sr, int(params["opus_bitrate_kbps"]))
    elif codec != "none":
        raise ValueError(f"Unsupported codec: {codec}")
    result = np.asarray(y, dtype=np.float32)
    if len(result) != len(x) or not np.isfinite(result).all():
        raise RuntimeError("Augmentation failed to preserve valid audio and length")
    metadata = {
        "profile": profile, "partition": group, "seed": seed,
        "highpass_hz": round(highpass, 3), "lowpass_hz": round(lowpass, 3),
        "ir_mode": ir_mode, "snr_db": round(snr_db, 3),
        "gain_db": round(gain_db, 3), "clip_threshold": round(threshold, 4),
        "precodec_clipped_fraction": round(clipped_fraction, 6),
        "roundtrip_hz": roundtrip_hz, "codec": codec,
    }
    return (result, metadata) if return_metadata else result
