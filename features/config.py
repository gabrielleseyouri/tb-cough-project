"""Shared, explicit settings for the MFCC baseline (all times in samples)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MFCCConfig:
    sample_rate: int = 16000
    n_mfcc: int = 20
    n_mels: int = 64
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms at 16 kHz
    window: str = "hann"
    center: bool = True
    pad_mode: str = "constant"
    power: float = 2.0
    fmin: float = 0.0
    fmax: float = 8000.0
    htk: bool = False
    mel_norm: str = "slaney"
    amin: float = 1e-10
    top_db: float = 80.0
    dct_type: int = 2
    norm: str = "ortho"
    lifter: float = 0.0
    res_type: str = "soxr_hq"

    def __post_init__(self):
        if self.sample_rate != 16000:
            raise ValueError("The project requires a target sample rate of 16000 Hz.")
        for name in ("n_mfcc", "n_mels", "n_fft", "win_length", "hop_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.n_mfcc > self.n_mels:
            raise ValueError("n_mfcc must not exceed n_mels.")
        if self.win_length > self.n_fft:
            raise ValueError("win_length must not exceed n_fft.")
        if not 0 <= self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("Require 0 <= fmin < fmax <= 8000 Hz.")
        if not self.power > 0 or not self.amin > 0 or not self.top_db >= 0:
            raise ValueError("power and amin must be positive; top_db must be nonnegative.")
        if self.dct_type not in (1, 2, 3):
            raise ValueError("dct_type must be 1, 2, or 3.")
        if self.norm not in (None, "ortho") or (self.dct_type == 1 and self.norm is not None):
            raise ValueError("Invalid DCT normalization.")
        if not self.lifter >= 0:
            raise ValueError("lifter must be nonnegative.")


DEFAULT_CONFIG = MFCCConfig()
