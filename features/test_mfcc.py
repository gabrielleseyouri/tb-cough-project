"""Visualize the real test_cough.wav clip using the shared MFCC settings.

Run from the repository root with: python features/test_mfcc.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save an image without requiring a GUI or notebook.
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .config import DEFAULT_CONFIG
    from .features import extract_mfcc, load_audio
else:
    from config import DEFAULT_CONFIG
    from features import extract_mfcc, load_audio


def main() -> None:
    directory = Path(__file__).resolve().parent
    input_path = directory / "test_cough.wav"
    output_path = directory / "test_cough_mfcc.png"
    if not input_path.is_file():
        raise FileNotFoundError(f"Test audio not found: {input_path}")

    audio, sr = load_audio(input_path, DEFAULT_CONFIG)
    mfcc = extract_mfcc(audio, sr, DEFAULT_CONFIG)
    if not np.isfinite(mfcc).all():
        raise ValueError("MFCC extraction produced nonfinite coefficients.")

    # Frame centers are separated by hop_length / sr seconds.
    step = DEFAULT_CONFIG.hop_length / sr
    offset = 0 if DEFAULT_CONFIG.center else DEFAULT_CONFIG.n_fft / (2 * sr)
    extent = (offset - step / 2, offset + (mfcc.shape[1] - 0.5) * step,
              -0.5, mfcc.shape[0] - 0.5)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    heatmap = ax.imshow(mfcc, origin="lower", aspect="auto", interpolation="nearest",
                        extent=extent, cmap="magma")
    ax.set(title="MFCC: test_cough.wav (16 kHz)", xlabel="Time (s)",
           ylabel="MFCC coefficient index")
    ax.set_xlim(0, len(audio) / sr)
    ax.set_yticks(np.arange(0, mfcc.shape[0], 2))
    fig.colorbar(heatmap, ax=ax, label="MFCC value")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Sample rate: {sr} Hz; duration: {len(audio) / sr:.3f} s")
    print(f"MFCC shape: {mfcc.shape} (coefficients, frames)")
    print(f"Saved heatmap: {output_path}")


if __name__ == "__main__":
    main()
