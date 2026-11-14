"""Run from the repository root: python -m unittest features.test_features."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from features.config import MFCCConfig
from features.features import extract_mfcc, extract_file_mfcc, iter_manifest_mfcc, resample_audio


class FeatureTests(unittest.TestCase):
    def test_resampling_preserves_duration_and_frequency(self):
        sr = 44100
        audio = np.sin(2 * np.pi * 1000 * np.arange(sr // 2) / sr).astype("float32")
        mono = resample_audio(np.column_stack([audio, audio]), sr)
        self.assertEqual(mono.shape, (8000,))
        frequency = np.fft.rfftfreq(len(mono), 1 / 16000)[np.abs(np.fft.rfft(mono)).argmax()]
        self.assertAlmostEqual(frequency, 1000)
        self.assertEqual(extract_mfcc(audio, sr).shape, (20, 51))
        np.testing.assert_allclose(resample_audio(mono, 16000), mono)

    def test_silence_and_variable_lengths(self):
        for length in [5440, 8000]:
            mfcc = extract_mfcc(np.zeros(length, dtype="float32"), 16000, MFCCConfig(n_mfcc=13))
            self.assertEqual(mfcc.shape, (13, 1 + length // 160))
            self.assertEqual(mfcc.dtype, np.float32)
            self.assertTrue(np.isfinite(mfcc).all())

    def test_invalid_inputs(self):
        for audio in [np.array([]), np.array([np.nan]), np.zeros(10, dtype="int16")]:
            with self.assertRaises(ValueError):
                extract_mfcc(audio, 16000)
        with self.assertRaises(ValueError):
            resample_audio(np.zeros(10, dtype="float32"), 0)
        with self.assertRaises(ValueError):
            MFCCConfig(n_mfcc=65)

    def test_files_manifest_qc_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Solicited_coughs").mkdir()
            audio = np.random.default_rng(42).normal(0, 0.1, 22050).astype("float32")
            path = root / "Solicited_coughs" / "clip.wav"
            sf.write(path, audio, 44100, subtype="FLOAT")
            np.testing.assert_allclose(extract_file_mfcc(path), extract_mfcc(audio, 44100))
            manifest = root / "manifest.csv"
            rows = [
                dict(clip_path="missing.wav", participant="p0", split="train", usable="False"),
                dict(clip_path="Solicited_coughs/clip.wav", participant="p2", split="test_country", usable="True"),
                dict(clip_path="Solicited_coughs/clip.wav", participant="p1", split="train", usable="True"),
            ]
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            extracted = list(iter_manifest_mfcc(manifest, root))
            self.assertEqual([row for row, _ in extracted], rows[1:])
            self.assertEqual(extracted[0][1].shape, (20, 51))
            manifest.write_text("clip_path,participant,split\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_manifest_mfcc(manifest, root))
            self.assertEqual(list(iter_manifest_mfcc(manifest, root, usable_only=False)), [])


if __name__ == "__main__":
    unittest.main()
