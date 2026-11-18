"""Synthetic-only integration checks; no CODA audio or patient metadata."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

if __package__:
    from .augment import augment, load_profiles, stable_seed
    from .pipeline import read_manifest
    from .phone_plan import load_phone_plan, transform_train
    from .preprocess import load_prepared, quality_flags
else:  # Support direct script execution from this directory.
    from augment import augment, load_profiles, stable_seed
    from pipeline import read_manifest
    from phone_plan import load_phone_plan, transform_train
    from preprocess import load_prepared, quality_flags


HERE = Path(__file__).parent


class PipelineSmokeTest(unittest.TestCase):
    def test_waveform_duration_seed_and_profile_partition(self):
        sr = 44_100
        t = np.arange(sr // 2) / sr
        # A burst-like fixture checks onset retention, not realistic coughs.
        fixture = (0.3 * np.sin(2 * np.pi * 760 * t) *
                   np.exp(-((t - 0.055) / 0.022) ** 2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.wav"
            wavfile.write(path, sr, fixture)
            original_qc = quality_flags(fixture, sr)
            prepared, qc = load_prepared(path)
        self.assertEqual((len(prepared), qc["sample_rate"]), (8000, 44_100))
        self.assertAlmostEqual(original_qc["duration_s"], 0.5)
        self.assertTrue(np.argmax(abs(prepared)) < 1600)  # near 55 ms, not centered
        profiles = load_profiles()
        self.assertFalse(set(profiles["train"]) & set(profiles["heldout"]))
        s = stable_seed("demo", "participant-1", "clip-1", 0)
        x1, m1 = augment(prepared, 16_000, seed=s, return_metadata=True)
        x2, m2 = augment(prepared, 16_000, seed=s, return_metadata=True)
        np.testing.assert_array_equal(x1, x2)
        self.assertEqual(m1, m2)
        self.assertIn(m1["profile"], profiles["train"])
        self.assertEqual(len(x1), 8000)
        self.assertGreater(float(np.linalg.norm(x1 - prepared)), 0.01)
        for name in profiles["heldout"]:
            with self.assertRaisesRegex(ValueError, "Held-out"):
                augment(prepared, 16_000, profile=name, seed=s)
            altered, meta = augment(prepared, 16_000, profile=name, seed=s,
                                    return_metadata=True, allow_heldout=True)
            self.assertEqual((len(altered), meta["partition"]), (8000, "heldout"))
            self.assertTrue(np.isfinite(altered).all())

    def test_manifest_rejects_participant_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, ["clip_path", "participant_id", "country",
                                            "site", "tb_label", "split"])
                writer.writeheader()
                writer.writerow(dict(clip_path="a.wav", participant_id="p1",
                                     country="A", site="s", tb_label="1", split="train"))
                writer.writerow(dict(clip_path="b.wav", participant_id="p1",
                                     country="A", site="s", tb_label="1", split="test"))
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_manifest(path)

    def test_manifest_sample_qc_and_test_only_stress(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sr = 16_000
            t = np.arange(8000) / sr
            burst = (0.25 * np.sin(2 * np.pi * 660 * t) *
                     np.exp(-((t - 0.06) / 0.02) ** 2)).astype(np.float32)
            for filename in ("train.wav", "test.wav"):
                wavfile.write(root / filename, sr, burst)
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, ["clip_path", "participant_id", "country",
                                            "site", "tb_label", "split", "recording_type"])
                writer.writeheader()
                writer.writerow(dict(clip_path="train.wav", participant_id="p-train",
                                     country="A", site="s", tb_label="0", split="train",
                                     recording_type="solicited"))
                writer.writerow(dict(clip_path="test.wav", participant_id="p-test",
                                     country="B", site="t", tb_label="1", split="test",
                                     recording_type="solicited"))
            cmd = [sys.executable, str(HERE / "pipeline.py")]
            sample = root / "tiny.csv"
            subprocess.run(cmd + ["sample", "--manifest", str(manifest), "--out", str(sample)],
                           check=True, capture_output=True)
            with sample.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            qc_path = root / "qc.csv"
            subprocess.run(cmd + ["qc", "--manifest", str(sample),
                                  "--data-root", str(root), "--out", str(qc_path)],
                           check=True, capture_output=True)
            with qc_path.open(newline="") as f:
                self.assertEqual({r["status"] for r in csv.DictReader(f)}, {"ok"})
            out = root / "stress"
            subprocess.run(cmd + ["stress", "--manifest", str(sample),
                                  "--data-root", str(root), "--out-dir", str(out)],
                           check=True, capture_output=True)
            with (out / "stress_manifest.csv").open(newline="") as f:
                result = list(csv.DictReader(f))
            self.assertEqual(len(result), len(load_profiles()["heldout"]))
            self.assertEqual({r["source_clip_path"] for r in result}, {"test.wav"})
            for r in result:
                rate, audio = wavfile.read(out / r["clip_path"])
                self.assertEqual((rate, len(audio), r["split"]), (16_000, 8000, "test"))

    def test_clean_fraction_is_frozen_stratified_and_unmodified(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.csv"
            columns = ["clip_path", "participant_id", "country", "site",
                       "tb_label", "split", "recording_type"]
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                for site in ("clinic-1", "clinic-2"):
                    for label in ("0", "1"):
                        for i in range(10):
                            pid = f"p-{site}-{label}-{i}"
                            writer.writerow(dict(clip_path=f"{pid}.wav", participant_id=pid,
                                                 country="A", site=site, tb_label=label,
                                                 split="train", recording_type="solicited"))
                writer.writerow(dict(clip_path="val.wav", participant_id="p-val",
                                     country="A", site="clinic", tb_label="0",
                                     split="val", recording_type="solicited"))
            out = root / "phone_plan.csv"
            cmd = [sys.executable, str(HERE / "pipeline.py"), "plan",
                   "--manifest", str(manifest), "--out", str(out),
                   "--clean-fraction", "0.30"]
            subprocess.run(cmd, check=True, capture_output=True)
            first = out.read_bytes()
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(out.read_bytes(), first)
            plan = load_phone_plan(out)
            for site in ("clinic-1", "clinic-2"):
                for label in ("0", "1"):
                    rows = [r for r in plan.values() if r["split"] == "train"
                            and r["country"] == "A" and r["tb_label"] == label
                            and r["participant_id"].startswith(f"p-{site}-")]
                    self.assertEqual(sum(r["phone_condition"] == "clean" for r in rows), 3)
            self.assertEqual(plan["p-val"]["phone_condition"], "clean")
            sr = 16_000
            t = np.arange(8000) / sr
            burst = (0.3 * np.sin(2 * np.pi * 600 * t) *
                     np.exp(-((t - 0.06) / 0.02) ** 2)).astype(np.float32)
            clean_id = next(p for p, r in plan.items()
                            if r["split"] == "train" and r["phone_condition"] == "clean")
            simulated_id = next(p for p, r in plan.items()
                                if r["phone_condition"] == "phone_sim")
            clean, clean_log = transform_train(
                burst, sr, participant_id=clean_id, clip_id="c1", epoch=0, phone_plan=plan)
            np.testing.assert_array_equal(clean, burst)
            self.assertEqual(clean_log["profile"], "none")
            sim, sim_log = transform_train(
                burst, sr, participant_id=simulated_id, clip_id="c1", epoch=0,
                phone_plan=plan)
            self.assertGreater(float(np.linalg.norm(sim - burst)), 0.01)
            self.assertIn(sim_log["profile"], load_profiles()["train"])
            with self.assertRaisesRegex(ValueError, "train participant"):
                transform_train(burst, sr, participant_id="p-val", clip_id="c1",
                                epoch=0, phone_plan=plan)


if __name__ == "__main__":
    unittest.main(verbosity=2)
