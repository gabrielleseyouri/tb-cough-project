"""Synthetic checks; no Drive data or downloads.

Run: python -m unittest discover -s models -p test_baseline3_aug.py -v
FFmpeg is checked separately; waveform fixtures exercise real non-Opus profiles.
"""

import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import joblib
import numpy as np
import pandas as pd
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'models/baseline3_aug.ipynb').read_text(encoding='utf-8'))


def source(index):
    return ''.join(NOTEBOOK['cells'][index]['source'])


@contextmanager
def override(scope, **values):
    previous = {name: scope[name] for name in values}
    scope.update(values)
    try:
        yield
    finally:
        scope.update(previous)


@contextmanager
def runtime(non_opus=True):
    """Run actual embedded setup and prepare a participant-disjoint cohort."""
    previous_path = sys.path.copy()
    mounted = []
    colab = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        sources = root / 'remote_sources'
        sources.mkdir()
        scope = {}
        try:
            with patch.dict(sys.modules, {'google.colab': colab}), \
                    patch('tempfile.mkdtemp', return_value=str(sources)), redirect_stdout(io.StringIO()):
                exec(compile(source(1), '<Colab setup>', 'exec'), scope)
            assert mounted == ['/content/drive']
            scope.update(PROJECT=root / 'project', DATA=root / 'project/data', CODA=root / 'audio')
            scope['DATA'].mkdir(parents=True)
            (scope['CODA'] / 'Solicited_coughs').mkdir(parents=True)
            with redirect_stdout(io.StringIO()):
                exec(compile(source(3), '<imports and settings>', 'exec'), scope)
            rows, participants = [], []
            names = sorted(scope['load_profiles']()['train'])
            for split in ['train', 'val', 'test_in', 'test_country']:
                for label in [0, 1]:
                    for k in range(6 if split == 'train' else 2):
                        candidate = k
                        while True:
                            pid = f'{split}-{label}-{candidate:04d}'
                            family = names[scope['stable_seed'](20261109, 'profile', pid, 0) % len(names)]
                            if not non_opus or family != 'train_opus_bright':
                                break
                            candidate += 100
                        country = 'MG' if split == 'test_country' else 'A'
                        participants.append(dict(participant=pid, country=country, tb_label=label, split=split))
                        for clip in range(2):
                            usable = not (split == 'train' and k == 5)
                            rate = 44100 if clip == 0 else 16000
                            seconds = (0.65 if split == 'train' else 0.5) if clip else 0.3
                            t = np.arange(round(rate * seconds)) / rate
                            wave = (0.2 * np.sin(2 * np.pi * (450 + 900 * label) * t)
                                    * np.exp(-((t - 0.065) / 0.035) ** 2) + 0.025).astype(np.float32)
                            if clip == 0:
                                wave = np.stack([wave, wave * 0.7], axis=1)
                            relative = f'Solicited_coughs/{pid}-{clip}.wav'
                            sf.write(scope['CODA'] / relative, wave, rate, subtype='FLOAT')
                            # Exercise cross-platform manifest paths.
                            rows.append(dict(clip_path=relative.replace('/', '\\') if clip == 0 else relative,
                                             participant=pid, country=country, tb_label=label,
                                             split=split, usable=usable))
            pd.DataFrame(rows).to_csv(scope['DATA'] / 'manifest.csv', index=False)
            part = pd.DataFrame(participants)
            part.to_csv(scope['DATA'] / 'participants.csv', index=False)
            part[['participant', 'split']].to_csv(scope['DATA'] / 'splits.csv', index=False)
            with redirect_stdout(io.StringIO()):
                exec(compile(source(5), '<validate CSVs>', 'exec'), scope)
                exec(compile(source(7), '<full-manifest allocation>', 'exec'), scope)
            yield scope
        finally:
            sys.path[:] = previous_path
            for name in list(sys.modules):
                if name in {'features', 'config', 'augment'} or name.startswith('augment.'):
                    sys.modules.pop(name, None)
            import matplotlib.pyplot as plt
            plt.close('all')


class Baseline3AugTests(unittest.TestCase):
    def test_exact_snapshots_remote_dependencies_and_unchanged_training(self):
        for cell in NOTEBOOK['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
        baseline = json.loads((ROOT / 'models/baseline3.ipynb').read_text(encoding='utf-8'))
        for augmented, original in [(10, 8), (12, 10), (14, 12)]:
            self.assertEqual(source(augmented), ''.join(baseline['cells'][original]['source']).strip())
        with runtime() as scope:
            for name, text in scope['EMBEDDED_MODEL_FILES'].items():
                if name != 'requirements-aug.txt':
                    original = ROOT / name if name.startswith('augment/') else ROOT / 'models' / name
                    self.assertEqual(text, original.read_text(encoding='utf-8'))
                self.assertEqual((scope['MODELS_DIR'] / name).read_text(encoding='utf-8'), text)
            with patch('subprocess.check_call') as install:
                exec(compile(source(2), '<install dependencies>', 'exec'), scope)
            install.assert_called_once_with(
                [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(scope['REQUIREMENTS_PATH'])],
                cwd=str(scope['MODELS_DIR']))

    def test_augmented_cache_real_mfcc_full_forest_grid_exports_and_reuse(self):
        with runtime() as scope, redirect_stdout(io.StringIO()):
            original_cache = scope['DATA'] / 'baseline2_mfcc_matrices.npz'
            original_cache.write_bytes(b'original raw cache sentinel')
            plan_hash = hashlib.sha256(scope['PHONE_PLAN_PATH'].read_bytes()).hexdigest()
            self.assertEqual(len(scope['phone_plan']), len(scope['part']))
            self.assertGreater(len(scope['missing_people']), 0)
            self.assertTrue(set(scope['missing_people'].participant) <= set(scope['phone_plan']))
            real_transform = scope['transform_train']
            calls = []

            def observed_transform(audio, sr, **kwargs):
                self.assertEqual(scope['phone_plan'][kwargs['participant_id']]['split'], 'train')
                self.assertAlmostEqual(float(audio.mean()), 0, places=6)
                result = real_transform(audio, sr, **kwargs)
                repeated = real_transform(audio, sr, **kwargs)
                np.testing.assert_array_equal(result[0], repeated[0])
                self.assertEqual(result[1], repeated[1])
                if result[1]['phone_condition'] == 'clean':
                    np.testing.assert_array_equal(result[0], audio)
                else:
                    self.assertGreater(float(np.linalg.norm(result[0] - audio)), 0.001)
                calls.append(kwargs)
                return result

            with override(scope, transform_train=observed_transform):
                exec(compile(source(9), '<augmented extraction/cache>', 'exec'), scope)
            self.assertEqual(len(calls), scope['clips'].split.eq('train').sum())
            logs = scope['augmentation_frame']
            self.assertEqual(set(logs.phone_condition), {'clean', 'phone_sim'})
            self.assertEqual(set(logs.loc[logs.phone_condition.eq('phone_sim'), 'profile']),
                             {'train_budget_soft', 'train_wide_clean'})
            self.assertTrue(logs.loc[logs.split.ne('train'), 'phone_condition'].eq('clean').all())
            # Clean matrices match shared preparation + the original MFCC extractor.
            for row, matrix, log in zip(scope['clips'].itertuples(index=False),
                                        scope['mfcc_matrices'], scope['augmentation_logs']):
                audio, sr = scope['load_audio'](scope['CODA'] / row.clip_path.replace('\\', '/'), scope['CONFIG'])
                canonical = scope['prepare'](audio, sr, target_seconds=None)
                clean = scope['extract_mfcc'](canonical, sr, scope['CONFIG'])
                self.assertEqual(matrix.shape, clean.shape)
                self.assertEqual(matrix.dtype, np.float32)
                if log['phone_condition'] == 'clean':
                    np.testing.assert_array_equal(matrix, clean)
                else:
                    self.assertFalse(np.array_equal(matrix, clean))
            before = [matrix.copy() for matrix in scope['mfcc_matrices']]
            exec(compile(source(10), '<unchanged padding/pooling>', 'exec'), scope)
            exec(compile(source(12), '<unchanged 300-tree forest search>', 'exec'), scope)
            self.assertEqual(len(scope['validation_search']), 8 * 17)
            self.assertEqual(len(scope['candidates']), 8)
            self.assertTrue(all(len(m.named_steps['randomforestclassifier'].estimators_) == 300
                                for m in scope['candidates'].values()))
            train = scope['people'].split.eq('train').to_numpy()
            self.assertEqual(scope['model'].named_steps['standardscaler'].n_samples_seen_, train.sum())
            np.testing.assert_allclose(scope['model'].named_steps['standardscaler'].mean_,
                                       scope['X'][train].mean(axis=0))
            self.assertEqual(len(scope['people']), scope['clips'].participant.nunique())
            exec(compile(source(14), '<validation/test evaluation>', 'exec'), scope)
            exec(compile(source(16), '<save outputs>', 'exec'), scope)
            out = scope['OUT']
            saved = json.loads((out / 'config.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['augmentation']['epoch'], 0)
            self.assertEqual(saved['feature_cache_sha256'], scope['cache_metadata']['npz_sha256'])
            self.assertEqual((out / 'phone_plan.csv').read_bytes(), scope['PHONE_PLAN_PATH'].read_bytes())
            np.testing.assert_allclose(joblib.load(out / 'model.joblib').predict_proba(scope['X'])[:, 1],
                                       scope['people'].score)
            self.assertEqual(np.load(out / 'embeddings.npy').shape, scope['X'].shape)
            for name in ['scores.csv', 'metrics.csv', 'validation_search.csv', 'reference_metrics.csv',
                         'comparison.csv', 'excluded_participants.csv', 'confusion_matrices.png',
                         'augmentation_logs.csv', 'feature_cache.meta.json']:
                self.assertTrue((out / name).is_file(), name)
            # Cache-only reruns reproduce exact arrays without WAV reads or FFmpeg.
            cache_bytes = scope['CACHE_NPZ'].read_bytes()
            exec(compile(source(7), '<repeated allocation>', 'exec'), scope)
            self.assertEqual(hashlib.sha256(scope['PHONE_PLAN_PATH'].read_bytes()).hexdigest(), plan_hash)
            forbidden = unittest.mock.Mock(side_effect=AssertionError('Audio/augmentation ran on a cache hit'))
            with override(scope, load_audio=forbidden, transform_train=forbidden), \
                    patch('subprocess.run', side_effect=AssertionError('FFmpeg ran on a cache hit')):
                exec(compile(source(9), '<cache-only reuse>', 'exec'), scope)
            self.assertEqual(scope['CACHE_NPZ'].read_bytes(), cache_bytes)
            self.assertEqual(original_cache.read_bytes(), b'original raw cache sentinel')
            for expected, actual in zip(before, scope['mfcc_matrices']):
                np.testing.assert_array_equal(expected, actual)
            settings = scope['cache_settings']
            for changed in [dict(settings, augmentation=dict(settings['augmentation'], epoch=1)),
                            dict(settings, feature_code_sha256={}),
                            dict(settings, usable_splits_sha256='changed')]:
                with override(scope, cache_settings=changed), self.assertRaisesRegex(ValueError, 'settings changed'):
                    scope['read_matrix_cache']()
            with override(scope, clips=scope['clips'].iloc[::-1].reset_index(drop=True)), \
                    self.assertRaisesRegex(ValueError, 'log does not match'):
                scope['read_matrix_cache']()
            scope['CACHE_NPZ'].write_bytes(cache_bytes + b'corruption')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                scope['read_matrix_cache']()

    def test_missing_opus_fails_before_reading_audio(self):
        with runtime(non_opus=False) as scope, redirect_stdout(io.StringIO()):
            forbidden = unittest.mock.Mock(side_effect=AssertionError('Audio loaded before preflight'))
            with override(scope, load_audio=forbidden), patch('shutil.which', return_value=None), \
                    self.assertRaisesRegex(RuntimeError, 'Install system FFmpeg with libopus'):
                exec(compile(source(9), '<missing FFmpeg preflight>', 'exec'), scope)
            forbidden.assert_not_called()
            self.assertFalse(scope['CACHE_NPZ'].exists())


if __name__ == '__main__':
    unittest.main()
