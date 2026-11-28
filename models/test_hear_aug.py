"""Actual phone transforms + deterministic test encoder; no pretrained model download.

Run: python -m unittest discover -s models -p test_hear_aug.py -v
"""

import ast
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import soundfile as sf

from test_baseline3_aug import runtime as baseline_runtime, source as baseline_source
from test_hear import FakeEncoder


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'models/hear_aug.ipynb').read_text(encoding='utf-8'))


def source(index):
    return ''.join(NOTEBOOK['cells'][index]['source'])


@contextmanager
def notebook_runtime(reference=True, non_opus=True):
    previous = {name: sys.modules.get(name) for name in ['hear_utils', 'hear_aug_utils']}
    with baseline_runtime(non_opus=non_opus) as producer, redirect_stdout(io.StringIO()):
        # Exercise long-clip handling: augmentation must precede the unchanged windows.
        row = producer['clips'].loc[producer['clips'].split.eq('train')].iloc[0]
        rate = 22050
        t = np.arange(round(2.1 * rate)) / rate
        wave = (0.1 * np.sin(2 * np.pi * 730 * t) + 0.03).astype(np.float32)
        sf.write(producer['CODA'] / row.clip_path.replace('\\', '/'), wave, rate, subtype='FLOAT')
        if reference:
            exec(compile(baseline_source(9), '<baseline3_aug reference cache>', 'exec'), producer)
        sources = producer['PROJECT'].parent / 'hear_aug_remote_sources'
        sources.mkdir()
        scope = {}
        mounted = []
        fake_colab = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append))
        try:
            with patch.dict(sys.modules, {'google.colab': fake_colab}), \
                    patch('tempfile.mkdtemp', return_value=str(sources)):
                exec(compile(source(1), '<hear_aug remote setup>', 'exec'), scope)
            assert mounted == ['/content/drive']
            scope.update(PROJECT=producer['PROJECT'], DATA=producer['DATA'], CODA=producer['CODA'])
            exec(compile(source(3), '<hear_aug imports/defaults>', 'exec'), scope)
            exec(compile(source(5), '<hear_aug CSV validation>', 'exec'), scope)
            scope['HeAREncoder'] = FakeEncoder
            yield scope
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


class HeARAugTests(unittest.TestCase):
    def test_unchanged_training_scoring_snapshots_and_remote_dependencies(self):
        original = json.loads((ROOT / 'models/hear.ipynb').read_text(encoding='utf-8'))
        for index in [2, 5, 9, 11, 15]:
            self.assertEqual(source(index), ''.join(original['cells'][index]['source']))
        self.assertTrue(source(3).startswith(''.join(original['cells'][3]['source'])))
        for cell in NOTEBOOK['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        with notebook_runtime() as scope:
            for name, text in scope['EMBEDDED_MODEL_FILES'].items():
                if name != 'requirements-hear-aug.txt':
                    original = ROOT / name if name.startswith('augment/') else ROOT / 'models' / name
                    self.assertEqual(text, original.read_text(encoding='utf-8'), name)
                self.assertEqual((scope['MODELS_DIR'] / name).read_text(encoding='utf-8'), text)
            with patch('subprocess.check_call') as install:
                exec(compile(source(2), '<remote requirements>', 'exec'), scope)
            install.assert_called_once_with(
                [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(scope['REQUIREMENTS_PATH'])],
                cwd=str(scope['MODELS_DIR']))
            self.assertIn('-r requirements-hear.txt', scope['REQUIREMENTS_PATH'].read_text())
            self.assertTrue((scope['MODELS_DIR'] / 'augment/requirements.txt').is_file())

    def test_real_augmentation_before_windows_two_level_training_exports_and_cache_reuse(self):
        with notebook_runtime() as scope, redirect_stdout(io.StringIO()):
            untouched = {path: path.read_bytes() for path in scope['DATA'].iterdir() if path.is_file()}
            clean_cache = scope['DATA'] / 'hear_embeddings.npz'
            clean_cache.write_bytes(b'clean HeAR cache must remain unchanged')
            module = sys.modules['hear_aug_utils']
            real_transform = module.transform_train
            calls = []

            def observed_transform(audio, sr, **kwargs):
                self.assertEqual(kwargs['phone_plan'][kwargs['participant_id']]['split'], 'train')
                self.assertAlmostEqual(float(audio.mean()), 0, places=6)
                altered, log = real_transform(audio, sr, **kwargs)
                repeated, repeated_log = real_transform(audio, sr, **kwargs)
                np.testing.assert_array_equal(altered, repeated)
                self.assertEqual(log, repeated_log)
                self.assertEqual(altered.shape, audio.shape)
                if log['phone_condition'] == 'clean':
                    np.testing.assert_array_equal(altered, audio)
                else:
                    self.assertFalse(np.array_equal(altered, audio))
                calls.append(kwargs)
                return altered, log

            # These conflicting defaults must be replaced by the existing MFCC view.
            scope.update(AUG_SEED=99, AUG_EPOCH=99, CLEAN_FRACTION=0.1)
            with patch.object(module, 'transform_train', side_effect=observed_transform):
                exec(compile(source(7), '<augmented HeAR extraction>', 'exec'), scope)
            self.assertEqual(scope['AUG_SEED'], 20261109)
            self.assertEqual(scope['AUG_EPOCH'], 0)
            self.assertEqual(len(calls), scope['clips'].split.eq('train').sum())
            self.assertGreater(scope['window_counts'].max(), 1)
            self.assertEqual(scope['hear_embeddings'].shape, (len(scope['clips']), 512))
            self.assertEqual(scope['hear_embeddings'].dtype, np.float32)
            with np.load(scope['DATA'] / 'baseline3_aug_mfcc_matrices.npz', allow_pickle=False) as saved:
                expected_logs = [json.loads(str(log)) for log in saved['augmentation_logs']]
            self.assertEqual(scope['augmentation_logs'], expected_logs)
            # Verify embeddings from independently reconstructed, whole-clip augmented audio.
            from features import load_audio
            for i, row in enumerate(scope['clips'].itertuples(index=False)):
                audio, sr = load_audio(module.audio_path(scope['CODA'], row.clip_path))
                canonical = module.prepare(audio, sr, target_seconds=None)
                if row.split == 'train':
                    canonical, _ = real_transform(canonical, sr, participant_id=str(row.participant),
                        clip_id=str(row.clip_path), epoch=0, phone_plan=scope['phone_plan'], global_seed=20261109)
                windows, length = module.audio_windows(canonical, sr)
                self.assertEqual(scope['audio_lengths'][i], length)
                self.assertEqual(scope['window_counts'][i], len(windows))
                expected = FakeEncoder()(windows).mean(axis=0)
                np.testing.assert_allclose(scope['hear_embeddings'][i], expected, atol=1e-7)
                if row.split != 'train':
                    self.assertEqual(scope['augmentation_logs'][i]['phone_condition'], 'clean')
            cache_before = (scope['CACHE_NPZ'].read_bytes(), scope['CACHE_META'].read_bytes())
            # Historical extraction versions must survive cache-only training.
            meta = json.loads(cache_before[1])
            meta['extraction_versions']['numpy'] = 'historical-extraction-version'
            scope['CACHE_META'].write_text(json.dumps(meta), encoding='utf-8')
            cache_before = (scope['CACHE_NPZ'].read_bytes(), scope['CACHE_META'].read_bytes())
            scope['HeAREncoder'] = Mock(side_effect=AssertionError('Encoder accessed on cache hit'))
            with patch('soundfile.read', side_effect=AssertionError('Audio accessed on cache hit')), \
                    patch.object(module, 'transform_train', side_effect=AssertionError('Augmentation on cache hit')), \
                    patch.object(module, 'check_opus_dependency', side_effect=AssertionError('FFmpeg on cache hit')), \
                    patch.dict(sys.modules, {'tensorflow': None, 'huggingface_hub': None}), \
                    patch('matplotlib.pyplot.show'):
                exec(compile(source(7), '<cached augmented HeAR>', 'exec'), scope)
                for level in ['participant', 'cough']:
                    with self.subTest(level=level):
                        scope['SELECTION_LEVEL'] = level
                        for index in [9, 11, 13, 15]:
                            exec(compile(source(index), f'<hear_aug cell {index}>', 'exec'), scope)
                        self.assertEqual(len(scope['models']), 12)
                        self.assertEqual(len(scope['validation_search']), 12 * 17)
                        self.assertEqual(set(scope['validation_search'].level), {level})
                        self.assertEqual(set(scope['threshold_search_results'].level), {'participant', 'cough'})
                        np.testing.assert_allclose(scope['people'].score,
                            scope['coughs'].groupby('participant', sort=True).score.mean())
                        self.assertEqual(scope['embeddings'].shape, (scope['clips'].participant.nunique(), 512))
                        np.testing.assert_array_equal(scope['cough_embeddings'], scope['hear_embeddings'])
                        for frame_name, metrics_name, threshold in [
                                ('people', 'metrics', scope['THRESHOLD']),
                                ('coughs', 'cough_metrics', scope['COUGH_THRESHOLD'])]:
                            frame = scope[frame_name]
                            np.testing.assert_array_equal(frame.prediction, (frame.score >= threshold).astype(int))
                            self.assertEqual(scope[metrics_name].split.tolist(), ['val', 'test_in', 'test_country'])
                            for row in scope[metrics_name].itertuples(index=False):
                                self.assertEqual(row.threshold, threshold)
                                self.assertEqual(row.tn + row.fp + row.fn + row.tp, frame.split.eq(row.split).sum())
                        train = scope['clips'].loc[scope['train_mask']]
                        counts = train.groupby('participant').size()
                        weights = len(train) / (train.participant.nunique() * train.participant.map(counts).to_numpy())
                        np.testing.assert_allclose(scope['model'].named_steps['scaler'].mean_,
                            np.average(scope['hear_embeddings'][scope['train_mask']], axis=0, weights=weights))
                        out = scope['OUT']
                        self.assertTrue(out.name.startswith('hear_aug_'))
                        config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
                        self.assertEqual(config['augmentation'], scope['augmentation_settings'])
                        self.assertEqual(config['extraction_versions']['numpy'], 'historical-extraction-version')
                        self.assertEqual(config['encoder']['resolved_revision'], FakeEncoder.resolved_revision)
                        self.assertEqual(config['architecture']['hidden_layers'], 0)
                        for name in ['scores.csv', 'predictions.csv', 'metrics.csv', 'embeddings.npy',
                            'cough_scores.csv', 'cough_predictions.csv', 'cough_metrics.csv', 'cough_embeddings.npy',
                            'validation_search.csv', 'threshold_search.csv', 'excluded_participants.csv',
                            'confusion_matrices.png', 'model.joblib', 'phone_plan.csv', 'augmentation_logs.csv',
                            'feature_cache.meta.json', 'hear_aug_utils.py', 'augment/preprocess.py']:
                            self.assertTrue((out / name).is_file(), name)
                        scores = pd.read_csv(out / 'scores.csv', dtype={'participant': str})
                        cough_scores = pd.read_csv(out / 'cough_scores.csv', dtype={'participant': str})
                        self.assertEqual(scores.participant.tolist(), scope['people'].participant.tolist())
                        self.assertEqual(cough_scores.clip_path.tolist(), scope['coughs'].clip_path.tolist())
                        self.assertEqual((out / 'phone_plan.csv').read_bytes(), scope['PHONE_PLAN_PATH'].read_bytes())
            self.assertEqual(cache_before, (scope['CACHE_NPZ'].read_bytes(), scope['CACHE_META'].read_bytes()))
            for path, content in untouched.items():
                self.assertEqual(path.read_bytes(), content)
            self.assertEqual(clean_cache.read_bytes(), b'clean HeAR cache must remain unchanged')

    def test_standalone_allocation_before_qc_and_incompatible_plan_is_preserved(self):
        with notebook_runtime(reference=False) as scope, redirect_stdout(io.StringIO()):
            plan_path = scope['DATA'] / 'baseline3_aug_phone_plan.csv'
            expected = plan_path.read_bytes()
            hidden = plan_path.with_suffix('.hidden')
            plan_path.rename(hidden)
            exec(compile(source(7), '<standalone augmented HeAR>', 'exec'), scope)
            self.assertEqual(plan_path.read_bytes(), expected)
            self.assertEqual(len(scope['phone_plan']), len(scope['part']))
            self.assertTrue(set(scope['missing_people'].participant) <= set(scope['phone_plan']))
            plan_path.write_bytes(b'incompatible existing plan')
            with self.assertRaisesRegex(ValueError, 'Existing phone plan differs'):
                scope['freeze_phone_plan'](scope['manifest_path'], plan_path)
            self.assertEqual(plan_path.read_bytes(), b'incompatible existing plan')

    def test_cache_invalidation_force_integrity_and_split_log_guard(self):
        with notebook_runtime() as scope, redirect_stdout(io.StringIO()):
            exec(compile(source(7), '<initial cache>', 'exec'), scope)
            module = sys.modules['hear_aug_utils']
            path, meta_path, settings = scope['CACHE_NPZ'], scope['CACHE_META'], scope['cache_settings']
            original = scope['hear_embeddings'].copy()
            factory = Mock(side_effect=FakeEncoder)
            rebuilt = module.load_or_extract_augmented_cache(path, meta_path, settings, scope['clips'],
                scope['CODA'], scope['phone_plan'], factory, force=True)
            self.assertEqual(factory.call_count, 1)
            np.testing.assert_array_equal(rebuilt[0], original)
            for changed in [dict(settings, usable_splits_sha256='changed'),
                            dict(settings, model=dict(settings['model'], revision='changed')),
                            dict(settings, augmentation=dict(settings['augmentation'], epoch=1))]:
                with self.assertRaises(ValueError):
                    module.read_augmented_cache(path, meta_path, changed, scope['clips'], scope['phone_plan'])
            with np.load(path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in saved.files}
            logs = [json.loads(str(log)) for log in arrays['augmentation_logs']]
            index = next(i for i, log in enumerate(logs) if log['split'] == 'val')
            logs[index].update(phone_condition='phone_sim', profile='train_budget_soft', partition='train')
            arrays['augmentation_logs'] = np.array([json.dumps(log) for log in logs], dtype=str)
            np.savez_compressed(path, **arrays)
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['npz_sha256'] = module.sha256_file(path)
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Augmentation log disagrees'):
                module.read_augmented_cache(path, meta_path, settings, scope['clips'], scope['phone_plan'])
            # Invalid augmented caches rebuild rather than falling back to clean features.
            repaired = module.load_or_extract_augmented_cache(path, meta_path, settings, scope['clips'],
                scope['CODA'], scope['phone_plan'], factory)
            self.assertEqual(factory.call_count, 2)
            np.testing.assert_array_equal(repaired[0], original)
            with path.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                module.read_augmented_cache(path, meta_path, settings, scope['clips'], scope['phone_plan'])

    def test_missing_ffmpeg_fails_before_model_or_audio_access(self):
        with notebook_runtime(reference=False, non_opus=False) as scope, redirect_stdout(io.StringIO()):
            factory = Mock(side_effect=AssertionError('Model constructed before codec preflight'))
            scope['HeAREncoder'] = factory
            with patch('shutil.which', return_value=None), \
                    patch('soundfile.read', side_effect=AssertionError('Audio read before codec preflight')), \
                    self.assertRaisesRegex(RuntimeError, 'Install system FFmpeg with libopus'):
                exec(compile(source(7), '<missing codec dependency>', 'exec'), scope)
            factory.assert_not_called()
            self.assertFalse(scope['CACHE_NPZ'].exists())


if __name__ == '__main__':
    unittest.main()
