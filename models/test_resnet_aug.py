"""Exercise actual baseline3_aug cache production and both ResNet scoring paths.

Run: python -m unittest discover -s models -p test_resnet_aug.py -v
No Drive data, FFmpeg, GPU, network or pretrained weights are required.
"""

import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from test_baseline3_aug import runtime as baseline_runtime, source as baseline_source


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'models/resnet_aug.ipynb').read_text(encoding='utf-8'))


def source(index):
    return ''.join(NOTEBOOK['cells'][index]['source'])


@contextmanager
def cached_runtime():
    """Produce genuine augmented MFCCs, then start the independent ResNet notebook."""
    previous_resnet_utils = sys.modules.get('resnet_utils')
    with baseline_runtime() as producer, redirect_stdout(io.StringIO()):
        exec(compile(baseline_source(9), '<baseline3_aug extraction>', 'exec'), producer)
        # ResNet should retain historical extraction versions without re-extracting.
        metadata = json.loads(producer['CACHE_META'].read_text(encoding='utf-8'))
        metadata['settings']['versions']['numpy'] = 'historical-extraction-version'
        producer['CACHE_META'].write_text(json.dumps(metadata), encoding='utf-8')
        sources = producer['PROJECT'].parent / 'resnet_remote_sources'
        sources.mkdir()
        mounted = []
        fake_colab = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append))
        scope = {}
        try:
            with patch.dict(sys.modules, {'google.colab': fake_colab}), \
                    patch('tempfile.mkdtemp', return_value=str(sources)):
                exec(compile(source(1), '<ResNet augmented remote setup>', 'exec'), scope)
            assert mounted == ['/content/drive']
            scope.update(PROJECT=producer['PROJECT'], DATA=producer['DATA'], CODA=producer['CODA'])
            exec(compile(source(3), '<ResNet imports/defaults>', 'exec'), scope)
            exec(compile(source(5), '<CSV validation>', 'exec'), scope)
            yield scope
        finally:
            if previous_resnet_utils is None:
                sys.modules.pop('resnet_utils', None)
            else:
                sys.modules['resnet_utils'] = previous_resnet_utils


class ResNetAugTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_model_training_and_two_level_cells_are_unchanged(self):
        original = json.loads((ROOT / 'models/resnet.ipynb').read_text(encoding='utf-8'))
        for index in [2, 5, 9, 11, 13, 17]:
            self.assertEqual(source(index), ''.join(original['cells'][index]['source']))
        self.assertTrue(source(3).startswith(''.join(original['cells'][3]['source'])))
        for cell in NOTEBOOK['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        with cached_runtime() as scope:
            for name, text in scope['EMBEDDED_MODEL_FILES'].items():
                path = ROOT / name if name.startswith('augment/') else ROOT / 'models' / name
                self.assertEqual(text, path.read_text(encoding='utf-8'))
                self.assertEqual((scope['MODELS_DIR'] / name).read_text(encoding='utf-8'), text)
            with patch('subprocess.check_call') as install:
                exec(compile(source(2), '<dependency installation>', 'exec'), scope)
            install.assert_called_once_with(
                [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(scope['REQUIREMENTS_PATH'])],
                cwd=str(scope['MODELS_DIR']))

    def test_both_selection_levels_train_export_reload_without_audio(self):
        with cached_runtime() as scope, redirect_stdout(io.StringIO()):
            artifacts = [scope['DATA'] / name for name in [
                'baseline3_aug_mfcc_matrices.npz', 'baseline3_aug_mfcc_matrices.meta.json',
                'baseline3_aug_phone_plan.csv']]
            before = {path: path.read_bytes() for path in artifacts}
            forbidden = AssertionError('ResNet must consume the fixed cache without audio/augmentation/FFmpeg')
            with patch('soundfile.read', side_effect=forbidden), \
                    patch('augment.phone_plan.transform_train', side_effect=forbidden), \
                    patch('augment.augment.augment', side_effect=forbidden), \
                    patch('subprocess.run', side_effect=forbidden):
                exec(compile(source(7), '<augmented cache load>', 'exec'), scope)
                original_matrices = [matrix.copy() for matrix in scope['mfcc_matrices']]
                self.assertEqual(scope['cache_settings']['versions']['numpy'], 'historical-extraction-version')
                self.assertEqual(scope['augmentation_settings']['epoch'], 0)
                self.assertTrue(scope['augmentation_frame'].loc[
                    scope['augmentation_frame'].split.ne('train'), 'phone_condition'].eq('clean').all())
                scope.update(MAX_EPOCHS=2, PATIENCE=2, BATCH_SIZE=4, DEVICE=torch.device('cpu'))
                for selection_level in ['participant', 'cough']:
                    with self.subTest(selection_level=selection_level):
                        scope['SELECTION_LEVEL'] = selection_level
                        for index in [9, 11, 13, 15, 17]:
                            exec(compile(source(index), f'<resnet_aug cell {index}>', 'exec'), scope)
                        self.assertEqual(len(scope['training_history']), 2)
                        self.assertEqual(set(scope['validation_search'].level), {selection_level})
                        self.assertEqual(set(scope['threshold_search_results'].level), {'participant', 'cough'})
                        self.assertEqual(scope['cough_embeddings'].shape, (len(scope['clips']), 512))
                        self.assertEqual(scope['embeddings'].shape, (scope['clips'].participant.nunique(), 512))
                        np.testing.assert_allclose(scope['people'].score,
                            scope['coughs'].groupby('participant', sort=True).score.mean())
                        train_values = np.concatenate([scope['mfcc_matrices'][i]
                                                       for i in scope['train_indices']], axis=1).astype(np.float64)
                        np.testing.assert_allclose(scope['normalizer']['mean'], train_values.mean(axis=1))
                        np.testing.assert_allclose(scope['normalizer']['std'],
                                                   np.maximum(train_values.std(axis=1), 1e-6))
                        for frame_name, metrics_name, threshold_name in [
                            ('people', 'metrics', 'THRESHOLD'), ('coughs', 'cough_metrics', 'COUGH_THRESHOLD')]:
                            frame = scope[frame_name]
                            np.testing.assert_array_equal(frame.prediction,
                                (frame.score.to_numpy() >= scope[threshold_name]).astype(int))
                            self.assertEqual(scope[metrics_name].split.tolist(), ['val', 'test_in', 'test_country'])
                            for row in scope[metrics_name].itertuples(index=False):
                                self.assertEqual(row.threshold, scope[threshold_name])
                                self.assertEqual(row.tn + row.fp + row.fn + row.tp, frame.split.eq(row.split).sum())
                        out = scope['OUT']
                        self.assertTrue(out.name.startswith('resnet_aug_'))
                        config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
                        self.assertTrue(config['cache_read_only'])
                        self.assertEqual(config['selection']['level'], selection_level)
                        self.assertEqual(config['augmentation'], scope['augmentation_settings'])
                        self.assertEqual(config['feature_cache_sha256'], hashlib.sha256(before[artifacts[0]]).hexdigest())
                        self.assertEqual(config['architecture']['dropout'], 0.3)
                        self.assertEqual(config['training']['weight_decay'], 1e-3)
                        self.assertEqual(config['threshold'], scope['THRESHOLD'])
                        self.assertEqual(config['cough_threshold'], scope['COUGH_THRESHOLD'])
                        scores = pd.read_csv(out / 'scores.csv', dtype={'participant': str})
                        cough_scores = pd.read_csv(out / 'cough_scores.csv', dtype={'participant': str})
                        self.assertEqual(scores.participant.tolist(), scope['people'].participant.tolist())
                        self.assertEqual(cough_scores.clip_path.tolist(), scope['coughs'].clip_path.tolist())
                        np.testing.assert_array_equal(np.load(out / 'embeddings.npy'), scope['embeddings'])
                        np.testing.assert_array_equal(np.load(out / 'cough_embeddings.npy'), scope['cough_embeddings'])
                        for name in ['metrics.csv', 'cough_metrics.csv', 'predictions.csv', 'cough_predictions.csv',
                                     'training_history.csv', 'validation_search.csv', 'threshold_search.csv',
                                     'excluded_participants.csv', 'confusion_matrices.png', 'model.pt',
                                     'augmentation_logs.csv', 'feature_cache.meta.json', 'augment/preprocess.py']:
                            self.assertTrue((out / name).is_file(), name)
                        self.assertEqual((out / 'phone_plan.csv').read_bytes(), before[artifacts[2]])
                        for expected, actual in zip(original_matrices, scope['mfcc_matrices']):
                            np.testing.assert_array_equal(expected, actual)
                exec(compile(source(7), '<cache-only reload>', 'exec'), scope)
            for path, contents in before.items():
                self.assertEqual(path.read_bytes(), contents)

    def test_missing_augmented_cache_never_falls_back_to_raw(self):
        with cached_runtime() as scope:
            (scope['DATA'] / 'baseline2_mfcc_matrices.npz').write_bytes(b'raw cache must not be used')
            required = [scope['DATA'] / name for name in ['baseline3_aug_mfcc_matrices.npz',
                'baseline3_aug_mfcc_matrices.meta.json', 'baseline3_aug_phone_plan.csv']]
            for path in required:
                hidden = path.with_suffix('.hidden')
                path.rename(hidden)
                try:
                    with self.assertRaisesRegex(FileNotFoundError, 'baseline3_aug.ipynb'):
                        exec(compile(source(7), '<missing augmented artifact>', 'exec'), scope)
                finally:
                    hidden.rename(path)

    def test_rejects_changed_manifest_plan_source_and_evaluation_augmentation(self):
        with cached_runtime() as scope, redirect_stdout(io.StringIO()):
            exec(compile(source(7), '<valid augmented cache>', 'exec'), scope)
            meta_path, npz_path = scope['CACHE_META'], scope['CACHE_NPZ']
            meta_bytes, npz_bytes = meta_path.read_bytes(), npz_path.read_bytes()
            for mutate in [
                lambda settings: settings['augmentation'].update(manifest_sha256='changed'),
                lambda settings: settings['augmentation'].update(plan_sha256='changed'),
                lambda settings: settings['feature_code_sha256'].update({'augment/augment.py': 'changed'}),
                lambda settings: settings.update(usable_splits_sha256='changed'),
            ]:
                meta = json.loads(meta_bytes)
                mutate(meta['settings'])
                meta_path.write_text(json.dumps(meta), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'cache settings'):
                    exec(compile(source(7), '<invalid cache provenance>', 'exec'), scope)
            meta_path.write_bytes(meta_bytes)
            # Even a log tamper with a recomputed checksum cannot simulate evaluation clips.
            with np.load(npz_path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in saved.files}
            logs = [json.loads(str(log)) for log in arrays['augmentation_logs']]
            index = next(i for i, log in enumerate(logs) if log['split'] == 'val')
            logs[index].update(phone_condition='phone_sim', profile='train_budget_soft', partition='train')
            arrays['augmentation_logs'] = np.array([json.dumps(log) for log in logs], dtype=str)
            np.savez_compressed(npz_path, **arrays)
            meta = json.loads(meta_bytes)
            meta['npz_sha256'] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Augmentation log disagrees'):
                exec(compile(source(7), '<evaluation simulation tamper>', 'exec'), scope)
            npz_path.write_bytes(npz_bytes)
            meta_path.write_bytes(meta_bytes)
            npz_path.write_bytes(npz_bytes + b'corruption')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                exec(compile(source(7), '<corrupt NPZ>', 'exec'), scope)


if __name__ == '__main__':
    unittest.main()
