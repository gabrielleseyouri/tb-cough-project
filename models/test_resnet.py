"""Synthetic checks; no Drive data, GPU, pretrained download or pytest required.

Run: python -m unittest discover -s models -p test_resnet.py -v
"""

import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from resnet_utils import (
    ResNet18TB, aggregate_participants, evaluate_scores,
    fit_normalizer, padded_input, read_mfcc_cache, threshold_search,
)


ROOT = Path(__file__).resolve().parents[1]


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_remote_setup_and_requirements_without_local_repository(self):
        notebook = json.loads((ROOT / 'models/resnet.ipynb').read_text(encoding='utf-8'))
        setup = ''.join(notebook['cells'][1]['source'])
        install = ''.join(notebook['cells'][2]['source'])
        mounted = []
        fake_colab = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append))
        with tempfile.TemporaryDirectory() as tmp:
            runtime_sources = Path(tmp) / 'runtime_sources'
            runtime_sources.mkdir()
            scope = {}
            # Simulate Colab without access to the local repository or cloud audio.
            with patch.dict(sys.modules, {'google.colab': fake_colab}), \
                    patch('tempfile.mkdtemp', return_value=str(runtime_sources)), \
                    patch('subprocess.check_call') as pip_call, \
                    contextlib.redirect_stdout(io.StringIO()):
                original_path = sys.path.copy()
                try:
                    exec(compile(setup, '<remote setup>', 'exec'), scope)
                    exec(compile(install, '<remote dependencies>', 'exec'), scope)
                finally:
                    sys.path[:] = original_path
            self.assertEqual(mounted, ['/content/drive'])
            requirements = runtime_sources / 'requirements-resnet.txt'
            self.assertEqual(scope['REQUIREMENTS_PATH'], requirements.resolve())
            pip_call.assert_called_once_with(
                [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(requirements.resolve())],
                cwd=str(runtime_sources))
            self.assertTrue((requirements.parent / 'requirements.txt').is_file())
            for name, content in scope['EMBEDDED_MODEL_FILES'].items():
                self.assertEqual((runtime_sources / name).read_text(encoding='utf-8'), content)

    def test_cache_roundtrip_and_stale_or_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, meta = Path(tmp) / 'mfcc.npz', Path(tmp) / 'mfcc.meta.json'
            matrices = [np.full((20, n), -n, dtype=np.float32) for n in [3, 5]]
            keys = pd.DataFrame(dict(clip_path=['a.wav', 'b.wav'], participant=['001', '002']))
            settings = {'representation': 'mfcc', 'sample_rate': 16000}
            import hashlib
            offsets = np.array([0, 3, 8], dtype=np.int64)
            np.savez_compressed(path, mfcc_values=np.concatenate(matrices, axis=1),
                offsets=offsets, frame_lengths=np.diff(offsets),
                clip_paths=keys.clip_path.to_numpy(dtype=str),
                participants=keys.participant.to_numpy(dtype=str))
            meta.write_text(json.dumps(dict(settings=settings,
                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())), encoding='utf-8')
            loaded = read_mfcc_cache(path, meta, settings, keys, 20)
            for a, b in zip(matrices, loaded):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                read_mfcc_cache(path, meta, dict(settings, sample_rate=8000), keys, 20)
            with self.assertRaises(ValueError):
                read_mfcc_cache(path, meta, settings, keys.iloc[::-1].reset_index(drop=True), 20)
            path.write_bytes(path.read_bytes() + b'corruption')
            with self.assertRaises(ValueError):
                read_mfcc_cache(path, meta, settings, keys, 20)

    def test_train_only_normalizer_and_padding(self):
        train = np.array([[-2, 0], [2, 4], [7, 7]], dtype=np.float32)
        train_short = np.array([[2], [6], [7]], dtype=np.float32)
        held_out = np.full((3, 6), 10000, dtype=np.float32)
        normalizer = fit_normalizer([train, held_out, train_short], [0, 2])
        np.testing.assert_allclose(normalizer['mean'], [0, 4, 7])
        np.testing.assert_allclose(normalizer['std'], [np.sqrt(8 / 3), np.sqrt(8 / 3), 1e-6])
        # Serialization must preserve coefficient order and broadcasting.
        normalizer = json.loads(json.dumps(normalizer))
        actual = padded_input(train, 4, normalizer)
        expected = np.array([[-2, 0, 0, 0], [-2, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
        expected /= np.sqrt(8 / 3)
        np.testing.assert_allclose(actual[0], expected, rtol=1e-6)
        self.assertEqual(train.shape, (3, 2))
        standardized = np.concatenate([
            padded_input(m, m.shape[1], normalizer)[0] for m in [train, train_short]], axis=1)
        np.testing.assert_allclose(standardized.mean(axis=1), 0, atol=1e-6)
        np.testing.assert_allclose(standardized.std(axis=1), [1, 1, 0], atol=1e-6)
        with self.assertRaises(ValueError):
            padded_input(held_out, 4, normalizer)
        np.testing.assert_allclose(padded_input(train, 2, dict(mean=1., std=2.))[0], (train - 1) / 2)

    def test_dropout_training_and_evaluation(self):
        model = ResNet18TB(dropout=0.3)
        self.assertEqual(model.dropout.p, 0.3)
        hidden = torch.ones(8, 512)
        model.train()
        torch.manual_seed(42)
        masked = model.dropout(hidden)
        self.assertTrue((masked == 0).any())
        self.assertTrue((masked > 0).any())
        model.eval()
        torch.testing.assert_close(model.dropout(hidden), hidden)
        with torch.inference_mode():
            inputs = torch.randn(2, 1, 20, 51)
            logits, embeddings = model(inputs, return_embeddings=True)
            torch.testing.assert_close(logits, model.classifier(embeddings).squeeze(1))
            torch.testing.assert_close(logits, model(inputs))

    def test_two_levels_and_validation_only_thresholds(self):
        coughs = pd.DataFrame(dict(
            participant=['positive'] * 3 + ['negative'], split=['val'] * 4,
            country=['A'] * 4, tb_label=[1, 1, 1, 0], score=[0.9, 0.1, 0.1, 0.6]))
        people = aggregate_participants(coughs)
        self.assertEqual(people.participant.tolist(), ['negative', 'positive'])
        self.assertAlmostEqual(people.iloc[1].score, 1.1 / 3)
        cm = evaluate_scores(coughs, 0.5, 'cough', 1)
        pm = evaluate_scores(people, 0.5, 'participant', 0)
        self.assertEqual((cm['tn'], cm['fp'], cm['fn'], cm['tp']), (0, 1, 2, 1))
        self.assertEqual(cm['n_coughs'], 4)
        self.assertEqual(pm['n_participants'], 2)
        self.assertEqual(pm['accuracy'], 0)
        self.assertEqual(cm['accuracy'], 0.25)
        for level, frame in [('cough', coughs), ('participant', people)]:
            for objective in ['f1', 'accuracy', 'balanced_accuracy']:
                search = threshold_search(frame, [0.1, 0.5, 0.9], level, objective, 0)
                self.assertEqual(len(search), 3)
            with self.assertRaises(ValueError):
                threshold_search(frame.assign(split='test_in'), [0.5], level, 'f1', 0)
        one_class = evaluate_scores(coughs.iloc[:3], 0.5, 'cough', 1)
        self.assertTrue(np.isnan(one_class['auroc']))
        self.assertTrue(np.isnan(one_class['specificity']))
        self.assertTrue(np.isnan(one_class['balanced_accuracy']))
        inconsistent = coughs.copy()
        inconsistent.loc[0, 'split'] = 'train'
        with self.assertRaises(ValueError):
            aggregate_participants(inconsistent)

    def test_notebook_synthetic_audio_end_to_end(self):
        """Execute actual notebook code: cache -> train -> both exports -> reload."""
        notebook = json.loads((ROOT / 'models/resnet.ipynb').read_text(encoding='utf-8'))
        source = lambda i: ''.join(notebook['cells'][i]['source'])
        # Verify the remote runtime executes the exact reviewed source copies.
        setup = ast.parse(source(1))
        embedded = next(ast.literal_eval(node.value) for node in setup.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'EMBEDDED_MODEL_FILES'
                                for t in node.targets))
        for name, text in embedded.items():
            self.assertEqual(text, (ROOT / 'models' / name).read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / 'project'
            data, audio = project / 'data', Path(tmp) / 'audio'
            data.mkdir(parents=True)
            (audio / 'Solicited_coughs').mkdir(parents=True)
            rng = np.random.default_rng(42)
            rows, participants = [], []
            for split_index, split in enumerate(['train', 'val', 'test_in', 'test_country']):
                for person_index in range(4):
                    participant = f'{split_index}{person_index:02d}'
                    label = person_index % 2
                    country = 'MG' if split == 'test_country' else 'A'
                    person = dict(participant=participant, tb_label=label, country=country, split=split)
                    participants.append(person)
                    for event in range(1 + person_index % 3):
                        sr = [8000, 16000, 22050][event % 3]
                        seconds = 0.35 if event == 0 else 0.5
                        t = np.arange(int(sr * seconds)) / sr
                        wave = (0.1 * np.sin(2 * np.pi * (300 + 700 * label) * t)
                                + rng.normal(0, 0.01, len(t))).astype(np.float32)
                        if sr == 22050:
                            wave = np.stack([wave, wave * 0.7], axis=1)
                        relative = f'Solicited_coughs/{participant}_{event}.wav'
                        sf.write(audio / relative, wave, sr)
                        rows.append(dict(person, clip_path=relative, usable=True))
            excluded = dict(participant='999', tb_label=0, country='A', split='val')
            participants.append(excluded)
            rows.append(dict(excluded, clip_path='Solicited_coughs/missing_unusable.wav', usable=False))
            pd.DataFrame(rows).to_csv(data / 'manifest.csv', index=False)
            pd.DataFrame(participants).to_csv(data / 'participants.csv', index=False)
            pd.DataFrame(participants)[['participant', 'split']].to_csv(data / 'splits.csv', index=False)
            scope = dict(PROJECT=project, DATA=data, CODA=audio, MODELS_DIR=ROOT / 'models')
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source(3), '<imports>', 'exec'), scope)
                scope.update(MAX_EPOCHS=2, PATIENCE=2, BATCH_SIZE=4)
                exec(compile(source(5), '<CSV validation>', 'exec'), scope)
                # Produce an exact baseline2 artifact using its real extraction cell.
                from features import extract_file_mfcc
                scope['extract_file_mfcc'] = extract_file_mfcc
                baseline = json.loads((ROOT / 'models/baseline2.ipynb').read_text(encoding='utf-8'))
                exec(compile(''.join(baseline['cells'][7]['source']), '<baseline2 cache>', 'exec'), scope)
                before_npz = scope['CACHE_NPZ'].read_bytes()
                before_meta = scope['CACHE_META'].read_bytes()
                # Simulate an older extraction environment: reuse feature values;
                # retain extraction versions as provenance, not training requirements.
                metadata = json.loads(before_meta)
                metadata['settings']['versions']['numpy'] = 'historical-extraction-version'
                scope['CACHE_META'].write_text(json.dumps(metadata), encoding='utf-8')
                before_meta = scope['CACHE_META'].read_bytes()
                with patch('soundfile.read', side_effect=AssertionError('ResNet must not read audio')):
                    for i in [7, 9, 11, 13, 15, 17]:
                        exec(compile(source(i), f'<notebook cell {i}>', 'exec'), scope)
                self.assertEqual(before_npz, scope['CACHE_NPZ'].read_bytes())
                self.assertEqual(before_meta, scope['CACHE_META'].read_bytes())
            output = scope['OUT']
            people, coughs = scope['people'], scope['coughs']
            self.assertEqual(len(people), 16)
            self.assertEqual(len(coughs), len(rows) - 1)
            self.assertEqual(len(scope['missing_people']), 1)
            self.assertEqual(scope['embeddings'].shape, (16, 512))
            self.assertTrue(torch.isfinite(next(scope['model'].parameters())).all())
            self.assertEqual(len(scope['training_history']), 2)
            for level, frame, metrics_name, threshold_name in [
                ('participant', people, 'metrics', 'THRESHOLD'),
                ('cough', coughs, 'cough_metrics', 'COUGH_THRESHOLD')]:
                metrics = scope[metrics_name]
                self.assertEqual(metrics.split.tolist(), ['val', 'test_in', 'test_country'])
                for _, row in metrics.iterrows():
                    subset = frame.loc[frame.split.eq(row.split)]
                    self.assertEqual(row.tn + row.fp + row.fn + row.tp, len(subset))
                    self.assertEqual(row.threshold, scope[threshold_name])
            self.assertEqual(list(pd.read_csv(output / 'scores.csv').columns), ['participant', 'split', 'score'])
            saved_coughs = pd.read_csv(output / 'cough_scores.csv', dtype={'participant': str})
            self.assertEqual(saved_coughs.clip_path.tolist(), coughs.clip_path.tolist())
            np.testing.assert_array_equal(np.load(output / 'cough_embeddings.npy'), scope['cough_embeddings'])
            pooled = aggregate_participants(coughs)
            np.testing.assert_allclose(pooled.score, people.score)
            with (output / 'config.json').open() as stream:
                config = json.load(stream)
            self.assertEqual(config['training']['best_epoch'], scope['best_epoch'])
            self.assertEqual(config['selection']['split'], 'val')
            self.assertEqual(config['representation'], 'full_cached_mfcc_2d')
            self.assertTrue(config['cache_read_only'])
            self.assertEqual(config['mfcc']['n_mfcc'], 20)
            self.assertEqual(config['normalization']['mode'], 'per_mfcc_coefficient')
            self.assertEqual(len(config['normalization']['mean']), 20)
            self.assertEqual(len(config['normalization']['std']), 20)
            self.assertEqual(config['architecture']['dropout'], 0.3)
            self.assertEqual(config['training']['weight_decay'], 1e-3)
            # Cache reuse must not read audio; labels/splits stay outside the cache.
            def forbidden_extraction(*args, **kwargs):
                self.fail('Valid MFCC cache unexpectedly re-extracted audio')
            scope['extract_file_mfcc'] = forbidden_extraction
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source(7), '<cache reuse>', 'exec'), scope)
            # The same trained checkpoint supports cough-based validation selection.
            search = threshold_search(coughs.loc[coughs.split.eq('val')], scope['THRESHOLDS'],
                                      'cough', 'f1', scope['cough_majority_label'])
            self.assertEqual(len(search), 17)
            # Retain compatibility with the existing participant evaluator's checks.
            import importlib.util
            from types import SimpleNamespace
            spec = importlib.util.spec_from_file_location('participant_eval', ROOT / 'eval/evaluate.py')
            evaluator = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(evaluator)
            args = SimpleNamespace(predictions=str(output / 'predictions.csv'),
                config=str(output / 'config.json'), metrics=str(output / 'metrics.csv'),
                scores=str(output / 'scores.csv'), splits=str(data / 'splits.csv'),
                excluded=str(output / 'excluded_participants.csv'))
            evaluated = evaluator.load_predictions(args.predictions)
            checks, _ = evaluator.check_inputs(evaluated, args, config)
            self.assertTrue(checks['all_supplied_metrics_reproduced'])


if __name__ == '__main__':
    unittest.main()
