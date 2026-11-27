"""Synthetic audio / cache / leakage / notebook integration checks; no model download."""

import ast
import contextlib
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from hear_utils import (
    HeAREncoder, audio_path, audio_windows, extract_embeddings, fit_linear_head,
    load_or_extract_cache, read_embedding_cache, sha256_file,
    aggregate_participants, threshold_search,
)

MODELS = Path(__file__).resolve().parent


class FakeEncoder:
    """Deterministic test encoder; never represented as pretrained HeAR results."""
    resolved_revision = 'synthetic-test-revision'

    def __init__(self, *args, **kwargs):
        self.batch_sizes = []

    def __call__(self, batch):
        assert batch.dtype == np.float32 and batch.shape[1] == 32000
        self.batch_sizes.append(len(batch))
        mean = batch.mean(axis=1, dtype=np.float64)
        rms = np.sqrt(np.square(batch).mean(axis=1, dtype=np.float64))
        return np.column_stack([mean, rms] * 256).astype(np.float32)


class HeARTests(unittest.TestCase):
    def test_short_exact_long_and_resampled_stereo(self):
        source = np.column_stack([np.full(4000, 0.2), np.full(4000, 0.4)]).astype(np.float32)
        windows, length = audio_windows(source, 8000)
        self.assertEqual(length, 8000)
        self.assertEqual(windows.shape, (1, 32000))
        self.assertEqual(windows.dtype, np.float32)
        np.testing.assert_allclose(windows[0, 250:7750], 0.3, atol=1e-4)
        np.testing.assert_array_equal(windows[0, length:], 0)
        exact = np.linspace(-0.8, 0.8, 32000, dtype=np.float32)
        np.testing.assert_array_equal(audio_windows(exact, 16000)[0][0], exact)
        long = np.r_[exact, np.full(137, 0.1, dtype=np.float32)]
        windows, length = audio_windows(long, 16000)
        self.assertEqual((windows.shape, length), ((2, 32000), 32137))
        np.testing.assert_array_equal(windows[0], exact)
        np.testing.assert_array_equal(windows[1, :137], long[-137:])
        np.testing.assert_array_equal(windows[1, 137:], 0)
        for invalid in [np.array([], dtype=np.float32), np.array([np.nan]), np.array([2], dtype=np.int16)]:
            with self.assertRaises(ValueError):
                audio_windows(invalid, 16000)

    def test_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for relative in ['../escape.wav', '/absolute.wav', 'C:\\outside.wav', '\\\\server\\x.wav', ' ']:
                with self.assertRaises(ValueError):
                    audio_path(directory, relative)
            self.assertEqual(audio_path(directory, 'person\\cough.wav'), Path(directory).resolve() / 'person/cough.wav')

    def test_saved_model_adapter_contract(self):
        calls = []
        tensor = SimpleNamespace(numpy=lambda: np.ones((2, 512), dtype=np.float32))
        def signature(**kwargs):
            calls.append(kwargs)
            return {'output_0': tensor}
        encoder = HeAREncoder.__new__(HeAREncoder)
        encoder.signature = signature
        fake_tf = SimpleNamespace(float32=np.float32, convert_to_tensor=lambda x, dtype: np.asarray(x, dtype=dtype))
        with patch.dict(sys.modules, {'tensorflow': fake_tf}):
            output = encoder(np.zeros((2, 32000), dtype=np.float64))
            self.assertEqual(output.shape, (2, 512))
            self.assertEqual(set(calls[0]), {'x'})
            self.assertEqual(calls[0]['x'].dtype, np.float32)
            with self.assertRaises(ValueError):
                encoder(np.zeros((2, 8000), dtype=np.float32))

    def test_batched_extraction_window_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = np.r_[np.full(32000, 0.2), np.full(16000, -0.4)].astype(np.float32)
            b = np.full(8000, 0.1, dtype=np.float32)
            sf.write(root / 'a.wav', a, 16000, subtype='FLOAT')
            sf.write(root / 'b.wav', b, 16000, subtype='FLOAT')
            keys = pd.DataFrame(dict(clip_path=['a.wav', 'b.wav'], participant=['01', '02']))
            encoder = FakeEncoder()
            values, lengths, counts = extract_embeddings(keys, root, encoder, batch_size=2)
            np.testing.assert_array_equal(lengths, [48000, 8000])
            np.testing.assert_array_equal(counts, [2, 1])
            expected = FakeEncoder()(audio_windows(a, 16000)[0]).mean(axis=0)
            np.testing.assert_allclose(values[0], expected, atol=1e-7)
            self.assertEqual(encoder.batch_sizes, [2, 1])

    def test_cache_reuse_invalidation_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sf.write(root / 'cough.wav', np.full(4000, 0.2, dtype=np.float32), 8000)
            keys = pd.DataFrame(dict(clip_path=['cough.wav'], participant=['001']))
            path, meta = root / 'cache.npz', root / 'cache.meta.json'
            settings = dict(model='test', padding='right_zero')
            first = load_or_extract_cache(path, meta, settings, keys, root, FakeEncoder)
            before = (path.read_bytes(), meta.read_bytes())
            with patch('soundfile.read', side_effect=AssertionError('Audio accessed on cache hit')):
                cached = load_or_extract_cache(path, meta, settings, keys, root,
                    lambda: self.fail('Encoder constructed on cache hit'))
            np.testing.assert_array_equal(cached[0], first[0])
            self.assertEqual(before, (path.read_bytes(), meta.read_bytes()))
            reversed_keys = keys.assign(participant=['002'])
            with self.assertRaises(ValueError):
                read_embedding_cache(path, meta, settings, reversed_keys)
            # Even with a matching checksum, nonfinite features must be rejected.
            with np.load(path, allow_pickle=False) as loaded:
                contents = {k: loaded[k] for k in loaded.files}
            contents['embeddings'][0, 0] = np.nan
            np.savez_compressed(path, **contents)
            metadata = json.loads(meta.read_text())
            metadata['npz_sha256'] = sha256_file(path)
            meta.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                read_embedding_cache(path, meta, settings, keys)
            with patch('soundfile.read', wraps=sf.read) as read:
                load_or_extract_cache(path, meta, settings, keys, root, FakeEncoder)
                self.assertEqual(read.call_count, 1)
            # Settings changes and explicit force both invoke extraction again.
            for current, force in [(dict(model='new', padding='right_zero'), False),
                                   (dict(model='new', padding='right_zero'), True)]:
                with patch('soundfile.read', wraps=sf.read) as read:
                    load_or_extract_cache(path, meta, current, keys, root, FakeEncoder, force=force)
                    self.assertEqual(read.call_count, 1)
            with path.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaises(ValueError):
                read_embedding_cache(path, meta, current, keys)

    def test_linear_head_train_only_and_equal_participant_weight(self):
        clips = pd.DataFrame(dict(participant=['a', 'a', 'b', 'c', 'd', 'e'],
            split=['train'] * 4 + ['val', 'test_in'], tb_label=[0, 0, 1, 1, 0, 1]))
        features = np.array([[-2, 1], [-2, 1], [2, 3], [4, 5], [90, 90], [-90, -90]], dtype=np.float32)
        model = fit_linear_head(features, clips, C=1, balanced=True)
        np.testing.assert_allclose(model.named_steps['scaler'].mean_, [4 / 3, 3])
        changed = features.copy()
        changed[4:] = 1e6
        changed_clips = clips.copy()
        changed_clips.loc[4:, 'tb_label'] = 1 - changed_clips.loc[4:, 'tb_label']
        other = fit_linear_head(changed, changed_clips, C=1, balanced=True)
        np.testing.assert_array_equal(model.named_steps['head'].coef_, other.named_steps['head'].coef_)
        np.testing.assert_array_equal(model.named_steps['scaler'].mean_, other.named_steps['scaler'].mean_)
        # Duplicating coughs must not change that person's scaler influence.
        duplicated = pd.concat([clips, clips.iloc[[0, 1]]], ignore_index=True)
        duplicate_model = fit_linear_head(np.vstack([features, features[[0, 1]]]), duplicated, C=1, balanced=True)
        # Weights normalize to N_train; logistic regression's fixed C therefore
        # changes regularization if training size changes. Scaler weighting must
        # still be invariant and both copies of a person share equal total weight.
        np.testing.assert_allclose(model.named_steps['scaler'].mean_, duplicate_model.named_steps['scaler'].mean_)

    def test_threshold_split_guard_and_probability_aggregation(self):
        coughs = pd.DataFrame(dict(participant=['a', 'a', 'b'], country=['X'] * 3,
            split=['val'] * 3, tb_label=[0, 0, 1], score=[0.1, 0.5, 0.9]))
        people = aggregate_participants(coughs)
        np.testing.assert_allclose(people.score, [0.3, 0.9])
        self.assertEqual(threshold_search(people, [0.5], 'participant', 'f1', 0).iloc[0].f1, 1)
        for split in ['train', 'test_in', 'test_country']:
            with self.assertRaises(ValueError):
                threshold_search(people.assign(split=split), [0.5], 'participant', 'f1', 0)

    def test_remote_setup_and_installation(self):
        notebook = json.loads((MODELS / 'hear.ipynb').read_text(encoding='utf-8'))
        setup = ''.join(notebook['cells'][1]['source'])
        install = ''.join(notebook['cells'][2]['source'])
        mounted = []
        fake_colab = SimpleNamespace(drive=SimpleNamespace(mount=mounted.append))
        original_path = sys.path.copy()
        original_modules = {name: sys.modules.get(name) for name in ['features', 'config', 'hear_utils']}
        try:
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                scope = {}
                with patch.dict(sys.modules, {'google.colab': fake_colab}), \
                        patch('tempfile.mkdtemp', return_value=directory), \
                        patch('subprocess.check_call') as pip_call:
                    exec(compile(setup, 'remote setup', 'exec'), scope)
                    exec(compile(install, 'remote install', 'exec'), scope)
                self.assertEqual(mounted, ['/content/drive'])
                requirements = Path(directory) / 'requirements-hear.txt'
                pip_call.assert_called_once_with(
                    [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(requirements.resolve())],
                    cwd=str(Path(directory)))
                self.assertTrue((requirements.parent / 'requirements.txt').is_file())
                for name, content in scope['EMBEDDED_MODEL_FILES'].items():
                    self.assertEqual((Path(directory) / name).read_text(encoding='utf-8'), content)
        finally:
            sys.path[:] = original_path
            for name, module in original_modules.items():
                if module is not None:
                    sys.modules[name] = module


    def test_notebook_full_synthetic_workflow_and_reload(self):
        notebook = json.loads((MODELS / 'hear.ipynb').read_text(encoding='utf-8'))
        code = {i: ''.join(c['source']) for i, c in enumerate(notebook['cells']) if c['cell_type'] == 'code'}
        for source in code.values():
            ast.parse(source)
        setup_ast = ast.parse(code[1])
        embedded = next(ast.literal_eval(node.value) for node in setup_ast.body
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EMBEDDED_MODEL_FILES' for t in node.targets))
        for name, source in embedded.items():
            self.assertEqual(source, (MODELS / name).read_text(encoding='utf-8'), name)
        self.assertTrue(all(not c.get('outputs') and c.get('execution_count') is None
                            for c in notebook['cells'] if c['cell_type'] == 'code'))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            audio_root, project = root / 'audio', root / 'project'
            audio_root.mkdir()
            data = project / 'data'
            data.mkdir(parents=True)
            rows = []
            for split in ['train', 'val', 'test_in', 'test_country']:
                for label in [0, 1]:
                    for person in range(2):
                        participant = f'{split}_{label}_{person}'
                        for cough in range(1 + person):
                            relative = f'{participant}_{cough}.wav'
                            value = (-0.3 if label == 0 else 0.3) + cough * 0.01
                            sr = 8000 if cough else 16000
                            sf.write(audio_root / relative, np.full(sr // 2, value, dtype=np.float32), sr)
                            rows.append(dict(clip_path=relative, participant=participant, country='MG' if split == 'test_country' else 'X',
                                             tb_label=label, split=split, usable=True))
            # QC-rejected audio is deliberately absent: it must never be read.
            rows.append(dict(clip_path='missing.wav', participant='excluded', country='X', tb_label=0, split='train', usable=False))
            manifest = pd.DataFrame(rows)
            participants = manifest.drop_duplicates('participant')[['participant', 'country', 'tb_label', 'split']]
            manifest.to_csv(data / 'manifest.csv', index=False)
            participants.to_csv(data / 'participants.csv', index=False)
            participants[['participant', 'split']].to_csv(data / 'splits.csv', index=False)
            env = dict(Path=Path, CODA=audio_root, PROJECT=project, DATA=data, MODELS_DIR=MODELS)
            exec(compile(code[3], 'hear imports', 'exec'), env)
            env['HeAREncoder'] = FakeEncoder
            for index in [5, 7, 9, 11, 13, 15]:
                with patch('matplotlib.pyplot.show'):
                    exec(compile(code[index], f'hear cell {index}', 'exec'), env)
            out = env['OUT']
            scores = pd.read_csv(out / 'scores.csv')
            cough_scores = pd.read_csv(out / 'cough_scores.csv')
            self.assertEqual(list(scores.columns), ['participant', 'split', 'score'])
            self.assertEqual(list(cough_scores.columns), ['clip_path', 'participant', 'split', 'score'])
            self.assertEqual(np.load(out / 'embeddings.npy').shape, (16, 512))
            self.assertEqual(np.load(out / 'cough_embeddings.npy').shape, (24, 512))
            np.testing.assert_allclose(cough_scores.groupby('participant').score.mean(), scores.set_index('participant').score)
            self.assertEqual(len(pd.read_csv(out / 'metrics.csv')), 3)
            self.assertEqual(len(pd.read_csv(out / 'cough_metrics.csv')), 3)
            self.assertEqual(pd.read_csv(out / 'excluded_participants.csv').participant.tolist(), ['excluded'])
            cache_before = env['CACHE_NPZ'].read_bytes()
            env['HeAREncoder'] = lambda *args: self.fail('Model access during cached training')
            with patch('soundfile.read', side_effect=AssertionError('Audio accessed during cached training')):
                for index in [7, 9, 11, 13, 15]:
                    with patch('matplotlib.pyplot.show'):
                        exec(compile(code[index], f'cached hear cell {index}', 'exec'), env)
            self.assertEqual(cache_before, env['CACHE_NPZ'].read_bytes())
            self.assertEqual(len(list((project / 'runs').iterdir())), 2)
            plt.close('all')


if __name__ == '__main__':
    unittest.main()
