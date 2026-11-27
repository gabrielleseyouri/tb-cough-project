"""Frozen Google HeAR extraction, validated feature caching, and linear probing.

TensorFlow and Hugging Face are imported only on a cache miss. Cache-only training
does not require model access or raw audio. Audio decoding matches the baselines.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SAMPLE_RATE = 16000
CLIP_SAMPLES = 32000
EMBEDDING_DIM = 512


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audio_windows(audio, sr):
    """Mono/resample; nonoverlapping 2s windows; right zero-pad the last one.

    No peak normalization, MFCC transform, time stretching, or repeated audio.
    Every original sample is retained, including for clips longer than two seconds.
    """
    if __package__:
        from .features import resample_audio
    else:
        from features import resample_audio
    mono = resample_audio(audio, sr)
    n_samples = len(mono)
    count = (n_samples + CLIP_SAMPLES - 1) // CLIP_SAMPLES
    padded = np.pad(mono, (0, count * CLIP_SAMPLES - n_samples), mode='constant')
    return padded.reshape(count, CLIP_SAMPLES).astype(np.float32), n_samples


def audio_path(root, relative):
    """Reject ambiguous/escaping paths, including Windows paths on Colab."""
    relative = str(relative).replace('\\', '/')
    path = PurePosixPath(relative)
    if (not relative.strip() or path.is_absolute() or '..' in path.parts
            or PureWindowsPath(relative).drive):
        raise ValueError(f'Invalid relative audio path: {relative}')
    root = Path(root).resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Audio path escapes root: {relative}')
    return resolved


class HeAREncoder:
    """Official google/hear SavedModel: serving_default(x)['output_0'].

    snapshot_download keeps immutable, revision-addressed model weights in the
    ordinary Hugging Face cache. Only the encoder (not event_detector) is fetched.
    """

    def __init__(self, repo_id='google/hear', revision='main', cache_dir=None):
        import tensorflow as tf
        from huggingface_hub import snapshot_download
        # Set before loading so extraction can share a Colab GPU with other work.
        for device in tf.config.list_physical_devices('GPU'):
            try:
                tf.config.experimental.set_memory_growth(device, True)
            except RuntimeError:
                pass  # Already initialized by this notebook/kernel.
        snapshot = Path(snapshot_download(
            repo_id=repo_id, revision=revision, cache_dir=cache_dir,
            allow_patterns=['saved_model.pb', 'variables/*', 'assets/*'],
        ))
        self.resolved_revision = snapshot.name
        self.model = tf.saved_model.load(str(snapshot))
        self.signature = self.model.signatures['serving_default']

    def __call__(self, batch):
        import tensorflow as tf
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim != 2 or batch.shape[1] != CLIP_SAMPLES or not np.isfinite(batch).all():
            raise ValueError('HeAR requires finite float32 (batch, 32000) input')
        result = self.signature(x=tf.convert_to_tensor(batch, dtype=tf.float32))
        values = np.asarray(result['output_0'].numpy(), dtype=np.float32)
        if values.shape != (len(batch), EMBEDDING_DIM) or not np.isfinite(values).all():
            raise ValueError('HeAR returned invalid (batch, 512) embeddings')
        return values


def extract_embeddings(keys, audio_root, encoder, batch_size=8):
    """One float32 row per clip; mean its window embeddings when longer than 2s."""
    import soundfile as sf
    from tqdm.auto import tqdm
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    sums = np.zeros((len(keys), EMBEDDING_DIM), dtype=np.float64)
    lengths = np.zeros(len(keys), dtype=np.int64)
    counts = np.zeros(len(keys), dtype=np.int64)
    pending, owners = [], []

    def flush():
        if not pending:
            return
        encoded = np.asarray(encoder(np.stack(pending)))
        if encoded.shape != (len(pending), EMBEDDING_DIM) or not np.isfinite(encoded).all():
            raise ValueError('Invalid HeAR batch output')
        np.add.at(sums, owners, encoded)
        pending.clear()
        owners.clear()

    for i, relative in enumerate(tqdm(keys.clip_path, desc='Frozen HeAR', total=len(keys))):
        path = audio_path(audio_root, relative)
        try:
            audio, sr = sf.read(path, dtype='float32', always_2d=False)
            windows, lengths[i] = audio_windows(audio, sr)
        except Exception as exc:
            raise RuntimeError(f'Audio preprocessing failed: {path}') from exc
        counts[i] = len(windows)
        for window in windows:
            pending.append(window)
            owners.append(i)
            if len(pending) == batch_size:
                flush()
    flush()
    return (sums / counts[:, None]).astype(np.float32), lengths, counts


def read_embedding_cache(path, meta_path, settings, keys):
    metadata = json.loads(Path(meta_path).read_text(encoding='utf-8'))
    if metadata['settings'] != settings:
        raise ValueError('HeAR preprocessing, model revision, sources, or usable clips changed')
    if metadata['npz_sha256'] != sha256_file(path):
        raise ValueError('HeAR cache checksum mismatch')
    if not isinstance(metadata['resolved_model_revision'], str) or not metadata['resolved_model_revision']:
        raise ValueError('Missing resolved model revision')
    with np.load(path, allow_pickle=False) as saved:
        values = saved['embeddings']
        lengths, counts = saved['audio_lengths'], saved['window_counts']
        saved_keys = pd.DataFrame(dict(clip_path=saved['clip_paths'], participant=saved['participants']))
    if not saved_keys.equals(keys):
        raise ValueError('HeAR cached rows do not match current usable clips')
    if values.shape != (len(keys), EMBEDDING_DIM) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Invalid cached HeAR embeddings')
    if (lengths.shape != (len(keys),) or counts.shape != (len(keys),)
            or not np.issubdtype(lengths.dtype, np.integer)
            or not np.issubdtype(counts.dtype, np.integer) or (lengths <= 0).any()
            or not np.array_equal(counts, (lengths + CLIP_SAMPLES - 1) // CLIP_SAMPLES)):
        raise ValueError('Invalid cached audio lengths/window counts')
    return values, lengths, counts, metadata


def load_or_extract_cache(path, meta_path, settings, keys, audio_root,
                          encoder_factory, batch_size=8, force=False):
    """Validate before constructing the encoder or reading any audio.

    Labels/splits are intentionally absent from cached features; current CSVs are
    authoritative. Files replaced at unchanged audio paths require force=True.
    """
    path, meta_path = Path(path), Path(meta_path)
    keys = keys[['clip_path', 'participant']].astype(str).reset_index(drop=True)
    if keys.empty or not keys.clip_path.is_unique:
        raise ValueError('Require nonempty, unique clip keys')
    if not force and path.is_file() and meta_path.is_file():
        try:
            result = read_embedding_cache(path, meta_path, settings, keys)
            print(f'Loaded HeAR cache without audio/model access: {path}')
            return result
        except (ValueError, KeyError, OSError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            print(f'Invalid HeAR cache; rebuilding: {exc}')
    encoder = encoder_factory()
    values, lengths, counts = extract_embeddings(keys, audio_root, encoder, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary paths; metadata is published last. Interrupted pairs fail
    # their checksum rather than silently mixing old and new feature arrays.
    temporary_paths = []
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz.tmp', delete=False) as stream:
            temp_npz = Path(stream.name)
            temporary_paths.append(temp_npz)
            np.savez_compressed(stream, embeddings=values, audio_lengths=lengths,
                window_counts=counts, clip_paths=keys.clip_path.to_numpy(dtype=str),
                participants=keys.participant.to_numpy(dtype=str))
        versions = {}
        for name in ['numpy', 'librosa', 'soundfile', 'scipy', 'soxr', 'tensorflow', 'huggingface_hub']:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = 'not installed (test encoder)'
        metadata = dict(settings=settings, npz_sha256=sha256_file(temp_npz),
            resolved_model_revision=encoder.resolved_revision, extraction_versions=versions)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=meta_path.parent,
                                          suffix='.json.tmp', delete=False) as stream:
            temp_meta = Path(stream.name)
            temporary_paths.append(temp_meta)
            json.dump(metadata, stream, indent=2)
        temp_npz.replace(path)
        temp_meta.replace(meta_path)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)
    print(f'Saved HeAR cache: {path}')
    return read_embedding_cache(path, meta_path, settings, keys)


def fit_linear_head(features, clips, C=1.0, balanced=True, seed=42, max_iter=5000):
    """StandardScaler + sigmoid(w*x+b), fitted on train coughs only.

    Inverse participant clip counts give each person equal total weight. Optional
    class balancing uses training participant counts, not cough/validation counts.
    """
    mask = clips.split.eq('train').to_numpy()
    train = clips.loc[mask]
    if set(train.tb_label) != {0, 1}:
        raise ValueError('Training requires both binary classes')
    counts = train.groupby('participant').size()
    people = train.drop_duplicates('participant')
    weights = len(train) / (len(people) * train.participant.map(counts).to_numpy())
    scaler_weights = weights.copy()
    if balanced:
        class_counts = people.tb_label.value_counts()
        weights *= train.tb_label.map(len(people) / (2 * class_counts)).to_numpy()
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('head', LogisticRegression(C=C, solver='lbfgs', max_iter=max_iter, random_state=seed)),
    ])
    model.fit(features[mask], train.tb_label.to_numpy(dtype=int),
              scaler__sample_weight=scaler_weights, head__sample_weight=weights)
    if (model.named_steps['head'].n_iter_ >= max_iter).any():
        raise RuntimeError('Linear head did not converge; increase MAX_ITER')
    return model


def aggregate_participants(coughs):
    """One mean probability per person; never average binary predictions."""
    for column in ['split', 'tb_label', 'country']:
        if coughs.groupby('participant')[column].nunique().ne(1).any():
            raise ValueError(f'Inconsistent participant {column}')
    return coughs.groupby('participant', sort=True, as_index=False).agg(
        country=('country', 'first'), tb_label=('tb_label', 'first'),
        split=('split', 'first'), n_clips=('score', 'size'), score=('score', 'mean'))


def evaluate_scores(frame, threshold, level, majority_label):
    if level not in {'participant', 'cough'} or frame.empty:
        raise ValueError('Require a nonempty participant/cough evaluation frame')
    truth = frame.tb_label.to_numpy(dtype=int)
    scores = frame.score.to_numpy(dtype=float)
    if not set(truth) <= {0, 1} or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid binary labels or probability scores')
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    result = dict(
        n_positive=int(truth.sum()), accuracy=accuracy_score(truth, pred),
        balanced_accuracy=(sensitivity + specificity) / 2,
        f1=f1_score(truth, pred, zero_division=0), precision=precision_score(truth, pred, zero_division=0),
        auroc=roc_auc_score(truth, scores) if len(np.unique(truth)) == 2 else np.nan,
        sensitivity=sensitivity, specificity=specificity,
        majority_accuracy=float(np.mean(truth == majority_label)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold),
        n_participants=int(frame.participant.nunique()))
    if level == 'cough':
        result['n_coughs'] = len(frame)
    return result


def threshold_search(frame, thresholds, level, objective, majority_label):
    if objective not in {'accuracy', 'balanced_accuracy', 'f1'}:
        raise ValueError('Unknown selection objective')
    if set(frame.split) != {'val'} or set(frame.tb_label) != {0, 1}:
        raise ValueError('Threshold selection requires validation only and both classes')
    rows = [dict(level=level, **evaluate_scores(frame, t, level, majority_label),
                 threshold_distance=abs(float(t) - 0.5)) for t in thresholds]
    secondary = 'accuracy' if objective == 'balanced_accuracy' else 'balanced_accuracy'
    return pd.DataFrame(rows).sort_values(
        [objective, secondary, 'auroc', 'threshold_distance', 'threshold'],
        ascending=[False, False, False, True, True], kind='stable').reset_index(drop=True)
