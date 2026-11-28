"""Train-only phone simulation before frozen HeAR; original linear head is reused.

No TensorFlow, Hugging Face, FFmpeg or audio access is needed on a cache hit.
"""

import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from argparse import Namespace
import zipfile

import numpy as np
import pandas as pd

if __package__:
    from .hear_utils import audio_path, audio_windows, read_embedding_cache, sha256_file
else:
    from hear_utils import audio_path, audio_windows, read_embedding_cache, sha256_file
from augment import load_profiles, stable_seed
from augment.phone_plan import load_phone_plan, transform_train
from augment.pipeline import plan as build_phone_plan
from augment.preprocess import prepare


def freeze_phone_plan(manifest_path, plan_path, *, seed=20261109, clean_fraction=0.30):
    """Reuse the baseline3 allocation, or create it from the full manifest.

    Never overwrite an incompatible existing plan shared by another experiment.
    No usable filtering or audio access occurs here.
    """
    if type(seed) is not int or isinstance(clean_fraction, bool) or not 0 < clean_fraction < 1:
        raise ValueError('Require an integer allocation seed and clean fraction in (0, 1)')
    plan_path = Path(plan_path)
    with tempfile.TemporaryDirectory(prefix='hear_aug_plan_') as directory:
        candidate = Path(directory) / 'phone_plan.csv'
        build_phone_plan(Namespace(manifest=str(manifest_path), out=str(candidate),
                                   seed=seed, clean_fraction=clean_fraction))
        content = candidate.read_bytes()
    if plan_path.is_file():
        if plan_path.read_bytes() != content:
            raise ValueError('Existing phone plan differs from the full-manifest allocation. '
                             'Match baseline3_aug seed/fraction or use a separate plan path.')
    else:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=plan_path.parent, suffix='.csv.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            temporary.replace(plan_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return load_phone_plan(plan_path)


def expected_augmentation(row, phone_plan, seed, epoch):
    pid = str(row.participant)
    assignment = phone_plan.get(pid)
    if assignment is None or assignment['split'] != str(row.split):
        raise ValueError(f'Clip disagrees with frozen phone plan: {row.clip_path}')
    condition = assignment['phone_condition']
    if row.split != 'train' and condition != 'clean':
        raise ValueError('Validation/test participants must remain clean')
    if condition == 'phone_sim':
        names = sorted(load_profiles()['train'])
        profile = names[stable_seed(seed, 'profile', pid, epoch) % len(names)]
        view_seed = stable_seed(seed, 'view', pid, str(row.clip_path), epoch)
    elif condition == 'clean':
        profile, view_seed = 'none', None
    else:
        raise ValueError('Unknown phone condition')
    return dict(clip_path=str(row.clip_path), participant=pid, split=str(row.split),
                phone_condition=condition, profile=profile, seed=view_seed,
                epoch=epoch if row.split == 'train' else None)


def validate_logs(logs, clips, phone_plan, seed, epoch):
    if len(logs) != len(clips):
        raise ValueError('Augmentation log count does not match clips')
    for row, log in zip(clips.itertuples(index=False), logs):
        expected = expected_augmentation(row, phone_plan, seed, epoch)
        if not isinstance(log, dict) or any(log.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Augmentation log disagrees with source/split/plan/seed: {row.clip_path}')
        if log['phone_condition'] == 'phone_sim' and log.get('partition') != 'train':
            raise ValueError('Only training profiles may enter training augmentation')


def check_opus_dependency(clips, phone_plan, seed, epoch):
    """Preflight only on extraction, before model download or WAV access."""
    profiles = load_profiles()['train']
    selected = [expected_augmentation(row, phone_plan, seed, epoch)
                for row in clips.itertuples(index=False)]
    if not any(log['phone_condition'] == 'phone_sim'
               and profiles[log['profile']].get('codec') == 'opus' for log in selected):
        return None
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('Install system FFmpeg with libopus before augmented HeAR extraction.')
    try:
        encoders = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'],
                                 check=True, capture_output=True, text=True)
        if 'libopus' not in encoders.stdout:
            raise RuntimeError('FFmpeg was found without the libopus encoder.')
        version = subprocess.run(['ffmpeg', '-version'], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('Cannot run FFmpeg/libopus for augmented HeAR extraction.') from exc
    return version.stdout.splitlines()[0]


def extract_augmented_embeddings(clips, audio_root, encoder, phone_plan, *, seed, epoch, batch_size=8):
    """Prepare/augment a whole clip before the unchanged HeAR windowing/averaging."""
    from tqdm.auto import tqdm
    if __package__:
        from .features import load_audio
    else:
        from features import load_audio
    if type(batch_size) is not int or batch_size <= 0 or type(epoch) is not int or epoch < 0:
        raise ValueError('Require positive integer batch size and nonnegative integer epoch')
    sums = np.zeros((len(clips), 512), dtype=np.float64)
    lengths = np.zeros(len(clips), dtype=np.int64)
    counts = np.zeros(len(clips), dtype=np.int64)
    pending, owners, logs = [], [], []

    def flush():
        if not pending:
            return
        encoded = np.asarray(encoder(np.stack(pending)))
        if encoded.shape != (len(pending), 512) or not np.isfinite(encoded).all():
            raise ValueError('Invalid HeAR batch output')
        np.add.at(sums, owners, encoded)
        pending.clear()
        owners.clear()

    for i, row in enumerate(tqdm(clips.itertuples(index=False), total=len(clips), desc='Augmented frozen HeAR')):
        path = audio_path(audio_root, row.clip_path)
        try:
            audio, sr = load_audio(path)
            canonical = prepare(audio, sr, target_sr=16000, target_seconds=None)
            log = expected_augmentation(row, phone_plan, seed, epoch)
            if row.split == 'train':
                wave, info = transform_train(canonical, sr, participant_id=str(row.participant),
                    clip_id=str(row.clip_path), epoch=epoch, phone_plan=phone_plan, global_seed=seed)
                if any(info[k] != log[k] for k in ['phone_condition', 'profile']):
                    raise ValueError('Transform disagrees with frozen phone plan')
                if log['phone_condition'] == 'phone_sim' and (
                        info['seed'] != log['seed'] or info['partition'] != 'train'):
                    raise ValueError('Transform used unexpected seed or profile partition')
                log.update(info)
            else:
                wave = canonical
            if wave.shape != audio.shape or not np.isfinite(wave).all():
                raise ValueError('Augmentation changed duration or produced invalid audio')
            windows, lengths[i] = audio_windows(wave, sr)
        except Exception as exc:
            raise RuntimeError(f'Augmented HeAR audio preparation failed: {path}') from exc
        logs.append(log)
        counts[i] = len(windows)
        for window in windows:
            pending.append(window)
            owners.append(i)
            if len(pending) == batch_size:
                flush()
    flush()
    validate_logs(logs, clips, phone_plan, seed, epoch)
    return (sums / counts[:, None]).astype(np.float32), lengths, counts, logs


def read_augmented_cache(path, meta_path, settings, clips, phone_plan):
    keys = clips[['clip_path', 'participant']].astype(str).reset_index(drop=True)
    result = read_embedding_cache(path, meta_path, settings, keys)
    with np.load(path, allow_pickle=False) as saved:
        raw = saved['augmentation_logs']
    if raw.shape != (len(clips),) or raw.dtype.kind != 'U':
        raise ValueError('Invalid cached augmentation logs')
    logs = [json.loads(str(log)) for log in raw]
    augmentation = settings['augmentation']
    validate_logs(logs, clips, phone_plan, augmentation['seed'], augmentation['epoch'])
    return (*result, logs)


def load_or_extract_augmented_cache(path, meta_path, settings, clips, audio_root, phone_plan,
                                    encoder_factory, batch_size=8, force=False):
    """Independent embeddings + logs, with lazy encoder and metadata-last publication."""
    path, meta_path = Path(path), Path(meta_path)
    clips = clips.reset_index(drop=True)
    if clips.empty or not clips.clip_path.is_unique:
        raise ValueError('Require nonempty unique clip keys')
    if not force and path.is_file() and meta_path.is_file():
        try:
            cached = read_augmented_cache(path, meta_path, settings, clips, phone_plan)
            print(f'Loaded augmented HeAR cache without audio/model access: {path}')
            return cached
        except (ValueError, KeyError, OSError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            print(f'Invalid augmented HeAR cache; rebuilding: {exc}')
    augmentation = settings['augmentation']
    seed, epoch = augmentation['seed'], augmentation['epoch']
    ffmpeg_version = check_opus_dependency(clips, phone_plan, seed, epoch)
    encoder = encoder_factory()
    values, lengths, counts, logs = extract_augmented_embeddings(
        clips, audio_root, encoder, phone_plan, seed=seed, epoch=epoch, batch_size=batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz.tmp', delete=False) as stream:
            temp_npz = Path(stream.name)
            temporary_paths.append(temp_npz)
            np.savez_compressed(stream, embeddings=values, audio_lengths=lengths, window_counts=counts,
                clip_paths=clips.clip_path.to_numpy(dtype=str), participants=clips.participant.to_numpy(dtype=str),
                augmentation_logs=np.array([json.dumps(log, sort_keys=True) for log in logs], dtype=str))
        versions = {}
        for name in ['numpy', 'librosa', 'soundfile', 'scipy', 'soxr', 'tensorflow', 'huggingface_hub']:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = 'not installed (test encoder)'
        metadata = dict(settings=settings, npz_sha256=sha256_file(temp_npz),
            resolved_model_revision=encoder.resolved_revision, extraction_versions=versions,
            ffmpeg_version=ffmpeg_version)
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
    print(f'Saved augmented HeAR cache: {path}')
    return read_augmented_cache(path, meta_path, settings, clips, phone_plan)
