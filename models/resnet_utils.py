"""Cached MFCC matrices, single-channel ResNet-18, and two-level TB evaluation.

The notebook embeds this file and the baseline audio helpers for remote Colab.
No split creation or test-driven preprocessing is performed here.
"""

import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import resnet18
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, roc_auc_score,
)

def read_mfcc_cache(path, meta_path, settings, keys, n_mfcc):
    """Read baseline2/3's immutable full-matrix cache, with no audio fallback."""
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            'Missing baseline2 MFCC cache/metadata. Run baseline2 feature caching first: '
            f'{path}, {meta_path}')
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    if metadata['settings'] != settings:
        raise ValueError('MFCC cache settings or usable clips changed')
    if metadata['npz_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('MFCC cache checksum mismatch')
    with np.load(path, allow_pickle=False) as saved:
        values, offsets = saved['mfcc_values'], saved['offsets']
        lengths = saved['frame_lengths']
        cached_keys = pd.DataFrame(dict(clip_path=saved['clip_paths'],
                                        participant=saved['participants']))
    if not cached_keys.equals(keys):
        raise ValueError('Cached row keys differ from current usable clips')
    if (lengths.shape != (len(keys),) or offsets.shape != (len(keys) + 1,)
            or not np.issubdtype(lengths.dtype, np.integer)
            or not np.issubdtype(offsets.dtype, np.integer)
            or (lengths <= 0).any() or offsets[0] != 0
            or not np.array_equal(np.diff(offsets), lengths)):
        raise ValueError('Invalid cache frame lengths/offsets')
    if (values.dtype != np.float32 or values.shape != (n_mfcc, int(offsets[-1]))
            or not np.isfinite(values).all()):
        raise ValueError('Invalid cached MFCC array shape/dtype/values')
    # MFCC coefficients can be negative: do not apply log or power validation.
    return [values[:, offsets[i]:offsets[i + 1]].copy() for i in range(len(keys))]


def fit_normalizer(matrices, train_indices):
    """One mean/std per MFCC coefficient, over unpadded train frames only."""
    if len(train_indices) == 0:
        raise ValueError('No training matrices')
    count = sum(matrices[i].shape[1] for i in train_indices)
    mean = sum(matrices[i].sum(axis=1, dtype=np.float64) for i in train_indices) / count
    variance = sum(np.square(matrices[i].astype(np.float64) - mean[:, None]).sum(axis=1)
                   for i in train_indices) / count
    # Plain lists remain JSON-serializable and compatible with weights_only=True.
    return dict(mean=mean.tolist(), std=np.maximum(np.sqrt(variance), 1e-6).tolist(),
                mode='per_mfcc_coefficient')


def padded_input(matrix, target_frames, normalizer):
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite nonempty MFCC matrix')
    if matrix.shape[1] > target_frames:
        raise ValueError('Matrix exceeds the train-defined input length; no truncation allowed')
    padded = np.pad(matrix, ((0, 0), (0, target_frames - matrix.shape[1])), mode='edge')
    mean = np.asarray(normalizer['mean'], dtype=np.float64)
    std = np.asarray(normalizer['std'], dtype=np.float64)
    # Accept scalar statistics from earlier checkpoints as well as new vectors.
    if mean.ndim == 1 and std.ndim == 1:
        if mean.shape != (matrix.shape[0],) or std.shape != mean.shape:
            raise ValueError('Normalizer must have one statistic per MFCC coefficient')
        mean, std = mean[:, None], std[:, None]
    elif mean.ndim != 0 or std.ndim != 0:
        raise ValueError('Invalid normalizer dimensions')
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Normalizer must have finite means and positive standard deviations')
    return ((padded - mean) / std).astype(np.float32)[None]


class CoughDataset(Dataset):
    def __init__(self, matrices, labels, indices, target_frames, normalizer, weights=None):
        self.matrices, self.labels = matrices, np.asarray(labels, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=int)
        self.target_frames, self.normalizer = target_frames, normalizer
        self.weights = np.ones(len(labels), dtype=np.float32) if weights is None else weights

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = self.indices[item]
        x = padded_input(self.matrices[i], self.target_frames, self.normalizer)
        return torch.from_numpy(x), self.labels[i], np.float32(self.weights[i])


class ResNet18TB(nn.Module):
    """ResNet-18 residual stages with a small, single-channel spectrogram stem."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.backbone = resnet18(weights=None)
        # Preserve the native 20 x ~51 matrix resolution in the stem.
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.backbone.conv1.weight, mode='fan_out', nonlinearity='relu')
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(512, 1)

    def forward(self, inputs, return_embeddings=False):
        embeddings = self.backbone(inputs)
        # Export the same 512-D pre-dropout embeddings; eval disables dropout.
        logits = self.classifier(self.dropout(embeddings)).squeeze(1)
        return (logits, embeddings) if return_embeddings else logits


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.inference_mode()
def predict_coughs(model, loader, device):
    """Use a non-shuffled loader to preserve manifest/embedding row order."""
    model.eval()
    scores, embeddings = [], []
    for inputs, _, _ in loader:
        logits, hidden = model(inputs.to(device), return_embeddings=True)
        scores.append(logits.sigmoid().cpu().numpy())
        embeddings.append(hidden.cpu().numpy())
    return np.concatenate(scores), np.concatenate(embeddings).astype(np.float32)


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
    # BA is undefined if either class is absent; accuracy/F1 remain available.
    result = dict(
        n_positive=int(truth.sum()), accuracy=accuracy_score(truth, pred),
        balanced_accuracy=(sensitivity + specificity) / 2,
        f1=f1_score(truth, pred, zero_division=0),
        precision=precision_score(truth, pred, zero_division=0),
        auroc=roc_auc_score(truth, scores) if len(np.unique(truth)) == 2 else np.nan,
        sensitivity=sensitivity, specificity=specificity,
        majority_accuracy=float(np.mean(truth == majority_label)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold))
    result['n_participants'] = int(frame.participant.nunique())
    if level == 'cough':
        result['n_coughs'] = len(frame)
    return result


def threshold_search(frame, thresholds, level, objective, majority_label):
    if objective not in {'accuracy', 'balanced_accuracy', 'f1'}:
        raise ValueError('Unknown selection objective')
    if set(frame.split) != {'val'}:
        raise ValueError('Threshold selection is restricted to validation')
    if set(frame.tb_label) != {0, 1}:
        raise ValueError('Validation requires both classes')
    rows = [dict(level=level, **evaluate_scores(frame, t, level, majority_label),
                 threshold_distance=abs(float(t) - 0.5)) for t in thresholds]
    secondary = 'accuracy' if objective == 'balanced_accuracy' else 'balanced_accuracy'
    return pd.DataFrame(rows).sort_values(
        [objective, secondary, 'auroc', 'threshold_distance', 'threshold'],
        ascending=[False, False, False, True, True], kind='stable').reset_index(drop=True)


def selection_key(row, objective):
    secondary = 'accuracy' if objective == 'balanced_accuracy' else 'balanced_accuracy'
    return (float(row[objective]), float(row[secondary]), float(row['auroc']),
            -float(row['threshold_distance']), -float(row['threshold']))
