"""Matched physical histories and conditional utility for ADD after a fixed target."""

import numpy as np

from prism.v2.proposer_probes import ridge_prediction
from prism.v2.relational_dynamics import KINDS, chart, local_features, set_features, wrap


def same_torsion(kind, support, target):
    return kind == "torsion" and support in (target, target[::-1])


def hold_layout(target, auxiliary=None, *, extended=False):
    """Three target samples plus one auxiliary, or four target samples."""
    if extended and auxiliary is not None:
        raise ValueError("extra target history and an auxiliary are exclusive")
    target = np.asarray(target, dtype=np.float64)
    count = 4 if extended else 3
    if target.ndim != 1 or len(target) < count or not np.isfinite(target).all():
        raise ValueError("target needs a complete legal retention window")
    if auxiliary is None:
        return (target[-count:].copy(),)
    auxiliary = np.asarray(auxiliary, dtype=np.float64)
    if auxiliary.shape != target.shape or not np.isfinite(auxiliary).all():
        raise ValueError("auxiliary must be aligned to the same physical prefix")
    return target[-count:].copy(), auxiliary[-1:].copy()


def encode(kind, values):
    if kind == "torsion":
        return np.stack((np.sin(values), np.cos(values)), axis=-1)
    return np.stack((np.asarray(values), np.zeros_like(values)), axis=-1)


def conditional_risks(kind, target, candidates, candidate_kinds, fit, held, fit_truth, held_truth, *, horizon):
    """Retrospective chronological Brier diagnostic at a common physical budget."""
    fit, held = np.asarray(fit), np.asarray(held)
    candidates = np.asarray(candidates, dtype=float)
    if (len(fit) < 8 or len(held) < 8 or fit[0] < 3 or fit[-1] + horizon >= held[0] - 3
            or candidates.shape != (len(candidate_kinds), len(target))):
        raise ValueError("conditional probes require aligned inputs and disjoint chronological blocks")
    target = encode(kind, target)
    extras = np.stack([encode(k, row) for k, row in zip(candidate_kinds, candidates, strict=True)])

    def design(indices):
        frozen = target[indices[:, None] - np.arange(2, -1, -1)].reshape(len(indices), -1)
        more = target[indices[:, None] - np.arange(3, -1, -1)].reshape(len(indices), -1)
        zeros = np.zeros((len(indices), 2))
        fixed = np.concatenate((frozen, zeros), axis=-1)[None]
        updated = np.concatenate((np.broadcast_to(frozen, (len(extras), *frozen.shape)),
                                  extras[:, indices]), axis=-1)
        return np.concatenate((fixed, more[None], updated))

    observed = np.broadcast_to(fit_truth, (len(extras) + 2, *fit_truth.shape))
    forecast = ridge_prediction(design(fit), observed, design(held))[1]
    cdf = np.maximum.accumulate(np.clip(forecast, 0., 1.), axis=-1)
    scores = np.mean((cdf - held_truth)**2, axis=(1, 2))
    return float(scores[0]), float(scores[1]), scores[2:]


def prefix_relationships(kind, target, candidates, candidate_kinds):
    """Correlation of candidate measurements with target motion in the legal prefix."""
    def normalize(values):
        values = values - values.mean(axis=-2, keepdims=True)
        return values / np.maximum(np.linalg.norm(values, axis=-2, keepdims=True), 1e-8)

    ref = encode(kind, target)
    values = np.stack([encode(k, row) for k, row in zip(candidate_kinds, candidates, strict=True)])
    same = np.linalg.norm(np.einsum("cti,tj->cij", normalize(values), normalize(ref)), axis=(1, 2))
    motion = normalize(np.diff(ref, axis=0))
    leads = np.linalg.norm(np.einsum("cti,tj->cij", normalize(values[:, :-1]), motion), axis=(1, 2))
    return np.column_stack((same, leads))


def transition_examples(kinds, series, references, lengths, origins):
    """Build the existing set dynamics features for a training-only physical layout."""
    own, deltas = [], []
    for kind, values, reference, length in zip(kinds, series, references, lengths, strict=True):
        z = chart(kind, values)
        history = z[origins[:, None] - np.arange(length - 1, -1, -1)]
        own.append(local_features(kind, history, chart(kind, reference)))
        delta = z[origins + 1] - z[origins]
        deltas.append(wrap(delta) if kind == "torsion" else delta)
    return (np.concatenate(set_features(kinds, own)),
            np.repeat([KINDS.index(kind) for kind in kinds], len(origins)),
            np.concatenate(deltas))
