"""Task-independent stochastic transitions for a set of physical variables at 0.1 ns."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

KINDS = ("torsion", "distance", "gyration", "angle", "soft_contact")
MODEL_STRIDE_NS = .1
OWN = 7
MESSAGE = 3
FEATURE_COUNT = OWN + MESSAGE * len(KINDS)
LOG_VARIANCE_BOUNDS = (-16., 2.)
PARAMETERS = ("drift", "typed_drift", "log_variance", "typed_log_variance")


@dataclass(frozen=True)
class RelationalDynamics:
    drift: np.ndarray
    typed_drift: np.ndarray
    log_variance: np.ndarray
    typed_log_variance: np.ndarray
    stride_ns: float = MODEL_STRIDE_NS

    def __post_init__(self):
        for i, name in enumerate(PARAMETERS):
            v = np.array(getattr(self, name), dtype=float, copy=True)
            expected = (FEATURE_COUNT,) if i % 2 == 0 else (len(KINDS), FEATURE_COUNT)
            if v.shape != expected or not np.isfinite(v).all():
                raise ValueError(f"invalid {name} coefficients")
            v.flags.writeable = False
            object.__setattr__(self, name, v)
        if self.stride_ns != MODEL_STRIDE_NS:
            raise ValueError("this model is trained only at a 0.1 ns cadence")


def wrap(x):
    return (x + np.pi) % (2. * np.pi) - np.pi


def chart(kind, value):
    """Physical-to-real chart. Angular boundary points use a finite logit."""
    x = np.asarray(value, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("physical input is nonfinite")
    if kind == "torsion":
        return wrap(x)
    if kind in ("distance", "gyration"):
        if np.any(x <= 0):
            raise ValueError("a length must be positive")
        return np.log(x)
    if kind not in ("angle", "soft_contact"):
        raise ValueError(f"unrecognized physical kind {kind!r}")
    bound = np.pi if kind == "angle" else 1.
    if np.any((x < 0) | (x > bound)):
        raise ValueError("bounded physical input is outside its operator range")
    fraction = np.clip(x / bound, 1e-6, 1.-1e-6)
    return np.log(fraction) - np.log1p(-fraction)


def inverse(kind, values):
    if kind == "torsion":
        return wrap(values)
    if kind in ("distance", "gyration"):
        return np.exp(values)
    return (np.pi if kind == "angle" else 1.) * expit(values)


def local_features(kind, history, reference):
    """All arguments are in their physical chart, with history ordered oldest first."""
    current = history[..., -1]
    offset = current - reference
    delta = history - current[..., None]
    if kind == "torsion":
        delta = wrap(delta)
        position = np.sin(offset)
        # Three preferred rotamer directions are expressed in the absolute angle.
        phase_sin = np.sin(3.*current)
        phase_cos = np.cos(3.*current)
    else:
        position = np.tanh(offset)
        phase_sin = np.zeros_like(current)
        phase_cos = np.zeros_like(current)
    velocity = -np.tanh(delta[..., -2]) if history.shape[-1] > 1 else np.zeros_like(current)
    lag_weights = 2. ** (-np.arange(history.shape[-1]-1, -1, -1) * MODEL_STRIDE_NS / .5)
    lag_weights /= lag_weights.sum()
    local = np.tanh(delta)
    memory = (local * lag_weights).sum(axis=-1)
    amplitude = (np.abs(local) * lag_weights).sum(axis=-1)
    return np.stack((np.ones_like(current), position, velocity, memory, amplitude,
                     phase_sin, phase_cos), axis=-1)


def set_features(kinds, locals_):
    """Permutation-equivariant mean of messages from other physical variables by source type."""
    count = len(kinds)
    total = np.zeros((*locals_[0].shape[:-1], len(KINDS), MESSAGE))
    messages = [x[..., [1, 2, 3]] for x in locals_]
    for kind, message in zip(kinds, messages, strict=True):
        total[..., KINDS.index(kind), :] += message
    result = []
    for kind, own, message in zip(kinds, locals_, messages, strict=True):
        peers = total.copy()
        peers[..., KINDS.index(kind), :] -= message
        peers /= max(1, count-1)
        result.append(np.concatenate((own, peers.reshape(*own.shape[:-1], -1)), axis=-1))
    return result


def load_model(path):
    with Path(path).open() as stream:
        checkpoint = json.load(stream)
    if checkpoint["schema"] != "prism-relational-physical-state-v1" or tuple(checkpoint["kinds"]) != KINDS:
        raise ValueError("incompatible relational dynamics checkpoint")
    return RelationalDynamics(*(checkpoint["parameters"][p] for p in PARAMETERS), stride_ns=checkpoint["stride_ns"])


def generate_paths(model, kinds, histories, references, *, innovations=None, seed=None, draws=None, steps=None):
    """Roll out physical paths [B,S,T,K]. Inputs are unencoded physical units, with H per variable.

    References are measured once on the static PDB, in the same units as their variables.
    A single window may use [H] in place of [B,H]. One independent standardized
    innovation per physical variable is used, including a single angular tangent noise.
    """
    kinds = tuple(kinds)
    if not kinds or len(histories) != len(kinds) or len(references) != len(kinds):
        raise ValueError("expected one nonempty history and static reference per variable")
    series, anchors = [], []
    for k, z, r in zip(kinds, histories, references, strict=True):
        h = np.atleast_2d(chart(k, z))
        if h.ndim != 2 or min(h.shape) < 1 or (series and len(h) != len(series[0])):
            raise ValueError("physical histories must be [B,H] with one common nonempty batch")
        series.append(h)
        anchors.append(np.broadcast_to(chart(k, r), (len(h),)))
    batch, dimension = len(series[0]), len(kinds)
    if innovations is None:
        if seed is None or not all(isinstance(v, (int, np.integer)) and v > 0 for v in (draws, steps)):
            raise ValueError("supply innovations or an explicit seed, positive draws and steps")
        normal = np.random.default_rng(seed).standard_normal((batch, draws, steps, dimension))
    else:
        normal = np.asarray(innovations, dtype=float)
        if (any(v is not None for v in (seed, draws, steps)) or normal.ndim != 4 or
                normal.shape[0] != batch or normal.shape[-1] != dimension or
                min(normal.shape) < 1 or not np.isfinite(normal).all()):
            raise ValueError("innovations must be finite [B,S,T,K] and exclusive with seed/draws/steps")
        _, draws, steps, _ = normal.shape
    history = [np.repeat(h[:,None,:], draws, axis=1) for h in series]
    anchors = [r[:,None] for r in anchors]
    drift = [model.drift + model.typed_drift[KINDS.index(k)] for k in kinds]
    variance = [model.log_variance + model.typed_log_variance[KINDS.index(k)] for k in kinds]
    result = np.empty(normal.shape)
    for t in range(steps):
        own = [local_features(k, h, r) for k,h,r in zip(kinds, history, anchors, strict=True)]
        features = set_features(kinds, own)
        for j, (kind, h, x) in enumerate(zip(kinds, history, features, strict=True)):
            mu = np.einsum("...f,f->...", x, drift[j])
            lv = np.clip(np.einsum("...f,f->...", x, variance[j]), *LOG_VARIANCE_BOUNDS)
            nxt = h[...,-1] + mu + np.exp(.5*lv) * normal[:,:,t,j]
            if kind == "torsion":
                nxt = wrap(nxt)
            elif kind in ("distance", "gyration"):
                nxt = np.clip(nxt, anchors[j]-10., anchors[j]+10.)
            else:
                nxt = np.clip(nxt, -16., 16.)
            h[...,:-1] = h[...,1:]
            h[...,-1] = nxt
            result[:,:,t,j] = inverse(kind, nxt)
    return result
