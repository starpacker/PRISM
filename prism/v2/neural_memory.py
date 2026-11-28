"""Physically typed nonlinear residuals around a shared scalar stochastic recurrence."""
import math

import torch
from torch import nn


class TypedScalarMemory(nn.Module):
    """One shared drift and innovation network, initialized to an audited linear kernel.

    Each token stores its current standardized physical coordinate and optionally
    an EMA of previous values. Static type and network weights are not dynamic state.
    """

    def __init__(self, drift, scales, decay, *, memory, width=12):
        super().__init__()
        drift = torch.as_tensor(drift, dtype=torch.float64)
        scales = torch.as_tensor(scales, dtype=torch.float64)
        if (drift.shape != (3,) or scales.ndim != 1 or not len(scales)
                or not torch.isfinite(drift).all() or not torch.isfinite(scales).all()
                or torch.any(scales <= 0) or not 0 < decay < 1 or width < 1):
            raise ValueError("invalid scalar drift, typed innovation, decay or network width")
        self.register_buffer("drift", drift)
        self.register_buffer("scales", scales)
        self.memory = memory
        if memory:
            self.decay_logit = nn.Parameter(drift.new_tensor(math.log(decay / (1 - decay))))
        self.residual = nn.Sequential(nn.Linear(2 + len(scales), width), nn.Tanh(), nn.Linear(width, 2)).double()
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def initialize(self, history):
        if history.ndim != 2 or history.shape[1] == 0 or not torch.isfinite(history).all():
            raise ValueError("each scalar token needs a nonempty finite observed history")
        current = history[:, -1]
        if not self.memory:
            return current, current
        memory = history[:, 0]
        decay = self.decay_logit.sigmoid()
        for previous in history[:, :-1].unbind(1):
            memory = decay * memory + (1 - decay) * previous
        return current, memory

    def types(self, type_index):
        if (type_index.ndim != 1 or type_index.dtype != torch.long or torch.any(type_index < 0)
                or torch.any(type_index >= len(self.scales))):
            raise ValueError("invalid physical type index")
        return nn.functional.one_hot(type_index, num_classes=len(self.scales)).to(self.scales)

    def parameters_at(self, current, past, types, scales):
        features = torch.cat((current.unsqueeze(-1), (past - current).unsqueeze(-1), types), dim=-1)
        offset, log_scale = self.residual(features).unbind(-1)
        conditional_mean = self.drift[0] * past + self.drift[1] * current + self.drift[2]
        return conditional_mean + scales * offset.tanh(), scales * log_scale.tanh().exp()

    def rollout(self, history, type_index, innovations):
        """Generate scalar paths from (prefix, physical type, supplied noise) only."""
        if (innovations.ndim != 3 or innovations.shape[0] != len(history) or len(type_index) != len(history)
                or min(innovations.shape) < 1 or not torch.isfinite(innovations).all()):
            raise ValueError("misaligned or nonfinite rollout innovations")
        current, past = self.initialize(history)
        n, samples, _ = innovations.shape
        types = self.types(type_index)[:, None].expand(n, samples, -1)
        scales = self.scales[type_index, None]
        current = current[:, None].expand(n, samples)
        past = past[:, None].expand(n, samples)
        decay = self.decay_logit.sigmoid() if self.memory else None
        steps = []
        for z in innovations.unbind(-1):
            mu, sigma = self.parameters_at(current, past, types, scales)
            following = mu + sigma * z
            past = decay * past + (1 - decay) * current if self.memory else following
            current = following
            steps.append(current)
        return torch.stack(steps, dim=-1)


PHYSICAL_TYPES = {"T02": 0, "T03": 0, "T04": 1, "T11": 2}


def generate_physical(model, family, prefix, noise, norms, scale=1.):
    """CPU deployment on a batch of registered physical prefixes; no reference future is accepted.

    The two circular components apply the same scalar kernel with independent innovations.
    The implementation folds the constant one-hot type into the first-layer bias.
    """
    import numpy as np

    prefix = np.asarray(prefix, dtype=float)
    noise = np.asarray(noise, dtype=float)
    if family not in PHYSICAL_TYPES or prefix.ndim != 2 or prefix.shape[1] != 21:
        raise ValueError("expected a registered physical operator and its 21-frame prefix")
    kind = PHYSICAL_TYPES[family]
    d = 2 if kind == 0 else 1
    if (noise.ndim != 4 or noise.shape[0] != len(prefix) or noise.shape[-1] != d or min(noise.shape) < 1
            or not np.isfinite(prefix).all() or not np.isfinite(noise).all()):
        raise ValueError("invalid independent rollout inputs")
    amplitude = np.broadcast_to(np.asarray(scale, dtype=float), (len(prefix),))
    location = np.asarray(norms[family]["location"])
    normalizer = np.asarray(norms[family]["scale"])
    if (location.shape != (d,) or normalizer.shape != (d,) or np.any(normalizer <= 0)
            or np.any(amplitude <= 0) or not all(np.isfinite(v).all() for v in (location, normalizer, amplitude))):
        raise ValueError("invalid physical scales")
    if kind == 0:
        if np.any(amplitude != 1):
            raise ValueError("torsion inputs must be supplied in radians")
        x = np.stack((np.sin(prefix), np.cos(prefix)), axis=-1)
    else:
        if np.any(prefix <= 0):
            raise ValueError("a physical distance must be positive")
        x = np.log(prefix / amplitude[:, None])[..., None]
    x = (x - location) / normalizer
    first, _, last = model.residual
    w = first.weight.detach().cpu().numpy()
    b = first.bias.detach().cpu().numpy() + w[:, 2 + kind]
    v = last.weight.detach().cpu().numpy().T
    c = last.bias.detach().cpu().numpy()
    drift = model.drift.detach().cpu().numpy()
    sigma = float(model.scales[kind])
    current = x[:, None, -1]
    decay = model.decay_logit.sigmoid().item() if model.memory else None
    past = x[:, None, 0] if model.memory else current
    if model.memory:
        for j in range(20):
            past = decay * past + (1 - decay) * x[:, None, j]
    out = np.empty(noise.shape[:-1])
    for t in range(noise.shape[2]):
        hidden = np.tanh(current[..., None] * w[:, 0] + (past - current)[..., None] * w[:, 1] + b)
        residual = np.tanh(hidden @ v + c)
        nxt = (drift[0] * past + drift[1] * current + drift[2] +
               sigma * (residual[..., 0] + np.exp(residual[..., 1]) * noise[:, :, t]))
        actual = nxt * normalizer + location
        if kind == 0:
            if np.any(np.all(actual == 0, axis=-1)):
                raise ValueError("undefined generated circular direction")
            out[:, :, t] = np.arctan2(actual[..., 0], actual[..., 1])
        else:
            out[:, :, t] = np.exp(actual[..., 0]) * amplitude[:, None]
        past = decay * past + (1 - decay) * current if model.memory else nxt
        current = nxt
    if not np.isfinite(out).all():
        raise ValueError("nonfinite physical rollout")
    return out
