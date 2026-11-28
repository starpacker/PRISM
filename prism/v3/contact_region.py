"""Independent representation and rank-transfer diagnostics for fixed contact layouts."""

from dataclasses import dataclass

import numpy as np

from prism.v3.conditional_auxiliary import encode


def _flatten(kinds, histories, lengths):
    histories = tuple(np.asarray(h, dtype=float) for h in histories)
    if (not histories or any(v.ndim != 2 or v.shape != (len(histories[0]), h) or not np.isfinite(v).all()
                             for v, h in zip(histories, lengths, strict=True))):
        raise ValueError("probe needs the declared finite physical histories")
    return np.concatenate([encode(kind, h).reshape(len(h), -1) for kind, h in zip(kinds, histories, strict=True)], axis=1)


@dataclass(frozen=True)
class ContactProbe:
    """The linear terminal-event critic, frozen using A-block statistics only."""

    lengths: tuple
    center: np.ndarray
    scale: np.ndarray
    clipped_center: np.ndarray
    clipped_scale: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, kinds, histories, target, *, ridge):
        lengths = tuple(h.shape[-1] for h in histories)
        x = _flatten(kinds, histories, lengths)
        y = np.asarray(target, dtype=float)
        if not len(y) or y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError("probe labels must be a binary aligned training vector")
        center, scale = x.mean(0), x.std(0)
        scale[scale <= 1e-7] = 1.
        z = np.clip((x-center) / scale, -8., 8.)
        effective_center, effective_scale = z.mean(0), z.std(0)
        effective_scale[effective_scale <= 1e-8] = 1.
        design = np.column_stack((np.ones(len(z)), (z-effective_center) / effective_scale))
        penalty = ridge * len(z) * np.eye(design.shape[-1])
        penalty[0, 0] = 0.
        coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        return cls(lengths, center, scale, effective_center, effective_scale, coefficients)

    def predict(self, kinds, histories):
        z = np.clip((_flatten(kinds, histories, self.lengths)-self.center) / self.scale, -8., 8.)
        p = self.coefficients[0] + ((z-self.clipped_center) / self.clipped_scale) @ self.coefficients[1:]
        return np.clip(p, 0., 1.)


def rank_transfer(representation_delta, rollout_delta, minimum):
    """Track resolution and sign for every reference-material paired query."""
    ref, rollout = (np.asarray(x, dtype=float) for x in (representation_delta, rollout_delta))
    if ref.shape != rollout.shape or ref.ndim != 1 or not np.isfinite([ref, rollout]).all() or minimum <= 0:
        raise ValueError("rank transfer requires finite paired differences and a positive effect margin")
    relevant = abs(ref) >= minimum
    resolved = relevant & (abs(rollout) >= minimum)
    reverse = int(np.sum(resolved & (np.sign(ref) != np.sign(rollout))))
    n = int(relevant.sum())
    return dict(pairs=len(ref), material=n, reverse=reverse, concordant=int(resolved.sum())-reverse,
                unresolved=n-int(resolved.sum()), reverse_fraction=reverse/n if n else None)
