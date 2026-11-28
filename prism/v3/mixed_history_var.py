"""Physical VAR with a separate finite history for each executable coordinate."""

from dataclasses import dataclass

import numpy as np

from prism.v2.relational_dynamics import chart, inverse


def _encoded(kind, values):
    z = chart(kind, values)
    return np.stack((np.sin(z), np.cos(z)), axis=-1) if kind == "torsion" else z[..., None]


@dataclass(frozen=True)
class MixedHistoryVAR:
    kinds: tuple
    lengths: tuple
    center: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    coefficients: np.ndarray
    factor: np.ndarray

    @classmethod
    def fit(cls, kinds, lengths, series, *, ridge=.001):
        kinds, lengths = tuple(kinds), tuple(lengths)
        encoded = [_encoded(k, z) for k, z in zip(kinds, series, strict=True)]
        n = {len(z) for z in encoded}
        if len(n) != 1 or min(lengths) < 1 or n.pop() <= max(lengths) + 1:
            raise ValueError("need aligned, complete physical training histories")
        indices = np.arange(max(lengths) - 1, len(encoded[0]) - 1)
        x = np.concatenate([z[indices[:, None] - np.arange(h-1, -1, -1)].reshape(len(indices), -1)
                            for z, h in zip(encoded, lengths, strict=True)], axis=1)
        y = np.concatenate([z[indices + 1] for z in encoded], axis=1)
        center, scale, offset = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-7), y.mean(axis=0)
        z = (x - center) / scale
        gram = z.T @ z + ridge * len(z) * np.eye(z.shape[1])
        coef = np.linalg.solve(gram, z.T @ (y - offset))
        residual = y - offset - z @ coef
        factor = np.linalg.cholesky(residual.T @ residual / len(z) + 1e-10 * np.eye(y.shape[1]))
        return cls(kinds, lengths, center, scale, offset, coef, factor)

    def generate(self, histories, innovations):
        noise = np.asarray(innovations, dtype=float)
        if (noise.ndim != 4 or noise.shape[-1] != len(self.offset) or min(noise.shape) < 1
                or not np.isfinite(noise).all()):
            raise ValueError("innovations must contain one vector per generated step")
        batch, draws, leads, _ = noise.shape
        physical = [np.asarray(x, dtype=float) for x in histories]
        if any(p.shape != (batch, h) for p, h in zip(physical, self.lengths, strict=True)):
            raise ValueError("each physical history must match its declared length")
        queue = [np.repeat(_encoded(k, p)[:, None], draws, axis=1)
                 for k, p in zip(self.kinds, physical, strict=True)]
        result = np.empty((batch, draws, leads, len(queue)))
        for lead in range(leads):
            values = np.concatenate([z.reshape(batch, draws, -1) for z in queue], axis=-1)
            nxt = self.offset + ((values - self.center) / self.scale) @ self.coefficients
            nxt += noise[:, :, lead] @ self.factor.T
            col = 0
            for j, (kind, seq) in enumerate(zip(self.kinds, queue, strict=True)):
                if kind == "torsion":
                    physical = np.arctan2(nxt[..., col], nxt[..., col+1])
                    col += 2
                else:
                    bounds = (self.offset[col] - 10., self.offset[col] + 10.) if kind in ("distance", "gyration") else (-16., 16.)
                    physical = inverse(kind, np.clip(nxt[..., col], *bounds))
                    col += 1
                seq[:, :, :-1] = seq[:, :, 1:]
                seq[:, :, -1] = _encoded(kind, physical)
                result[:, :, lead, j] = physical
        return result
