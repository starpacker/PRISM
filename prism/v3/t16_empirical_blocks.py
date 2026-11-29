"""Task-independent empirical physical transitions with native donor blocks."""

import numpy as np
from scipy.spatial import cKDTree

from prism.v3.t16_dual_critics import _latent


_FEATURE_WEIGHTS = np.array([1., 1., 1., .35, .35, .35, .70, .25, .25, .35])


def _features(history, clock, static):
    level = history[..., -1, :]
    trend = history[..., -1, :] - history[..., 0, :]
    age = np.broadcast_to(np.log1p(clock), level.shape[:-1])[..., None]
    covariates = np.broadcast_to(static, level.shape)
    return np.concatenate((level, trend, age, covariates), axis=-1)


def build_bank(traces, *, max_block, stride):
    """Index physical starts with one common full-block support for all durations."""
    if min(max_block, stride) < 1:
        raise ValueError("invalid native block or anchor stride")
    paths, positions, features, groups = [], [], [], []
    offset = 0
    for path, static, group in traces:
        z = _latent(path)
        anchor = np.arange(2, len(z)-max_block, stride)
        if not len(anchor):
            continue
        observed = z[anchor[:, None]+np.arange(-2, 1)]
        features.append(_features(observed, anchor, np.asarray(static)))
        positions.append(anchor+offset)
        groups.extend([group]*len(anchor))
        paths.append(z)
        offset += len(z)
    if not paths:
        raise ValueError("no complete physical blocks in the fitting groups")
    raw = np.concatenate(features)
    center = raw.mean(0)
    scale = raw.std(0).clip(1e-5)
    names, codes = np.unique(groups, return_inverse=True)
    return dict(values=np.concatenate(paths), index=np.concatenate(positions), group=codes, names=names,
                center=center, scale=scale, points=(raw-center)/scale*_FEATURE_WEIGHTS,
                max_block=np.asarray(max_block), stride=np.asarray(stride))


class EmpiricalBlocks:
    def __init__(self, bank):
        self.bank = bank
        self.tree = cKDTree(bank["points"], leafsize=48)
        self.codes = {name: i for i, name in enumerate(bank["names"])}
        self.group_counts = np.bincount(bank["group"], minlength=len(self.codes))

    def _draw(self, physical, exclusion, uniforms, neighbours):
        bank = self.bank
        n = len(bank["index"])
        flat = physical.reshape(-1, physical.shape[-1])
        excluded = exclusion.ravel()
        capacity = n - np.where(excluded >= 0, self.group_counts[excluded], 0)
        if np.any(capacity <= 0):
            raise ValueError("no sequence-disjoint physical donor for the query")
        needed = np.minimum(neighbours, capacity)
        chosen_rank = (uniforms.ravel()*needed).astype(int) + 1
        points = (flat-bank["center"])/bank["scale"]*_FEATURE_WEIGHTS
        output = np.empty(len(points), dtype=int)
        pending = np.arange(len(points))
        pool = min(n, neighbours+8 if np.any(excluded >= 0) else neighbours)
        while len(pending):
            _, candidates = self.tree.query(points[pending], k=pool, eps=.15)
            candidates = candidates.reshape(len(pending), pool)
            legal = bank["group"][candidates] != excluded[pending, None]
            count = legal.cumsum(axis=-1)
            enough = count[:, -1] >= needed[pending]
            accepted = legal[enough] & (count[enough] == chosen_rank[pending[enough], None])
            output[pending[enough]] = candidates[enough, accepted.argmax(axis=1)]
            pending = pending[~enough]
            if len(pending) and pool == n:
                raise ValueError("could not recover the registered sequence-disjoint donors")
            pool = min(n, 2*pool)
        if np.any(bank["group"][output] == excluded):
            raise ValueError("an excluded sequence group supplied a physical block")
        return bank["index"][output].reshape(uniforms.shape)

    def rollout(self, prefix, static, origins, capacities, groups, uniforms, *, block, neighbours, relaxation=8.):
        """Advance on the native time grid using a damped local transport of donor paths."""
        prefix, static, origins, capacities, uniforms = map(np.asarray, (prefix, static, origins, capacities, uniforms))
        if (prefix.ndim != 3 or prefix.shape[-2:] != (3, 3) or static.shape != (len(prefix), 3)
                or origins.shape != (len(prefix),) or capacities.shape != (len(prefix), 2)
                or np.any(capacities <= 0) or uniforms.ndim != 3 or uniforms.shape[0] != len(prefix)
                or len(groups) != len(prefix) or np.any((uniforms < 0.) | (uniforms >= 1.))
                or not np.isfinite(uniforms).all() or not 1 <= block <= int(self.bank["max_block"])
                or neighbours < 1 or not np.isfinite(relaxation) or relaxation <= 0.):
            raise ValueError("invalid physical prefix, clock or block sampling contract")
        n, draws, steps = uniforms.shape
        codes = np.asarray([self.codes.get(s, -1) for s in groups])
        exclusion = np.broadcast_to(codes[:, None], (n, draws))
        state = np.broadcast_to(_latent(prefix)[:, None], (n, draws, 3, 3)).copy()
        values = self.bank["values"]
        keep = np.exp(-1./relaxation)
        out = np.empty((n, draws, steps, 3))
        cap = capacities[:, None]
        for t in range(steps):
            offset = t % block
            if not offset:
                x = _features(state, origins[:, None]+t, static[:, None])
                donor = self._draw(x, exclusion, uniforms[:, :, t], neighbours)
            current = donor+offset
            z = values[current+1] + keep*(state[..., -1, :]-values[current])
            z[..., (0, 2)] = np.rint(np.clip(z[..., (0, 2)], 0., 1.)*cap)/cap
            z[..., 1] = np.clip(z[..., 1], np.log(.5), np.log(4.))
            state[..., :2, :] = state[..., 1:, :]
            state[..., -1, :] = z
            out[:, :, t] = z
        out[..., 1] = np.exp(out[..., 1])
        return out
