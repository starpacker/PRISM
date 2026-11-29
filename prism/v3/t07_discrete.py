"""Count-preserving T07 transitions with explicit leave and destination laws."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.q3_partition_memory import validate_counts


def _direction(x):
    return (x > .5).astype(int) - (x < -.5).astype(int) + 1


def _age_bin(age):
    return (age > 1).astype(int) + (age >= 4).astype(int)


def _level(q, size):
    return 4*q//size + (q > 0)


def _advance(state, new, new_group, slow, fast, spatial):
    q, age, slow_mean, feature = np.moveaxis(state, -1, 0)
    age = np.where(new == q, np.minimum(age+1, 8), 1)
    slow_mean = slow_mean + slow*(new-slow_mean)
    extra = new_group if spatial else feature+fast*(new-feature)
    return np.stack((new, age, slow_mean, extra), axis=-1)


def _initialize(q, sg, slow, fast, spatial):
    first = q[..., 0]
    extra = sg[..., 0] if spatial else first
    state = np.stack((first, np.ones_like(first), first, extra), axis=-1).astype(np.float64)
    for step in range(1, q.shape[-1]):
        state = _advance(state, q[..., step], sg[..., step] if spatial else None, slow, fast, spatial)
    return state


def _descriptors(state, size, capacity, spatial):
    q, age, q_slow, extra = np.moveaxis(state, -1, 0)
    q = q.astype(int)
    drift = _direction(q-q_slow)
    context = _direction(extra-capacity*q/size) if spatial else _direction(q-extra)
    return q, _age_bin(age), drift, context


def _count_records(groups, frame):
    keys = np.concatenate(frame)
    bins = defaultdict(Counter)
    for record, frequency in zip(*np.unique(keys, axis=0, return_counts=True), strict=True):
        bins[tuple(int(x) for x in record[:-1])][int(record[-1])] += int(frequency)
    groups.extend([list(key), list(sorted(value.items()))] for key, value in sorted(bins.items()))


def fit_counts(traces, *, spatial, width=3, dt=1., half=(7., 3.), recursions=(0, 1, 4, 12, 24, 48),
               stay_pool=32., destination_pool=16., retain_age=True):
    """Build nested count tables using only physical one-step transitions."""
    slow, fast = -np.expm1(-np.log(2.)*dt/np.asarray(half))
    totals, groups = [], []
    for q, sg, size, capacity in traces:
        q = np.asarray(q, dtype=int)
        sg = np.asarray(sg, dtype=int) if spatial else None
        if spatial:
            validate_counts(q, sg, size, capacity)
        for phase, depth in enumerate(recursions):
            span = width+depth+1
            if len(q) < span+phase:
                continue
            observed = sliding_window_view(q, span)[phase::len(recursions)]
            partition = sliding_window_view(sg, span)[phase::len(recursions)] if spatial else None
            state = _initialize(observed[:, :-1], partition[:, :-1] if spatial else None, slow, fast, spatial)
            current, age, drift, context = _descriptors(state, size, capacity, spatial)
            if not retain_age:
                age.fill(0)
            delta = observed[:, -1]-current
            n = np.full(len(delta), size, dtype=int)
            totals.append(np.column_stack((n, current, age, drift, context, delta)))
            if spatial:
                sg0 = partition[:, -2]
                groups.append(np.column_stack((n, np.full(len(delta), capacity), current, sg0, delta, partition[:, -1]-sg0)))
    sample = np.concatenate(totals)
    total_table, subgroup_table = [], []
    _count_records(total_table, [sample])
    if spatial:
        _count_records(subgroup_table, groups)
    return dict(spatial=spatial, width=width, slow=float(slow), fast=float(fast), totals=total_table,
                subgroups=subgroup_table, stay_pool=stay_pool, destination_pool=destination_pool,
                transitions=len(sample), retain_age=retain_age)


def _dense(histogram, support):
    return np.asarray([histogram.get(x, 0) for x in support], dtype=float)


def _blend_step(count, prior, zero, stay_pool, destination_pool):
    """Shrink the move hazard and conditional move destination with separate weights."""
    moved = count.copy()
    moved[zero] = 0.
    availability = moved.sum()
    prior_move = 1.-prior[zero]
    hazard = (availability+stay_pool*prior_move)/(count.sum()+stay_pool)
    distribution = prior.copy()
    distribution[zero] = 0.
    if prior_move > 0:
        distribution /= prior_move
    moved += destination_pool*distribution
    result = hazard*moved/moved.sum() if moved.sum() else moved
    result[zero] = 1.-hazard
    return result


class DiscreteCounts:
    """Frozen conditional tables. Caches contain fitted parameters, not trajectory state."""

    def __init__(self, spec):
        self.spec = spec
        self.global_ = Counter()
        self.level, self.base, self.phase, self.specific = (defaultdict(Counter) for _ in range(4))
        for (size, q, age, direction, extra), outcomes in spec["totals"]:
            hist = dict(outcomes)
            self.global_.update(hist)
            self.level[int(_level(np.asarray(q), size)), direction].update(hist)
            self.base[size, q].update(hist)
            self.phase[size, q, age, direction].update(hist)
            self.specific[size, q, age, direction, extra].update(hist)
        self.group_broad, self.group_base, self.group_fine = (defaultdict(Counter) for _ in range(3))
        for (size, cap, q, g, delta), outcomes in spec["subgroups"]:
            hist = dict(outcomes)
            direction = int(np.sign(delta))
            self.group_broad[direction].update(hist)
            self.group_base[size, cap, q, g, direction].update(hist)
            self.group_fine[size, cap, q, g, delta].update(hist)

    @lru_cache(maxsize=64)
    def total_cdf(self, size):
        cdf = np.empty((size+1, 3, 3, 4, size+1))
        stay, destination = self.spec["stay_pool"], self.spec["destination_pool"]
        for q in range(size+1):
            support = range(-q, size-q+1)
            prior = _dense(self.global_, support)
            if not prior.sum():
                prior[q] = 1
            prior /= prior.sum()
            for direction in range(3):
                level = _blend_step(_dense(self.level.get((int(_level(np.asarray(q), size)), direction), {}), support), prior, q, stay, destination)
                base = _blend_step(_dense(self.base.get((size, q), {}), support), level, q, stay, destination)
                for age in range(3):
                    phase = _blend_step(_dense(self.phase.get((size, q, age, direction), {}), support), base, q, stay, destination)
                    cdf[q, age, direction, 3] = np.cumsum(phase)
                    for extra in range(3):
                        hist = self.specific.get((size, q, age, direction, extra), {})
                        cdf[q, age, direction, extra] = np.cumsum(_blend_step(_dense(hist, support), phase, q, stay, destination))
        cdf[..., -1] = 1.
        return cdf

    @lru_cache(maxsize=65536)
    def subgroup_cdf(self, size, capacity, q, g, following):
        low, high = max(0, following-(size-capacity)), min(capacity, following)
        feasible = range(low-g, high-g+1)
        change = following-q
        direction = int(np.sign(change))
        base = _dense(self.group_broad.get(direction, {}), feasible)
        if not base.sum():
            base[min(max(g, low), high)-low] = 1.
        base /= base.sum()
        distribution = _dense(self.group_base.get((size, capacity, q, g, direction), {}), feasible)+16.*base
        specific = _dense(self.group_fine.get((size, capacity, q, g, change), {}), feasible)+8.*distribution/distribution.sum()
        cdf = np.zeros(capacity+1)
        cdf[low:high+1] = np.cumsum(specific)/specific.sum()
        cdf[high:] = 1.
        return cdf

    def generate(self, q, group, size, capacity, uniforms, *, ignore_group=False):
        q, uniforms = np.asarray(q), np.asarray(uniforms)
        group = None if group is None else np.asarray(group)
        spatial = self.spec["spatial"]
        if (q.ndim != 2 or q.shape[-1] != self.spec["width"] or uniforms.ndim != 4 or len(q) != len(uniforms)
                or uniforms.shape[-1] != 2 or not np.isfinite(uniforms).all() or np.any((uniforms < 0) | (uniforms >= 1))):
            raise ValueError("invalid original count prefix or uniform innovations")
        if spatial:
            validate_counts(q, group, size, capacity)
        elif np.any((q < 0) | (q > size) | (q != np.rint(q))):
            raise ValueError("target initial count outside capacity")
        slow, fast = self.spec["slow"], self.spec["fast"]
        init = _initialize(q, group, slow, fast, spatial)
        state = np.broadcast_to(init[:, None], (*uniforms.shape[:2], 4)).copy()
        total = np.empty(uniforms.shape[:3], dtype=np.uint16)
        part = np.empty_like(total) if spatial else None
        support = self.total_cdf(size)
        for lead in range(uniforms.shape[2]):
            current, age, direction, extra = _descriptors(state, size, capacity, spatial)
            if not self.spec["retain_age"]:
                age.fill(0)
            law = support[current, age, direction, 3 if ignore_group else extra]
            next_q = np.count_nonzero(uniforms[:, :, lead, 0, None] >= law, axis=-1)
            next_g = None
            if spatial:
                unique, back = np.unique(np.column_stack((current.ravel(), state[..., 3].astype(int).ravel(), next_q.ravel())),
                                         axis=0, return_inverse=True)
                laws = np.asarray([self.subgroup_cdf(size, capacity, *map(int, key)) for key in unique])
                selected = laws[back.reshape(current.shape)]
                next_g = np.count_nonzero(uniforms[:, :, lead, 1, None] >= selected, axis=-1)
                part[..., lead] = next_g
            state = _advance(state, next_q, next_g, slow, fast, spatial)
            total[..., lead] = next_q
        return total, part
