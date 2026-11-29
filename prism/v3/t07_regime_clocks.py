"""Retain a physical count-regime clock in the fixed integer T07 state."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.q3_partition_memory import validate_counts
from prism.v3.t07_discrete import DiscreteCounts, _advance, _count_records, _descriptors, _initialize, fit_counts


def regime(count, size, clock):
    if clock == "zero":
        return count > 0
    if clock == "band":
        return np.where(count == 0, 0, 1 + np.minimum(3*count//size, 2))
    raise ValueError(f"unregistered physical clock {clock}")


def regime_age(prefix, size, clock):
    """Return only the age visible within the supplied prefix, capped at eight steps."""
    state = regime(np.asarray(prefix), size, clock)
    same = state == state[..., -1:]
    return np.minimum(np.cumprod(same[..., ::-1], axis=-1).sum(axis=-1), 8)


def fit_regime_counts(traces, *, spatial, clock, parent=None, width=3, dt=1., half=(7., 3.),
                      recursions=(0, 1, 4, 12, 24, 48), stay_pool=32., destination_pool=16.):
    """Change which transitions populate the age cells, holding the subgroup law fixed."""
    if parent is None:
        traces = list(traces)
        parent = fit_counts(traces, spatial=spatial, width=width, dt=dt, half=half, recursions=recursions,
                            stay_pool=stay_pool, destination_pool=destination_pool)
    if parent["spatial"] != spatial or parent["width"] != width:
        raise ValueError("regime and parent models require matched fitted support")
    slow, fast = parent["slow"], parent["fast"]
    rows = []
    for q, group, size, capacity in traces:
        q = np.asarray(q, dtype=int)
        group = np.asarray(group, dtype=int) if spatial else None
        if spatial:
            validate_counts(q, group, size, capacity)
        for order, depth in enumerate(recursions):
            span = width+depth+1
            if len(q) < span+order:
                continue
            native = sliding_window_view(q, span)[order::len(recursions)]
            local = sliding_window_view(group, span)[order::len(recursions)] if spatial else None
            found = _initialize(native[:, :-1], local[:, :-1] if spatial else None, slow, fast, spatial)
            found[:, 1] = regime_age(native[:, :-1], size, clock)
            current, age, trend, context = _descriptors(found, size, capacity, spatial)
            change = native[:, -1]-current
            rows.append(np.column_stack((np.full(len(change), size), current, age, trend, context, change)))
    count = sum(map(len, rows))
    if count != parent["transitions"]:
        raise ValueError("physical clock changed the original fitted transition denominator")
    totals = []
    _count_records(totals, rows)
    return parent | {"totals": totals, "clock": clock, "retain_age": True}


class RegimeCounts(DiscreteCounts):
    """Run the same lattice transition sampler with a coarser causal clock."""

    def generate(self, q, group, size, capacity, uniforms, *, ignore_group=False):
        q, uniforms = np.asarray(q), np.asarray(uniforms)
        spatial, clock = self.spec["spatial"], self.spec["clock"]
        if (q.ndim != 2 or q.shape[-1] != self.spec["width"] or uniforms.ndim != 4 or uniforms.shape[0] != len(q)
                or uniforms.shape[-1] != 2 or not np.isfinite(uniforms).all() or np.any((uniforms < 0) | (uniforms >= 1))):
            raise ValueError("regime rollout needs the original bounded prefix and uniform innovations")
        if spatial:
            group = np.asarray(group)
            validate_counts(q, group, size, capacity)
        elif not np.isfinite(q).all() or np.any((q < 0) | (q > size) | (q != np.rint(q))):
            raise ValueError("total counts violate physical capacity")
        slow, fast = self.spec["slow"], self.spec["fast"]
        initial = _initialize(q, group, slow, fast, spatial)
        initial[:, 1] = regime_age(q, size, clock)
        state = np.broadcast_to(initial[:, None], (*uniforms.shape[:2], 4)).copy()
        total = np.empty(uniforms.shape[:3], dtype=np.uint16)
        subgroup = np.empty_like(total) if spatial else None
        cdf = self.total_cdf(size)
        for step in range(uniforms.shape[2]):
            current, age, trend, extra = _descriptors(state, size, capacity, spatial)
            law = cdf[current, age, trend, 3 if ignore_group else extra]
            new = np.count_nonzero(uniforms[:, :, step, 0, None] >= law, axis=-1)
            g = None
            if spatial:
                physical = np.column_stack((current.ravel(), state[..., 3].astype(int).ravel(), new.ravel()))
                types, inverse = np.unique(physical, axis=0, return_inverse=True)
                probabilities = np.asarray([self.subgroup_cdf(size, capacity, *map(int, key)) for key in types])
                g = np.count_nonzero(uniforms[:, :, step, 1, None] >= probabilities[inverse.reshape(current.shape)], axis=-1)
                subgroup[..., step] = g
            next_age = np.where(regime(current, size, clock) == regime(new, size, clock), np.minimum(state[..., 1]+1, 8), 1)
            state = _advance(state, new, g, slow, fast, spatial)
            state[..., 1] = next_age
            total[..., step] = new
        return total, subgroup
