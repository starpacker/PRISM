"""Bounded T07 count dynamics with an explicit two-increment history."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.t07_discrete import _blend_step, _count_records, _dense, _direction, _level


def initialize(history, decay):
    observed = np.asarray(history)
    if (observed.ndim < 1 or observed.shape[-1] < 3 or not np.isfinite(observed).all()
            or np.any((observed < 0) | (observed > np.iinfo(np.uint16).max) | (observed != np.rint(observed)))
            or not np.isfinite(decay) or not 0. < decay <= 1.):
        raise ValueError("count history requires three or more finite integers and a positive EMA update")
    mean = observed[..., 0].astype(float)
    for value in np.moveaxis(observed[..., 1:], -1, 0):
        mean += decay * (value - mean)
    return observed[..., -3:].astype(np.uint16, copy=True), mean


def descriptors(counts, mean):
    values = counts.astype(int)
    trend = _direction(values[..., -1] - mean)
    steps = np.clip(np.diff(values, axis=-1), -2, 2) + 2
    return trend, steps[..., 1], steps[..., 0]


def fit(traces, *, width, decay, recursions, stay, destination):
    records = []
    for q, size in traces:
        q = np.asarray(q)
        if not 0 < size <= np.iinfo(np.uint16).max or np.any(q > size):
            raise ValueError("physical count outside its region size")
        for phase, depth in enumerate(recursions):
            span = width + depth + 1
            if len(q) < span + phase:
                continue
            windows = sliding_window_view(q, span)[phase::len(recursions)]
            counts, mean = initialize(windows[:, :-1], decay)
            trend, last, earlier = descriptors(counts, mean)
            current = counts[:, -1].astype(int)
            records.append(np.column_stack((np.full(len(current), size), current, trend, last, earlier,
                                            windows[:, -1] - current)))
    stream = np.concatenate(records)
    table = []
    _count_records(table, [stream])
    return dict(width=width, decay=decay, stay=stay, destination=destination,
                table=table, transitions=len(stream), state_bytes=14)


class CountHistory:
    def __init__(self, spec):
        self.spec = spec
        self.global_ = Counter()
        self.level, self.base, self.trend, self.recent, self.full = [defaultdict(Counter) for _ in range(5)]
        for key, outcome in spec["table"]:
            n, q, t, d, old = key
            counter = dict(outcome)
            self.global_.update(counter)
            self.level[int(_level(np.asarray(q),n)),t].update(counter)
            self.base[n,q].update(counter)
            self.trend[n,q,t].update(counter)
            self.recent[n,q,t,d].update(counter)
            self.full[n,q,t,d,old].update(counter)

    @lru_cache(maxsize=64)
    def cdf(self, size, depth):
        if depth not in (0,1,2) or not 0 < size <= np.iinfo(np.uint16).max:
            raise ValueError("unknown count-history depth or region capacity")
        stay, destination = self.spec["stay"], self.spec["destination"]
        one = np.empty((size+1,3,size+1))
        for q in range(size+1):
            support = range(-q,size-q+1)
            p = _dense(self.global_,support)
            if not p.sum():
                p[q] = 1.
            p /= p.sum()
            for t in range(3):
                level = _blend_step(_dense(self.level.get((int(_level(np.asarray(q),size)),t),{}),support),
                                    p,q,stay,destination)
                b = _blend_step(_dense(self.base.get((size,q),{}),support),level,q,stay,destination)
                one[q,t] = _blend_step(_dense(self.trend.get((size,q,t),{}),support),b,q,stay,destination)
        result = one
        if depth >= 1:
            two = np.repeat(one[:,:,None],5,axis=2)
            for (n,q,t,d), rows in self.recent.items():
                if n == size:
                    two[q,t,d] = _blend_step(_dense(rows,range(-q,size-q+1)),one[q,t],q,stay,destination)
            result = two
        if depth == 2:
            three = np.repeat(two[:,:,:,None],5,axis=3)
            for (n,q,t,d,old),rows in self.full.items():
                if n == size:
                    three[q,t,d,old] = _blend_step(_dense(rows,range(-q,size-q+1)),two[q,t,d],q,stay,destination)
            result = three
        cumulative=np.minimum(np.cumsum(result,axis=-1),1.)
        cumulative[..., -1] = 1.
        return cumulative

    def generate(self, observed, size, uniforms, *, depth):
        observed, uniforms = np.asarray(observed), np.asarray(uniforms)
        if (observed.ndim != 2 or observed.shape[-1] != self.spec["width"] or np.any(observed>size)
                or uniforms.ndim != 3 or len(uniforms)!=len(observed) or not np.isfinite(uniforms).all()
                or np.any((uniforms<0.)|(uniforms>=1.))):
            raise ValueError("invalid authorized prefix or physical innovations")
        decay = self.spec["decay"]
        initial, running = initialize(observed,decay)
        counts = np.broadcast_to(initial[:,None],(*uniforms.shape[:2],3)).copy()
        running = np.broadcast_to(running[:,None],uniforms.shape[:2]).copy()
        path = np.empty(uniforms.shape,dtype=np.uint16)
        law = self.cdf(size,depth)
        for lead,uniform in enumerate(np.moveaxis(uniforms,2,0)):
            t,d,old = descriptors(counts,running)
            address = (counts[..., -1],t,d,old)[:2+depth]
            next_q = np.count_nonzero(uniform[...,None]>=law[address],axis=-1)
            counts[...,:-1] = counts[...,1:]
            counts[...,-1] = next_q
            running += decay*(next_q-running)
            path[...,lead] = next_q
        return path


def count_crps(paths, truth, size, leads):
    """Empirical rank score over the integer physical coordinate."""
    leads = np.asarray(leads,dtype=int)-1
    sampled = np.asarray(paths,dtype=float)[:,:,leads] / size
    observed = np.asarray(truth,dtype=float)[:,None,leads] / size
    members = sampled.shape[1]
    rank = 2*np.arange(1,members+1)-members-1
    divergence = np.sum(np.sort(sampled,axis=1)*rank[None,:,None],axis=1)/members**2
    return abs(sampled-observed).mean(1)-divergence
