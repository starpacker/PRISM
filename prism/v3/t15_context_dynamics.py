"""Static and physical-clock interventions around the native 20-byte T15 kernel."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3 import t15_native_contacts as native
from prism.v3.q3_free_dynamics import _cell
from prism.v3.t11_shape_feedback import _linear, _predict, _variance


ROLES = ("state", "graph", "clock", "joint")


def context_design(features, graph, age, role):
    pieces = [features]
    if role in ("graph", "joint"):
        pieces.append(graph)
    if role in ("clock", "joint"):
        clock = np.exp(-np.asarray(age)[..., None] / np.array([3., 12., 48.]))
        pieces.extend((clock, clock * (features[..., :1] - .8)))
    return np.concatenate(pieces, axis=-1)


def parameters(model):
    return tuple(np.asarray(model[name]) for name in ("coef", "center", "scale", "sigma"))


def step_law(model, coeff, counts, memory, edges):
    beta, center, scale, sigma = coeff
    q = counts[..., 0] / edges
    x = native.time_features(counts, memory, edges)
    spread = sigma[_cell(np.stack((memory[..., 0], q), axis=-1), model["levels"], model["trends"])]
    return x, (x-center)/scale @ beta + model["offset"], spread


def fit(base, traces, recursions):
    features, targets, ages, statics = [], [], [], []
    coeff = parameters(base)
    for total, edges, graph in traces:
        for phase, depth in enumerate(recursions):
            w = base["width"] + depth
            if len(total) <= w + phase:
                continue
            grid = np.arange(phase, len(total) - w, len(recursions))
            samples = sliding_window_view(total, w+1)[grid]
            state, memory = native.time_state(samples[:, :-1], edges, base["half"])
            x, loc, sd = step_law(base, coeff, state, memory, edges)
            features.append(x)
            targets.append(((samples[:, -1] - state[:, 0].astype(int))/edges - loc) / sd)
            ages.append(grid + w - 1)
            statics.append(np.broadcast_to(graph, (len(grid), len(graph))))
    x, y, age, g = (np.concatenate(s) for s in (features, targets, ages, statics))
    results = {}
    for role in ROLES:
        z = context_design(x, g, age, role)
        mean, sd = z.mean(0), np.maximum(z.std(0), 1e-8)
        z = np.clip((z-mean)/sd, -5., 5.)
        shift = _linear(z, y, .05)
        residual = y - np.clip(_predict(z, shift), -.75, .75)
        results[role] = dict(role=role, center=mean.tolist(), spread=sd.tolist(), shift=shift.tolist(),
                             variance=_variance(z, residual), observations=len(y))
    return results


def rollout(base, modifier, history, edges, graph, origins, noise, gains):
    counts, memory = native.time_state(history, edges, base["half"])
    counts = np.broadcast_to(counts[:, None], (*noise.shape[:2], 2)).copy()
    memory = np.broadcast_to(memory[:, None], (*noise.shape[:2], 2)).copy()
    graph = np.broadcast_to(graph, (*noise.shape[:2], len(graph)))
    origins = np.broadcast_to(np.asarray(origins)[:, None], noise.shape[:2])
    coeff = parameters(base)
    rate = -np.expm1(-np.log(2.) / np.asarray(base["half"]))
    paths = np.empty(noise.shape, dtype=np.uint16)
    for lead, draw in enumerate(np.moveaxis(noise, -1, 0)):
        x, drift, spread = step_law(base, coeff, counts, memory, edges)
        if any(gains):
            z = context_design(x, graph, origins + lead, modifier["role"])
            z = np.clip((z - modifier["center"]) / modifier["spread"], -5., 5.)
            shift = np.clip(_predict(z, modifier["shift"]), -.75, .75)
            width = np.exp(.5*np.clip(_predict(z, modifier["variance"]), np.log(.5**2), np.log(1.6**2)))
            drift = drift + spread*gains[0]*shift
            spread = spread*(1.+gains[1]*(width - 1.))
        proposal = counts[..., 0]/edges + drift + spread*draw
        count = np.clip(np.rint(proposal*edges), 0, edges).astype(np.uint16)
        counts[..., 1], counts[..., 0] = counts[..., 0], count
        memory += rate*(count[..., None]/edges - memory)
        paths[..., lead] = count
    return paths
