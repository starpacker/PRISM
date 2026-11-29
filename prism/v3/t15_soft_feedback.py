"""Co-generate constrained soft contacts around a frozen T15 physical clock."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit, logit

from prism.v3 import t15_context_dynamics as ctx, t15_native_contacts as native
from prism.v3.t11_shape_feedback import _linear, _predict, _variance


def bounds(total, edges, width):
    lower = np.maximum(0., np.asarray(total, dtype=float) - (edges-width))
    upper = np.minimum(total, width)
    return .5 * lower / width, .5 + .5 * upper / width


def soft_logit(values):
    return logit(np.clip(values, 1e-8, 1. - 1e-8))


def side_state(target, peer, edges, rate, mode):
    if mode == "space":
        observed = soft_logit(peer)
        avg = observed[:, 0].copy()
        for current in observed[:, 1:].T:
            avg += rate*(current-avg)
        return np.stack((observed[:, -1], avg), axis=-1)
    motion = np.diff(target, axis=1) / edges
    mean, power = motion[:, 0].copy(), np.square(motion[:, 0])
    for change in motion[:, 1:].T:
        mean += rate*(change-mean)
        power += rate*(change**2-power)
    return np.stack((mean, power), axis=-1)


def clock_law(base, anchor, coeff, counts, memory, edges, graph, age):
    x, drift, spread = ctx.step_law(base, coeff, counts, memory, edges)
    a = ctx.context_design(x, graph, age, anchor["role"])
    z = np.clip((a-anchor["center"])/anchor["spread"], -5., 5.)
    shift = np.clip(_predict(z, anchor["shift"]), -.75, .75)
    width = np.exp(.5*np.clip(_predict(z, anchor["variance"]), np.log(.5**2), np.log(1.6**2)))
    return a, drift + spread*shift, spread*(1.+(width-1.))


def fit(base, anchor, traces, recursions, mode):
    inputs, response, side_target = [], [], []
    coeff = ctx.parameters(base)
    decay = -np.expm1(-np.log(2.)/base["half"][1])
    for total, observed, n, graph in traces:
        for phase, depth in enumerate(recursions):
            w = base["width"] + depth
            if len(total) <= w+phase:
                continue
            k = np.arange(phase, len(total)-w, len(recursions))
            sample = sliding_window_view(total, w+1)[k]
            other = None if observed is None else sliding_window_view(observed, w+1)[k]
            count, memory = native.time_state(sample[:, :-1], n, base["half"])
            g = np.broadcast_to(graph, (len(k), len(graph)))
            features, mean, sigma = clock_law(base, anchor, coeff, count, memory, n, g, k+w-1)
            side = side_state(sample[:, :-1], None if other is None else other[:, :-1], n, decay, mode)
            inputs.append(np.column_stack((features, side)))
            response.append(((sample[:, -1] - count[:, 0].astype(int))/n - mean)/sigma)
            if mode == "space":
                side_target.append(soft_logit(other[:, -1]) - side[:, 0])
    x, y = np.concatenate(inputs), np.concatenate(response)
    center, spread = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = np.clip((x-center)/spread, -5., 5.)
    w = _linear(z, y, .1)
    residual = y - np.clip(_predict(z, w), -.5, .5)
    model = dict(mode=mode, center=center.tolist(), spread=spread.tolist(), mean=w.tolist(),
                 variance=_variance(z, residual), count=len(y))
    if mode == "space":
        u = np.concatenate(side_target)
        b = _linear(z, u, .02)
        model.update(side=b.tolist(), side_sd=float(np.std(u-_predict(z, b))))
    return model


def rollout(base, anchor, model, history, side, edges, width, graph, origins, noise, strength):
    count, memory = native.time_state(history, edges, base["half"])
    rate = -np.expm1(-np.log(2.)/np.asarray(base["half"]))
    mode = model["mode"]
    aux = side_state(history, side, edges, rate[1], mode)
    n, draws, steps, _ = noise.shape
    count, memory, aux = [np.broadcast_to(x[:, None], (n, draws, 2)).copy() for x in (count, memory, aux)]
    graph = np.broadcast_to(graph, (n, draws, len(graph)))
    age = np.broadcast_to(np.asarray(origins)[:, None], (n, draws))
    paths = np.empty((n, draws, steps), dtype=np.uint16)
    peer = np.zeros((n, draws, steps))
    coeff = ctx.parameters(base)
    for t in range(steps):
        a, drift, sigma = clock_law(base, anchor, coeff, count, memory, edges, graph, age+t)
        x = np.concatenate((a, aux), axis=-1)
        z = np.clip((x-model["center"])/model["spread"], -5., 5.)
        if strength:
            drift = drift + sigma*strength*np.clip(_predict(z, model["mean"]), -.5, .5)
            multiplier = np.exp(.5*np.clip(_predict(z, model["variance"]), np.log(.65**2), np.log(1.5**2)))
            sigma = sigma*(1.+strength*(multiplier-1.))
        proposal = count[..., 0]/edges + drift + sigma*noise[..., t, 0]
        following = np.clip(np.rint(proposal*edges), 0, edges).astype(np.uint16)
        if mode == "space":
            delta = _predict(z, model["side"]) + model["side_sd"]*noise[..., t, 1]
            lo, hi = bounds(following, edges, width)
            next_value = np.clip(expit(aux[..., 0] + delta), lo, hi)
            current = soft_logit(next_value)
            aux[..., 0] = current
            aux[..., 1] += rate[1]*(current - aux[..., 1])
            peer[..., t] = next_value
        else:
            increment = (following.astype(float)-count[..., 0])/edges
            aux[..., 0] += rate[1]*(increment-aux[..., 0])
            aux[..., 1] += rate[1]*(increment**2-aux[..., 1])
        count[..., 1], count[..., 0] = count[..., 0], following
        memory += rate*(following[..., None]/edges-memory)
        paths[..., t] = following
    return paths, peer
