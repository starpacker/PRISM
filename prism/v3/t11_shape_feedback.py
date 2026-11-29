"""Mean and dispersion interventions around a frozen scalar physical EMA kernel."""

import numpy as np
from sklearn.linear_model import GammaRegressor

from prism.memory import discounted_past


def initialize(rg, side, decay, role):
    summary = discounted_past(rg.T, decay)[-1]
    if role == "shape":
        value, average = side[:, -1], discounted_past(side.T, decay)[-1]
    elif role == "time":
        changes = np.diff(rg, axis=1).T
        value, average = changes[0].copy(), np.square(changes[0])
        for change in changes[1:]:
            value = decay * value + (1. - decay) * change
            average = decay * average + (1. - decay) * np.square(change)
    else:
        value = average = np.zeros(len(rg))
    return np.stack((summary, rg[:, -1], value, average), axis=-1)


def advance(state, rg, side, decay, role):
    rg_average = decay * state[..., 0] + (1. - decay) * state[..., 1]
    value, average = state[..., 2], state[..., 3]
    if role == "shape":
        value, average = side, decay * average + (1. - decay) * value
    elif role == "time":
        change = rg - state[..., 1]
        value = decay * value + (1. - decay) * change
        average = decay * average + (1. - decay) * np.square(change)
    return np.stack((rg_average, rg, value, average), axis=-1)


def features(state, static):
    return np.concatenate((state, static), axis=-1)


def _linear(x, y, penalty):
    location = y.mean()
    gram = x.T @ x / len(x) + penalty * np.eye(x.shape[-1])
    weights = np.linalg.solve(gram, x.T @ (y - location) / len(x))
    return np.r_[location, weights]


def _predict(x, weights):
    return weights[0] + x @ weights[1:]


def _variance(x, resid):
    model = GammaRegressor(alpha=.1, max_iter=200, tol=1e-8).fit(x, np.square(resid) + 1e-8)
    return np.r_[model.intercept_, model.coef_].tolist()


def fit(anchor, rg, side, static, target, target_side, role):
    state = initialize(rg, side, anchor.decay, role)
    physical = features(state, static)
    center, spread = physical.mean(0), np.maximum(physical.std(0), 1e-8)
    x = np.clip((physical - center) / spread, -5., 5.)
    m = anchor.transition
    mu = m.step_with_innovation(state[:, :2, None], np.zeros((len(x), 1)))[:, 0]
    sd = float(m.noise[0, 0] * m.scale[0])
    y = (target - mu) / sd
    correction = _linear(x, y, .05)
    resid = y - np.clip(_predict(x, correction), -.5, .5)
    model = dict(role=role, center=center.tolist(), spread=spread.tolist(), correction=correction.tolist(),
        scale=_variance(x, y), both=_variance(x, resid), sd=sd, examples=len(x))
    if role == "shape":
        side_weights = _linear(x, target_side, .01)
        model.update(side=side_weights.tolist(), side_sd=float(np.std(target_side - _predict(x, side_weights))))
    return model


def _adjust(x, model, mode):
    if mode == "zero":
        return 0., 1.
    delta = np.clip(_predict(x, model["correction"]), -.5, .5) if mode in ("mean", "both") else 0.
    width = np.exp(.5 * np.clip(_predict(x, model[mode]), np.log(.5**2), np.log(1.6**2))) if mode in ("scale", "both") else 1.
    return delta, width


def rollout(anchor, model, rg, side, static, noise, mode):
    role = model["role"]
    n, draws, steps, _ = noise.shape
    initial = initialize(rg, side, anchor.decay, role)
    state = np.broadcast_to(initial[:, None, :], (n, draws, 4)).reshape(-1, 4).copy()
    meta = np.repeat(static, draws, axis=0)
    innovations = noise.reshape(-1, steps, 2)
    out = np.empty((len(state), steps, 2))
    center, spread = np.asarray(model["center"]), np.asarray(model["spread"])
    anchor_step = anchor.transition.step_with_innovation
    for t in range(steps):
        x = np.clip((features(state, meta) - center) / spread, -5., 5.)
        delta, width = _adjust(x, model, mode)
        following = anchor_step(state[:, :2, None], innovations[:, t, :1] * np.broadcast_to(width, len(state))[:, None])[:, 0]
        if mode in ("mean", "both"):
            following += model["sd"] * delta
        peer = (_predict(x, model["side"]) + model["side_sd"] * innovations[:, t, 1] if role == "shape"
                else np.zeros(len(state)))
        if t == 0:
            mean = anchor_step(initial[:, :2, None], np.zeros((n, 1)))[:, 0]
            mean = mean + model["sd"] * np.broadcast_to(delta, len(state)).reshape(n, draws)[:, 0]
            deviation = model["sd"] * np.broadcast_to(width, len(state)).reshape(n, draws)[:, 0]
            first_law = np.stack((mean, deviation), axis=-1)
        state = advance(state, following, peer, anchor.decay, role)
        out[:, t] = np.stack((following, peer), axis=-1)
    return out.reshape((n, draws, steps, 2)), first_law
