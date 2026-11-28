"""Probabilistic probes on fixed, explicitly retained physical histories."""

from collections import defaultdict
from math import log, pi

import numpy as np
from scipy.special import softmax
from scipy.stats import norm, vonmises
import torch
from torch import nn

LAGS = (1, 5, 20)
LAYOUTS = {"target_h3": (3, 0), "target_h4": (4, 0), "pair_h3_h1": (3, 1)}
ARMS = ("base", "extra", "permuted")
CAPACITIES = ("linear", "mlp")
N_FIELDS = 2


def probe_features(series, static, layout):
    """Return retained features and discarded prefix context in separate arrays.

    Last axis is the target torsion, nonlocal radial distance, and local angle.
    Retained histories end at the final supplied observation.
    """
    series, static = np.asarray(series), np.asarray(static)
    if (series.ndim != 3 or series.shape[1:] != (21, 3) or static.shape != (len(series), 3)
            or not np.isfinite(series).all() or not np.isfinite(static).all()
            or (series[..., 1] <= 0).any() or (static[..., 1] <= 0).any()):
        raise ValueError("probe features require 21 finite prefix frames and positive static and dynamic distances")
    target_frames, auxiliary_frames = LAYOUTS[layout]
    n = len(series)
    chi, radius, local = series.transpose(2, 0, 1)
    target = chi[:, -target_frames:]
    static_chi, static_radius, static_local = static.T
    base = np.column_stack((
        np.sin(static_chi), np.cos(static_chi), np.log(static_radius), static_local,
        np.sin(target - static_chi[:, None]), np.cos(target - static_chi[:, None]),
        np.log(radius[:, -1] / static_radius) if auxiliary_frames else np.zeros(n),
    ))
    discard = chi[:, :-target_frames]
    early = discard[:, [0, 4, 8, 12, 16]] - static_chi[:, None]
    phase = np.exp(1j * (discard - static_chi[:, None])).mean(axis=1)
    # The candidate distance is part of the retained state only in the paired layout.
    distance_history = np.log(radius[:, [0, 5, 10, 15, 19]] / static_radius[:, None])
    distance_current = np.log(radius[:, -1] / static_radius) if not auxiliary_frames else np.zeros(n)
    context = np.column_stack((
        np.sin(early), np.cos(early), phase.real, phase.imag,
        distance_history, distance_current,
        local[:, [0, 5, 10, 15, 20]] - static_local[:, None], local.std(axis=1),
    ))
    return base.astype(np.float32), context.astype(np.float32)


def shuffling_indices(groups, *, seed):
    """Draw same-track side information from a different canonical cluster.

    Cluster strata are mapped by a seeded cyclic derangement. Row-count
    differences are filled by replacement within the paired source cluster.
    """
    tracks = defaultdict(lambda: defaultdict(list))
    for i, (track, cluster) in enumerate(groups):
        tracks[track][cluster].append(i)
    order = np.empty(len(groups), dtype=int)
    rng = np.random.default_rng(seed)
    for track in sorted(tracks):
        strata = tracks[track]
        if len(strata) < 2:
            raise ValueError("permutation requires two independent groups in every track")
        names = rng.permutation(sorted(strata))
        for group, alternate in zip(names, np.roll(names, -1), strict=True):
            target, source = strata[group], strata[alternate]
            order[target] = rng.choice(source, size=len(target), replace=len(source) < len(target))
    return order


def physical_fields(angular, gaussian, target):
    """Negative log densities in physical radians and nanometres.

    Angular components contain logits, means in radians and von Mises
    concentrations. The positive distance uses a log-normal density.
    """
    angle = target[..., 0, None]
    logits, means, concentration = angular.unbind(-2)
    circular = concentration * ((angle - means).cos() - 1)
    angular_nll = -torch.logsumexp(
        logits.log_softmax(-1) + circular - torch.special.i0e(concentration).log() - log(2 * pi), dim=-1,
    )
    if gaussian is None:
        return angular_nll[..., None]
    distance = target[..., 1].log()
    center, log_sd = gaussian.unbind(-1)
    normal_nll = .5 * ((distance - center) * (-log_sd).exp()).square() + log_sd + .5 * log(2 * pi)
    return torch.stack((angular_nll, normal_nll + distance), dim=-1)


def physical_pit(angular, gaussian, target):
    """PIT with a fixed cut at -pi for the angular field."""
    y = (target[..., 0, None] + pi) % (2 * pi) - pi
    logits, loc, concentration = np.moveaxis(angular, -2, 0)
    cdf = vonmises.cdf(y, concentration, loc=loc) - vonmises.cdf(-pi, concentration, loc=loc)
    pit = (softmax(logits, axis=-1) * cdf).sum(axis=-1).clip(0, 1)
    if gaussian is None:
        return pit[..., None]
    center, log_sd = np.moveaxis(gaussian, -1, 0)
    values = norm.cdf((np.log(target[..., 1]) - center) * np.exp(-log_sd))
    return np.stack((pit, values), axis=-1)


class PhysicalProbe(nn.Module):
    def __init__(self, inputs, fields, capacity):
        super().__init__()
        if fields not in (1, 2) or capacity not in CAPACITIES:
            raise ValueError("unsupported probe structure")
        width = len(LAGS) * (9 + 2 * (fields - 1))
        self.model = (nn.Linear(inputs, width) if capacity == "linear" else
                      nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64),
                                    nn.SiLU(), nn.Linear(64, width)))
        self.fields = fields

    def forward(self, inputs, static_distance):
        n = len(inputs)
        values = self.model(inputs).reshape(n, len(LAGS), -1)
        center = values.new_tensor((-pi / 3, pi / 3, pi))
        angular = torch.stack((
            values[..., :3], center + .55 * values[..., 3:6].tanh(),
            (-.7 + 7.1 * (values[..., 6:9] - 1.).sigmoid()).exp(),
        ), dim=-2)
        if self.fields == 1:
            return angular, None
        mean = static_distance[:, None].log() + values[..., 9]
        log_sd = -5.3 + 6.3 * (values[..., 10] - .25).sigmoid()
        return angular, torch.stack((mean, log_sd), dim=-1)


def arm_features(base, extra, permutation):
    """Keep identical dimensions for base and both side-information probes."""
    return {
        "base": np.column_stack((base, np.zeros_like(extra))),
        "extra": np.column_stack((base, extra)),
        "permuted": np.column_stack((base, extra[permutation])),
    }


def scale_features(x, center, spread):
    return np.clip((x - center) / spread, -12., 12.).astype(np.float32)


def fit_probe(x, static_distance, y, weights, *, fields, capacity, seed, epochs):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    center = np.average(x, axis=0, weights=weights)
    spread = np.maximum(np.sqrt(np.average((x - center)**2, axis=0, weights=weights)), .04)
    x = torch.from_numpy(scale_features(x, center, spread))
    y = torch.from_numpy(y.astype(np.float32))
    static_distance = torch.from_numpy(static_distance.astype(np.float32))
    weight = torch.from_numpy((len(x) * weights / weights.sum()).astype(np.float32))
    model = PhysicalProbe(x.shape[-1], fields, capacity)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    trace = []
    for _ in range(epochs):
        shuffled = rng.permutation(len(x))
        running = 0.
        for start in range(0, len(x), 192):
            batch = shuffled[start:start + 192]
            angular, gaussian = model(x[batch], static_distance[batch])
            loss = (weight[batch] * physical_fields(angular, gaussian, y[batch]).mean((1, 2))).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite probe loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(batch)
        trace.append(running / len(x))
    return dict(center=center.tolist(), spread=spread.tolist(), history=trace, fields=fields, capacity=capacity,
                weights={key: value.tolist() for key, value in model.state_dict().items()})


@torch.no_grad()
def apply_probe(state, descriptors, static_distance):
    model = PhysicalProbe(descriptors.shape[1], state["fields"], state["capacity"])
    model.load_state_dict({key: torch.tensor(value) for key, value in state["weights"].items()})
    x = torch.from_numpy(scale_features(descriptors, np.asarray(state["center"]), np.asarray(state["spread"])))
    ang, radial = model(x, torch.from_numpy(static_distance.astype(np.float32)))
    return ang.numpy(), None if radial is None else radial.numpy()


def measure_probe(parameters, target):
    angular, distance = parameters
    score = physical_fields(torch.as_tensor(angular, dtype=torch.float64),
                            None if distance is None else torch.as_tensor(distance, dtype=torch.float64),
                            torch.as_tensor(target, dtype=torch.float64))
    return score.numpy(), physical_pit(angular, distance, target)
