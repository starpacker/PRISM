"""A local predictive bottleneck reconstruction with a representative-mixture prior."""
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, features, width, dimension, states, representatives):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(features, width), nn.SiLU())
        self.location = nn.Linear(width, dimension)
        self.log_scale = nn.Linear(width, dimension)
        self.decode = nn.Sequential(nn.Linear(dimension, width), nn.SiLU(), nn.Linear(width, states))
        self.representatives = nn.Parameter(torch.from_numpy(representatives.copy()).float())
        self.mixture_logits = nn.Parameter(torch.zeros(states))

    def encode(self, sample):
        z = self.hidden(sample)
        return self.location(z), self.log_scale(z).clamp(-5, 2)

    def objective(self, observations, target, beta):
        mean, log_scale = self.encode(observations)
        epsilon = torch.randn_like(mean)
        z = mean + log_scale.exp() * epsilon
        reps, reps_log = self.encode(self.representatives)
        logq = -.5 * (epsilon**2 + 2 * log_scale).sum(dim=-1)
        standardized = (z[:, None] - reps[None]) / reps_log.exp()[None]
        logp_components = -.5 * (standardized**2 + 2 * reps_log[None]).sum(dim=-1)
        logp = (logp_components + self.mixture_logits.log_softmax(dim=0)).logsumexp(dim=1)
        return F.cross_entropy(self.decode(z), target) + beta * (logq - logp).mean()


@dataclass
class Representation:
    model: Encoder
    training_loss: float
    active_states: int

    def project(self, x):
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(x)).float()
            return self.model.encode(tensor)[0].numpy().astype(np.float64)


def fit_bottleneck(training, target, dimension, cfg, seed, refinement):
    """Fit state-predictive latent coordinates without constructing cross-replica pairs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f = training.shape[-1]
    count = cfg["spi_states"]
    flat = training.reshape(-1, f)
    if target is None:
        clusters = KMeans(n_clusters=count, n_init=4, random_state=seed).fit(flat)
        state = clusters.labels_.reshape(training.shape[:2])
    else:
        boundaries = np.unique(np.quantile(target, np.arange(1, count) / count))
        state = np.searchsorted(boundaries, target, side="right")
    center = []
    for group in range(count):
        indices = np.flatnonzero(state.ravel() == group)
        if indices.size:
            values = flat[indices]
            index = np.argmin(((values - values.mean(axis=0))**2).sum(axis=1))
            center.append(values[index])
        else:
            center.append(flat[rng.integers(len(flat))])
    latent = Encoder(f, cfg["spi_hidden"], dimension, count, np.stack(center))
    optimizer = torch.optim.Adam(latent.parameters(), lr=.002)
    lag = cfg["lag_frames"]
    source = torch.from_numpy(training[:, :-lag].reshape(-1, f)).float()
    labels = torch.from_numpy(state[:, lag:].reshape(-1)).long()
    last = 0.
    for step in range(cfg["spi_updates"]):
        chosen = rng.choice(len(source), cfg["spi_batch"], replace=False)
        objective = latent.objective(source[chosen], labels[chosen], cfg["spi_beta"])
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        last = float(objective.detach())
        if refinement and step + 1 in (cfg["spi_updates"] // 3, 2 * cfg["spi_updates"] // 3):
            with torch.no_grad():
                future = torch.from_numpy(training[:, lag:].reshape(-1, f)).float()
                proposed = latent.decode(latent.encode(future)[0]).argmax(dim=-1)
            if proposed.unique().numel() > 1:
                labels = proposed
    return Representation(latent, last, int(labels.unique().numel()))
