"""Shared sampled trajectories with a learned regime and coupled stochastic fluctuations."""

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import TASK_EXPRESSIONS
from prism.relational_rollout import CoupledGLE


CONTINUOUS = (0, 1, 2, 4)


def active_frames(path, task):
    value = path[:, 1:, 0]
    crossed = value >= .25
    changed_contact = (path[:, :1, 0] < .8) != (value < .8)
    active = torch.where((task == 5)[:, None], changed_contact, crossed)
    return torch.where((task == 9)[:, None], ~active, active)


def first_dwell(path, task):
    """First of three future matching frames, or zero where the event is absent."""
    active = active_frames(path, task)
    started = active.unfold(-1, 3, 1).all(-1)
    count = started.shape[-1]
    lead = torch.arange(1, count + 1, device=path.device)
    onset = torch.where(started, lead, count + 1).amin(-1)
    second = (path[:, 1:, 1] >= .25).unfold(-1, 3, 1).all(-1)
    onset_second = torch.where(second, lead, count + 1).amin(-1)
    success = (onset <= count) & ((task != 8) | (onset < onset_second))
    return torch.where(success, onset, 0)


def longest_dwell(path, task):
    """Record the longest threshold run for paths with a matching first-passage event."""
    active = active_frames(path, task)
    ticks = torch.arange(1, active.shape[-1] + 1, device=path.device)
    last_false = torch.where(active, 0, ticks).cummax(-1).values
    length = (ticks - last_false).amax(-1)
    return torch.where(first_dwell(path, task) > 0, length, 0)


def regime_labels(path, task, scale):
    """Supervision for mixture assignments on training paths only."""
    is_continuous = torch.isin(task, task.new_tensor(CONTINUOUS))
    onset = first_dwell(path, task)
    event = torch.where(onset == 0, 0, 1 + (onset > 5).long() + (onset > 10).long())
    diff = (path[:, -1, 0] - path[:, 0, 0]) / scale
    continuous = (diff >= -.35).long() + (diff > .35).long()
    return torch.where(is_continuous, continuous, event)


def utility_rank(scores, error, *, temperature=.18):
    """Regress support preferences only; the preference teacher stays detached."""
    error = error.detach()
    target = (-error / temperature).softmax(-1)
    return -(target * scores.log_softmax(-1)).sum(-1).mean()


class RegimeRollout(nn.Module):
    """Sample a latent regime from history, then emit a whole stochastic path.

    A history-conditioned mean displacement changes the GLE equilibrium path.
    Every future coordinate is produced from the initial three projected frames,
    static metadata and sampled variables.
    """

    def __init__(self, dimension, width=96):
        super().__init__()
        self.dimension = dimension
        self.dynamics = CoupledGLE(dimension)
        self.task = nn.Embedding(len(TASK_EXPRESSIONS), 16)
        self.context = nn.Sequential(nn.Linear(3 * dimension + 18, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU())
        self.regimes = nn.Linear(width, 4)
        self.drift = nn.Linear(width, 4 * 8 * dimension)
        self.across_step = nn.Linear(width, 4 * dimension)
        nn.init.zeros_(self.drift.bias)

    def components(self, history, task, temp, origin=None):
        if history.ndim != 3 or history.shape[1:] != (3, self.dimension):
            raise ValueError("Expected exactly three projected observations")
        origin = torch.zeros_like(temp) if origin is None else origin
        dynamic = torch.cat((history[:, -1], history[:, -1] - history[:, -2],
                             history[:, -2] - history[:, 0]), -1)
        state = self.context(torch.cat((dynamic, self.task(task), (temp[:, None] - 400.) / 100.,
                                        origin[:, None] / 100.), dim=-1))
        logits = self.regimes(state)
        continuous = torch.isin(task, task.new_tensor(CONTINUOUS))
        valid = ~(continuous[:, None] & (torch.arange(4, device=history.device)[None] == 3))
        logits = logits.masked_fill(~valid, -torch.inf)
        # The complete path is independent of the requested prefix length.
        raw = self.drift(state).reshape(-1, 4, 8, self.dimension)
        knots = torch.cat((torch.zeros_like(raw[:, :, :1]), 3. * raw.tanh()), dim=2)
        tick = torch.arange(1, 17, device=history.device)
        end = (tick + 1) // 2
        middle = (tick % 2).to(history.dtype)[None, None, :, None] * .5
        shift = (1. - middle) * knots[:, :, end] + middle * knots[:, :, end - 1]
        scale = .015 + .35 * self.across_step(state).reshape(-1, 4, self.dimension).sigmoid()
        return logits, shift, scale

    def forward(self, history, task, temp, steps, draws, *, noise=None, regime=None, origin=None):
        if not 1 <= steps <= 16 or draws < 1:
            raise ValueError("Expected a 1–16 ns prefix and at least one draw")
        logits, shift, scale = self.components(history, task, temp, origin)
        if regime is None:
            regime = torch.multinomial(logits.softmax(-1), draws, replacement=True)
        if regime.shape != (len(history), draws):
            raise ValueError("One sampled latent regime is required per path")
        if noise is None:
            noise = torch.randn((len(history), draws, steps, self.dimension, 2),
                                device=history.device, dtype=history.dtype)
        base = self.dynamics(history, task, temp, steps, draws, noise=noise)
        batch = torch.arange(len(history), device=history.device)[:, None]
        selected = shift[batch, regime, :steps]
        amplitude = scale[batch, regime]
        persistence = torch.zeros_like(noise[:, :, 0, :, 1])
        fluctuations = []
        for step in range(steps):
            persistence = .8 * persistence + .6 * noise[:, :, step, :, 1]
            fluctuations.append(persistence * amplitude)
        return base + selected + torch.stack(fluctuations, dim=2)
