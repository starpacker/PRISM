"""Task-conditioned invariant geometry and a shared auxiliary-memory rollout."""
import torch
from torch import nn

from prism.instability_data import TASKS


class InstabilityModel(nn.Module):
    def __init__(self, groups=12, slots=6, mode="conditioned"):
        super().__init__()
        self.groups = groups
        self.slots = slots
        self.mode = mode
        self.values = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, slots))
        self.scorer = nn.Sequential(nn.Linear(4 if mode=="universal" else 4+len(TASKS), 24),
                                    nn.SiLU(), nn.Linear(24, slots))
        self.readout = nn.Sequential(nn.Linear(slots+len(TASKS), 32), nn.SiLU(), nn.Linear(32, 1))
        self.advance = nn.Sequential(nn.Linear(slots+5, 48), nn.SiLU(), nn.Linear(48, slots*2))
        self.decay = nn.Parameter(torch.tensor([-.2, 1.5]))
        self.remember = nn.Parameter(torch.full((slots, 2), .20))

    def task_input(self, task, dtype):
        return torch.nn.functional.one_hot(task, len(TASKS)).to(dtype)

    def setup(self, static, temperature, task):
        query = self.task_input(task, static.dtype)
        scorer_input = static if self.mode=="universal" else torch.cat(
            (static, query[:,None].expand(-1, self.groups, -1)), -1)
        attention = (self.scorer(scorer_input)/.45).softmax(1)
        context = torch.cat((static.mean(1), temperature[:,None]), -1)
        return attention, context, query

    def encode(self, frames, static, attention):
        x = torch.cat((frames, static[:,None].expand(-1, frames.shape[1], -1, -1)), -1)
        tokens = 2 * self.values(x).tanh()
        return (tokens * attention[:,None]).sum(dim=2)

    def decode(self, states, query, task):
        q = query[:, None].expand(-1, states.shape[1], -1)
        raw = self.readout(torch.cat((states,q), -1)).squeeze(-1)
        return torch.where((task%2 == 1)[:,None], raw.sigmoid(), raw)

    def evolve(self, history, context, steps, noise=None, *, memory_off=False):
        current = history[:,-1]
        memory = current.new_zeros((*current.shape, 2))
        decay = self.decay.sigmoid()
        use_memory = self.mode != "markov" and not memory_off
        if use_memory:
            for step in history.diff(dim=1).unbind(1):
                memory = decay*memory + (1-decay)*step.unsqueeze(-1)
        states, scales = [], []
        for i in range(steps):
            prev = current
            velocity, log_scale = self.advance(torch.cat((prev, context),-1)).chunk(2, dim=-1)
            rate = .4*velocity.tanh() - .05*prev
            if use_memory:
                rate = rate + (.6*self.remember.tanh()*memory).sum(-1)
            scale = .015+.18*log_scale.sigmoid()
            current = prev + rate
            if noise is not None:
                current = current + scale*noise[:,i]
            if use_memory:
                memory = decay*memory + (1-decay)*(current-prev).unsqueeze(-1)
            states.append(current)
            scales.append(scale)
        return torch.stack(states,1), torch.stack(scales,1)

    def predict(self, history, static, temperature, task, noise, *, memory_off=False):
        attention, context, query = self.setup(static, temperature, task)
        z = self.encode(history, static, attention)
        states, _ = self.evolve(z, context, noise.shape[1], noise, memory_off=memory_off)
        return self.decode(states, query, task), attention
