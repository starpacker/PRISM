"""Task-conditioned sparse state selection and shared stochastic propagation."""
import torch
from torch import nn


class Projector(nn.Module):
    def __init__(self, in_features, slots):
        super().__init__()
        self.slots = slots
        self.scorer = nn.Sequential(nn.Linear(in_features, 32), nn.SiLU(), nn.Linear(32, 1))

    def select(self, traits, bias=None):
        scores = self.scorer(traits).squeeze(-1)
        if bias is not None:
            scores = scores + bias
        indices = scores.topk(self.slots, dim=-1).indices
        hard = torch.nn.functional.one_hot(indices, scores.shape[-1]).to(scores.dtype)
        if not self.training:
            return hard, indices
        used = hard.cumsum(dim=1) - hard
        alternatives = (scores[:, None, :] / 0.65).masked_fill(used.bool(), -torch.inf).softmax(-1)
        return hard + (alternatives - alternatives.detach()), indices

    @staticmethod
    def project(values, weights):
        return torch.einsum("bsf,btfc->btsc", weights, values)


class SharedGLE(nn.Module):
    """Discrete-time auxiliary-state GLE with bounded memory decay."""

    def __init__(self, width, memory=True):
        super().__init__()
        self.memory = memory
        self.drift = nn.Sequential(nn.Linear(width + 2, 32), nn.SiLU(), nn.Linear(32, 2))
        self.noise = nn.Sequential(nn.Linear(width + 2, 24), nn.SiLU(), nn.Linear(24, 2))
        if memory:
            self.decay = nn.Parameter(torch.tensor([-1.0, 1.2]))
            self.strength = nn.Parameter(torch.tensor([0.10, 0.10]))

    def update_memory(self, memory, increment):
        decay = self.decay.sigmoid()
        return memory * decay + increment.unsqueeze(-1) * (1 - decay)

    def rollout(self, history, context, steps, noise=None):
        current = history[:, -1]
        if self.memory:
            memory = current.new_zeros((*current.shape, 2))
            for increment in history.diff(dim=1).unbind(1):
                memory = self.update_memory(memory, increment)
        if context.ndim == 2:
            context = context[:, None].expand(-1, current.shape[1], -1)
        means, scales = [], []
        for i in range(steps):
            inputs = torch.cat((context, current), dim=-1)
            increment = 0.3 * self.drift(inputs).tanh() - 0.05 * current
            if self.memory:
                increment = increment + (memory * (0.6 * self.strength.tanh())).sum(dim=-1)
            scale = 0.01 + 0.3 * torch.nn.functional.softplus(self.noise(inputs))
            mean = current + increment
            following = mean if noise is None else mean + scale * noise[:, i]
            if self.memory:
                memory = self.update_memory(memory, following - current)
            means.append(following)
            scales.append(scale)
            current = following
        return torch.stack(means, dim=1), torch.stack(scales, dim=1)


class TaskDynamics(nn.Module):
    """Learn an inspectable selector, a geometric readout, and shared dynamics."""

    def __init__(self, slots, mode):
        super().__init__()
        self.mode = mode
        if mode != "direct":
            self.projector = Projector(18 if mode != "universal" else 8, slots)
            self.readout = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 3))
        self.dynamics = SharedGLE(8, memory=mode != "markov")

    def encode(self, traits, frames, targets=None, explore=False):
        if self.mode == "direct":
            if targets is None:
                raise ValueError("direct baseline requires authorized target history")
            op = traits[:, 0, 8:12]
            context = torch.cat((op, op.new_zeros(op.shape)), dim=-1)[:, None]
            return targets.unsqueeze(-2), context, None, None
        inputs = traits if self.mode != "universal" else traits[..., :8]
        bias = None
        if explore:
            u = torch.rand_like(traits[..., 0]).clamp(1e-6, 1-1e-6)
            bias = -0.35 * (-u.log()).log()
        weights, indices = self.projector.select(inputs, bias)
        static = torch.einsum("bsf,bfd->bsd", weights, traits)
        return self.projector.project(frames, weights), static[..., :8], self.readout(static), indices

    def decode(self, states, readout):
        if readout is None:
            return states.squeeze(-2)
        votes = readout[..., :1].softmax(dim=-2)
        factor = 1 + readout[..., 1:].tanh()
        return (states * (votes * factor)[:, None]).sum(dim=-2)

    def selection_loss(self, traits, frames, target):
        if self.mode == "direct":
            return frames.new_zeros(())
        inputs = traits if self.mode != "universal" else traits[..., :8]
        scores = self.projector.scorer(inputs).squeeze(-1)
        # Train ranking from the ability of each generic channel to read the
        # observable on real development frames. Atom IDs are never labels.
        x = frames
        target = target.unsqueeze(-2)
        coefficient = (x * target).sum(dim=(1, 3)) / (x.square().sum(dim=(1, 3)) + .02)
        error = (x * coefficient[:, None, :, None] - target).square().mean(dim=(1, 3))
        teacher = (-error / (0.08 + error.mean(dim=-1, keepdim=True))).softmax(-1)
        return -(teacher * scores.log_softmax(-1)).sum(dim=-1).mean()
