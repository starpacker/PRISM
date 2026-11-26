"""Task-conditioned invariant geometry and a shared auxiliary-memory rollout."""
import torch
from torch import nn

from prism.instability_data import TASKS


def perturb_projection(attention, gumbel_scale, generator):
    if not gumbel_scale:
        return attention
    uniform = torch.rand(attention.shape,dtype=attention.dtype,device=attention.device,generator=generator)
    gumbel = -(-uniform.clamp(1e-6,1-1e-6).log()).log()
    return (attention.clamp_min(1e-30).log()+gumbel_scale*gumbel).softmax(1)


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

    def setup(self, static, temperature, task, *, gumbel_scale=0., generator=None, mask_task=False, selector_task=None):
        query = self.task_input(task, static.dtype)
        selector_query = query if selector_task is None else self.task_input(selector_task,static.dtype)
        if mask_task:
            selector_query = torch.full_like(query,1/len(TASKS))
        scorer_input = static if self.mode=="universal" else torch.cat(
            (static, selector_query[:,None].expand(-1, self.groups, -1)), -1)
        attention = (self.scorer(scorer_input)/.45).softmax(1)
        context = torch.cat((static.mean(1), temperature[:,None]), -1)
        return perturb_projection(attention,gumbel_scale,generator), context, query

    def setup_history(self, history, static, temperature, task, **kwargs):
        return self.setup(static,temperature,task,**kwargs)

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
        attention, context, query = self.setup_history(history,static,temperature,task)
        z = self.encode(history, static, attention)
        states, _ = self.evolve(z, context, noise.shape[1], noise, memory_off=memory_off)
        return self.decode(states, query, task), attention


def cumulative_incidence(logits, dwell):
    rate = logits.sigmoid()
    rate = torch.cat((torch.zeros_like(rate[:,:dwell-1]), rate[:,dwell-1:]),dim=1)
    return 1-torch.cumprod(1-rate,dim=1)


class RiskModel(InstabilityModel):
    """First-passage readout evaluated along autonomously generated latent states."""

    def __init__(self, groups, slots, mode):
        super().__init__(groups,slots,"universal" if mode=="risk_universal" else "conditioned")
        self.hazard = nn.Sequential(nn.Linear(3*slots+7,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.constant_(self.hazard[-1].bias,-3.8)

    def event_logits(self, generated, z_history, context, origin):
        length = generated.shape[1]
        initial = z_history[:,-1]
        motion = z_history[:,-1]-z_history[:,0]
        initial_info = torch.cat((initial,motion,context,origin[:,None]/100),dim=-1)
        steps = torch.arange(1,length+1,device=generated.device,dtype=generated.dtype)[None,:,None]/32
        traits = torch.cat((generated,initial_info[:,None].expand(-1,length,-1),steps.expand(len(generated),-1,-1)),dim=-1)
        return self.hazard(traits).squeeze(-1)

    def predict_risk(self, history, static, temp, task, noise, origin, dwell, *, memory_off=False, freeze_event_path=False,
                     mask_task=False, swap_task=False):
        wrong = (task+1)%len(TASKS) if swap_task else None
        attention, context, query = self.setup_history(history,static,temp,task,mask_task=mask_task,selector_task=wrong)
        z = self.encode(history,static,attention)
        states,_ = self.evolve(z,context,noise.shape[1],noise,memory_off=memory_off)
        event_states = z[:,-1:].expand_as(states) if freeze_event_path else states
        risk = cumulative_incidence(self.event_logits(event_states,z,context,origin),dwell)
        return self.decode(states,query,task),attention,risk
