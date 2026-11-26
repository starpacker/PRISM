"""Calibrate history-conditioned weights without changing any GLE component path."""

import torch
from torch import nn

from prism.atom_model import _mlp
from prism.regime_rollout import RegimeRollout

ADJUSTED_TASKS = (7, 8, 9)


class AdjustedRegimeRollout(RegimeRollout):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.adjustment = _mlp(3*dimension + 18, 64, 4)
        nn.init.zeros_(self.adjustment[-1].weight)
        nn.init.zeros_(self.adjustment[-1].bias)
        self.register_buffer("adjusted_tasks", torch.tensor(ADJUSTED_TASKS))

    def adjusted_logits(self, original, history, task, temp, origin=None):
        t = torch.zeros_like(temp) if origin is None else origin
        delta = history.diff(dim=1).flatten(1)
        inputs = torch.cat((history[:, -1], delta, self.task(task),
                            (temp[:, None]-400.)/100.,t[:, None]/100.), dim=-1)
        tilt = 4. * self.adjustment(inputs).tanh()
        active = torch.isin(task,self.adjusted_tasks)
        return original + tilt.masked_fill(~active[:,None],0.)

    def components(self, history, task, temp, origin=None):
        logits, drift, scale = super().components(history,task,temp,origin)
        return self.adjusted_logits(logits,history,task,temp,origin), drift, scale
