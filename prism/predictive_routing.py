"""History-conditioned projection with a development-only local utility estimator."""
import torch
from torch import nn

from prism.instability_data import TASKS
from prism.instability_model import RiskModel, perturb_projection


class PredictiveRouter(RiskModel):
    def __init__(self, groups, slots):
        super().__init__(groups,slots,"risk_conditioned")
        self.scorer=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,slots*len(TASKS)))
        self.local_forecaster=nn.Sequential(nn.Linear(30,48),nn.SiLU(),nn.Linear(48,1))

    @staticmethod
    def traits(history,static):
        return torch.cat((static,history[:,-1],history[:,-1]-history[:,0]),dim=-1)

    def setup_history(self,history,static,temp,task,*,mask_task=False,selector_task=None,
                      gumbel_scale=0.,generator=None):
        true_query=self.task_input(task,static.dtype)
        selector=true_query if selector_task is None else self.task_input(selector_task,static.dtype)
        if mask_task:
            selector=torch.full_like(selector,1/len(TASKS))
        logits=self.scorer(self.traits(history,static)).reshape(len(static),self.groups,len(TASKS),self.slots)
        weight=(torch.einsum("bgqs,bq->bgs",logits,selector)/.45).softmax(dim=1)
        context=torch.cat((static.mean(1),temp[:,None]),dim=-1)
        return perturb_projection(weight,gumbel_scale,generator),context,true_query

    def local_forecast_loss(self,history,static,temp,task,future,threshold,dwell,initial):
        query=self.task_input(task,static.dtype)
        horizon=temp.new_full((len(temp),1),future.shape[1]/32)
        prompt=torch.cat((query,temp[:,None],horizon),dim=-1)
        x=torch.cat((self.traits(history,static),prompt[:,None].expand(-1,self.groups,-1)),dim=-1)
        logits=self.local_forecaster(x).squeeze(-1)
        frac=torch.where((task==1)[:,None],logits.sigmoid(),logits)
        target=future[:,-1:].expand_as(logits)
        mse=(frac-target).square()/(torch.where((task==1)[:,None],.3,.1)**2)
        occurred=(future.unfold(1,dwell,1)>=threshold).all(-1).any(-1)
        label=occurred[:,None].expand_as(logits).float()
        event=torch.nn.functional.binary_cross_entropy_with_logits(logits,label,reduction="none")
        event=torch.where((initial<threshold)[:,None],event,(logits.sigmoid()-target).square())
        return torch.where((task==3)[:,None],event,mse)
