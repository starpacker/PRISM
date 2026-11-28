"""v2.0 conjunctive readout for two independently specified circular passages."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.labels import circular_initial_core, label_future
from prism.v2.taskspec import TaskSpec


@dataclass(frozen=True)
class JointRotamerTask:
    sites: tuple[TaskSpec, TaskSpec]

    def __post_init__(self):
        if len(self.sites)!=2:
            raise ValueError("a conjunction requires two sites")
        a,b=self.sites
        if (a.observable==b.observable or a.protocol!=b.protocol or a.condition!=b.condition
                or a.horizon_frames!=b.horizon_frames or a.dwell_frames!=b.dwell_frames
                or any(t.prediction.type!="circular_first_passage" for t in self.sites)):
            raise ValueError("joint sites must have distinct observables and matching circular event protocols")

    def observed_onset(self, prefix, future):
        first=self.sites[0]
        if np.shape(prefix)!=(2,first.protocol.history_frames) or np.shape(future)!=(2,first.horizon_frames):
            raise ValueError("expected a legal prefix and full 5 ns truth for both declared sites")
        onset=[]
        for t,obs,path in zip(self.sites,prefix,future,strict=True):
            known=label_future(t,np.r_[obs,path],len(obs)-1)
            onset.append(known.event_frame-known.start if known.event else None)
        return max(onset) if all(v is not None for v in onset) else None

    def forecast_cdf(self, prefix, paths):
        t=self.sites[0]
        trajectories=np.asarray(paths)
        if (np.shape(prefix)!=(2,t.protocol.history_frames) or trajectories.ndim!=3
                or trajectories.shape[0]!=2 or trajectories.shape[1]<1 or trajectories.shape[2]!=t.horizon_frames
                or not np.isfinite(trajectories).all()):
            raise ValueError("expected paired site paths [2,draw,time] and their legal prefixes")
        indicators=[]
        for task,obs,forecast in zip(self.sites,prefix,trajectories,strict=True):
            initial=circular_initial_core(task,obs)
            if initial is None:
                raise ValueError("both sites need a defined observed initial basin")
            states=task.prediction.circular_cores.classify(forecast)
            blocks=sliding_window_view(states,task.dwell_frames,axis=-1)
            entered=(blocks[...,0]>=0)&(blocks[...,0]!=initial)&np.all(blocks==blocks[...,:1],axis=-1)
            indicators.append(np.logical_or.accumulate(entered,axis=-1))
        return (indicators[0]&indicators[1]).mean(axis=0)
