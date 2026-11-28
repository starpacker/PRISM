"""Per-variable physical clocks at matched runtime scalar slots for the tangent-chart relational kernel."""
from dataclasses import replace
from itertools import product
import numpy as np
from prism.v2.conditional_history import ConditionalHistoryPolicy,history_feature_batch,materialize_history,scope,widths
from prism.v2.operators import execute
from prism.v2.progressive_projector import allocate_history,materialize


def runtime_options(task,auxiliaries,observed_frames,state_budget):
    original=allocate_history(task,auxiliaries,observed_frames=observed_frames,state_budget=state_budget)
    total=sum(original)
    dims=widths(task,len(auxiliaries))
    limit=min(observed_frames,1+int(np.floor((task.budget.max_history_ns+1e-12)/task.protocol.stride_ns)))
    choices={"legacy":original}
    for h in product(range(1,min(limit,total-len(auxiliaries))+1),repeat=len(dims)):
        if h!=original and sum(h)==total and sum(x*d for x,d in zip(h,dims,strict=True))<=state_budget:
            choices["H"+"x".join(map(str,h))]=h
    return choices


class RuntimeMatchedHistoryPolicy(ConditionalHistoryPolicy):
    def project(self,task,reference,observed,auxiliaries,*,state_budget,mode="learned"):
        baseline=materialize(task,reference,observed,auxiliaries,state_budget=state_budget)
        aux=baseline.auxiliaries
        opts=runtime_options(task,aux,observed.n_frames,state_budget)
        detail,broad=scope(task,aux),scope(task,aux,broad=True)
        features={}
        if detail in self.supported and self.ranker is not None and mode in ("learned","raw","equal_learned"):
            vals=[execute(v.node,observed)[None] for v in baseline.mapping.variables]
            features={k:history_feature_batch(task,aux,vals,h,opts["legacy"],state_budget)[0] for k,h in opts.items()}
        action,fixed,gains=self.decide(detail,broad,opts,features,mode=mode,equal_names=tuple(opts))
        result=baseline if action=="legacy" else materialize_history(task,reference,observed,aux,opts[action],state_budget=state_budget)
        slots=sum(result.retained_frames)
        return replace(result,trace=(dict(action="ALLOCATE_HISTORY",chosen=action,comparison=fixed,mode=mode,
            options={k:list(v) for k,v in opts.items()},predicted_gain=gains,threshold=self.threshold,
            persistent_scalars=slots,physical_runtime_scalars=slots,physical_runtime_bytes=8*slots,encoded_history_scalars=result.state_scalars),))
