"""Diagnose the difference between static-contact geometry and the registered observable."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.contact_aware_support import CONTACT_TASKS
from scripts import run_atom_alignment as ex
from scripts.audit_anchor_contact_coverage import carbon_alpha, edges
from scripts.audit_edge_projection import restore
from scripts.audit_sparse_anchor_forecaster import project_development
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import STATIC, static_metadata
from scripts.train_edge_projection import RESULT, RUN


def metric(row, picked):
    tr,q,t,_=row
    ca=carbon_alpha(tr.atom_labels)
    camera=tr.xyz[t-2:t+1]
    true=q.y[t-2:t+1]
    result={}
    for label,ref in (("static",STATIC[tr.protein][0]),("registered",tr.xyz[0])):
        a,b=edges(ref,ca,q.mask,q.task==6)
        both=np.isin(a,picked)&np.isin(b,picked)
        observed=np.linalg.norm(camera[:,a]-camera[:,b],axis=-1)<.8
        for name,frame in (("full",observed),("selected",observed[:,both])):
            if frame.shape[1]:
                y=frame.mean(-1)
                y=1.-y if q.task==6 else y
                result[f"{label}_{name}"]=float(np.abs(y-true).mean())
            else:
                result[f"{label}_{name}"]=None
    if result["registered_full"]>1e-6:
        raise ValueError("Label graph reconstruction mismatch")
    return result


def main():
    start=time.monotonic()
    torch.set_num_threads(1)
    p=json.loads((RUN/"protocol.json").read_text())
    if p["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    rows=[r for r in ex.cases(read_development(json.loads(REGISTRY.read_text()))) if r[1].task in CONTACT_TASKS]
    static_metadata(rows)
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    path=RESULT/"reference_gap.jsonl.gz"
    with gzip.open(path,"wt") as out:
        for s in p["cfg"]["seeds"]:
            model,_=restore("source",s,"cuda:0")
            _,selected=project_development(model,rows,"cuda:0",p["study"]["projection_batch"],
                                            geometry_batch=p["study"]["geometry_batch"])
            for x,ids in zip(rows,selected.cpu().numpy(),strict=True):
                tr,q,t,_=x
                scores=metric(x,np.unique(ids[ids>=0]))
                for k,v in scores.items():
                    if v is not None:
                        groups[q.task][k][tr.protein].append(v)
                out.write(json.dumps(dict(seed=s,protein=tr.protein,temp=tr.temp,replica=tr.replica,
                    task=q.task,query=q.key,origin=t,**scores),allow_nan=False)+"\n")
    result={q:{k:float(np.mean([np.mean(v) for v in p.values()])) for k,p in d.items()} for q,d in groups.items()}
    ex.save(RESULT/"reference_gap.json",dict(scope="Observed history and retrospective label graph",
        rows=len(rows),score=result,sha256=ex.sha(path),seconds=time.monotonic()-start))
    print(result,flush=True)


if __name__=="__main__":
    main()
