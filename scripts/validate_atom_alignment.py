"""Compare frozen developmental candidates to observable histories using validation only."""
from collections import defaultdict
import json
import joblib
import numpy as np
import torch

from prism.atom_model import AtomModel
from scripts import run_atom_alignment as ex


def main():
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    jobs=joblib.load(ex.ART/"baselines.joblib")
    result={}
    for method in ("observable","direct","persistence","aligned","rich"):
        scores=[]
        if method in ("aligned","rich"):
            rich=method=="rich"
            if rich:
                from scripts.refine_atom_alignment import STATIC, RICH, static_metadata
                if not (RICH/"aligned_26112632.json").exists():
                    continue
                from prism.atom_rich import AtomRichModel
                static_metadata(dev)
            folder=RICH if rich else ex.ART
            device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            for seed in ex.CFG["seeds"]:
                net=(AtomRichModel if rich else AtomModel)().to(device)
                state=torch.load(folder/f"aligned_{seed}.pt",map_location=device,weights_only=True)
                net.load_state_dict(state["model"])
                torch.manual_seed(seed+765)
                scores.append(ex.predict(net,dev,device,state["mean"],state["scale"],ex.CFG["draws"],method,rich=rich)[0])
        else:
            scores.append(ex.baseline_predict(dev,jobs,method)[0])
        by=defaultdict(lambda:defaultdict(list))
        for (tr,q,_,_),s in zip(dev,np.mean(scores,axis=0),strict=True):
            by[q.task][tr.protein].append(s)
        result[method]={t:float(np.mean([np.mean(v) for v in groups.values()])) for t,groups in by.items()}
    ex.save(ex.RESULT/"development.json",result)
    print(json.dumps(result,indent=1))


if __name__=="__main__":
    main()
