"""Export auditable generated 16 ns paths for the pre-specified first test protein."""
import gzip
import json

import numpy as np
import torch

from prism.atom_data import load_traces
from prism.atom_model import AtomModel
from scripts import run_atom_alignment as ex
from scripts.refine_atom_alignment import RICH, extras, static_metadata


def main():
    from prism.atom_rich import AtomRichModel
    selection=json.loads((ex.ART/"selection.json").read_text())
    if not (ex.RESULT/"evaluation.json").exists():
        raise RuntimeError("Export paths only after primary evaluation")
    rich=selection["aligned"]["chosen"]=="rich"
    seed=ex.CFG["seeds"][0]
    folder=RICH if rich else ex.ART
    state=torch.load(folder/f"aligned_{seed}.pt",map_location="cpu",weights_only=True)
    net=(AtomRichModel if rich else AtomModel)().eval()
    net.load_state_dict(state["model"])
    row=ex.REG["folds"]["unseen_protein"][0]
    tr=next(load_traces(ex.ROOT,[row],[413],[4],frames=3))
    seen=sorted((q for q in tr.queries if not q.heldout and not q.composition_holdout),key=lambda q:q.key)
    outputs={}
    for task in range(10):
        q=next((q for q in seen if q.task==task),None)
        if q is None:
            continue
        rows=[(tr,q,2,0.)]
        static_metadata(rows)
        recorded=[]
        hook=net.dynamics.register_forward_hook(lambda _m,_a,out: recorded.append(out.detach()))
        torch.manual_seed(seed+95)
        with torch.no_grad():
            pred,ind,latent=net(*ex.batch(rows,"cpu"),horizon=16,draws=8,**(extras(rows,"cpu") if rich else {}))
        hook.remove()
        values=ex.decode(pred,torch.tensor([task]),state["mean"],state["scale"])
        outputs[task]=dict(query=q.key,indices=ind[0].tolist(),initial=latent[0].tolist(),
                           generated=recorded[0][0].tolist(),predictions=values[0].tolist())
    with gzip.open(ex.RESULT/"example_rollouts.json.gz","wt") as f:
        json.dump(dict(protein=tr.protein,temperature=413,replica=4,origin_ns=2,lead_ns=list(range(1,17)),
                       seed=seed+95,model_seed=seed,observed_ns=[0,1,2],tasks=outputs),f)


if __name__=="__main__":
    main()
