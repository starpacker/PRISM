"""Evaluate the frozen utility model on the separately registered development cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from prism.atom_data import load_traces
from prism.regime_rollout import RegimeRollout
from scripts import run_atom_alignment as ex
from scripts.regime_confirmation import load_lock, paired_tasks, predict_specialists
from scripts.summarize_regime_rollout import key, read
from scripts.train_regime_rollout import GeometryModel, RESULT, RUN, evaluate
from scripts.train_relational_rollout import STORE


REGISTRY = Path("data/splits/regime_secondary_development.json")


def read_development(manifest):
    control = manifest["evaluation"]
    if control != dict(replica=ex.CFG["validation_replica"],temperatures=ex.CFG["temperatures"],
                       history_ns=2,horizon_ns=16,origins_ns=ex.CFG["eval_starts"]):
        raise ValueError("Secondary development evaluation schedule differs from the reference")
    if any(ex.sha(Path(p))!=hash_ for p,hash_ in manifest["sources"].items()):
        raise ValueError("A cohort source has changed")
    def load(row):
        return list(load_traces(ex.ROOT, [row], control["temperatures"], [control["replica"]],
                                frames=ex.CFG["frames"]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [r for traces in pool.map(load,manifest["validation"]) for r in traces]


def load_weights(path,device):
    expected=json.loads(path.with_suffix(".json").read_text())["sha256"]
    if ex.sha(path)!=expected:
        raise ValueError(f"Unexpected checkpoint content: {path}")
    return torch.load(path,weights_only=True,map_location=device)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch.set_num_threads(2)
    locks=load_lock()
    manifest=json.loads(REGISTRY.read_text())
    protocol=json.loads((RUN/"protocol.json").read_text())
    old=json.loads((STORE/"protocol.json").read_text())
    if protocol["train_split"] != ex.sha(ex.MANIFEST):
        raise ValueError("Training split differs")
    rows=ex.cases(read_development(manifest))
    output=RESULT/"secondary_development"
    output.mkdir(parents=True,exist_ok=True)
    comparator=predict_specialists(rows,locks)
    scores={}
    raw_hash={}
    for seed in protocol["config"]["seeds"]:
        geometry=GeometryModel(old["config"]).to(args.device).eval()
        state=load_weights(RUN/f"geometry_utility_{seed}.pt",args.device)
        geometry.load_state_dict(state["model"])
        model=RegimeRollout(old["config"]["coordinates"]).to(args.device).eval()
        model.load_state_dict(load_weights(RUN/f"dynamics_utility_{seed}.pt",args.device)["model"])
        path=output/f"utility_{seed}.jsonl.gz"
        result,_,seconds=evaluate(model,geometry,rows,seed,state["stats"],protocol["config"],args.device,path)
        scores[seed]=result
        raw_hash[path.name]=ex.sha(path)
        print(seed,"windows",len(rows),"seconds",round(seconds,1),"distance",round(result[4][0],5),flush=True)
    by_seed=[read(output/f"utility_{seed}.jsonl.gz") for seed in protocol["config"]["seeds"]]
    clusters={r["system"]:r["cluster"] for r in manifest["validation"]}
    ids=[]
    candidate=[]
    comparison=output/"matched_scores.jsonl.gz"
    with gzip.open(comparison,"wt") as stream:
        for (tr,q,t,y),b in zip(rows,comparator,strict=True):
            case=dict(protein=tr.protein,replica=tr.replica,origin=t,temp=tr.temp,task=q.task,query=q.key,target=y)
            ids.append((tr.protein,clusters[tr.protein],q.task,y))
            rows_scored=[v[key(case)] for v in by_seed]
            if any(v["target"]!=y for v in rows_scored):
                raise ValueError("Outcome mismatch in the secondary paired run")
            v=float(np.mean([r["score"] for r in rows_scored]))
            candidate.append(v)
            stream.write(json.dumps({**case,"contender":v,"comparator":float(b)},allow_nan=False)+"\n")
    ex.save(output/"summary.json",dict(scope="secondary development, previously unused validation clusters",
            registry=ex.sha(REGISTRY),lock=ex.sha(Path("artifacts/regime_specialist_lock/lock.json")),
            windows=len(rows),seed_result=scores,paired=paired_tasks(ids,candidate,comparator,draws_seed=26112971),
            raw_sha256={**raw_hash,comparison.name:ex.sha(comparison)}))


if __name__=="__main__":
    main()
