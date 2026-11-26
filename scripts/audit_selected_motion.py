"""Test selected atomic geometry forecasting with and without past motion."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.peptide_neighborhoods import STRUCTURE_TASKS
from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import select_support
from scripts import run_atom_alignment as ex
from scripts.audit_backbone_probe import extract
from scripts.audit_backbone_support import topology
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_mixture_bottleneck import fit, predict
from scripts.audit_relation_bottleneck import cohort_files, read_protocol
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.regime_confirmation import bootstrap_ci
from scripts.summarize_regime_rollout import key, read
from scripts.train_relation_bottleneck import MIXTURE_SOURCE, PREVIOUS, RESULT, key_fields

ARMS = ("full", "no_motion")


@torch.inference_mode()
def collect(model, rows, table, batch):
    values = {key:[] for key in ARMS}
    for i in range(0,len(rows),batch):
        part = rows[i:i+batch]
        xyz, elem, resid, role, task, _ = ex.batch(part,"cuda:0")
        meta = extras(part,"cuda:0")
        chosen = select_support(model.selector,xyz,elem,resid,canonical_roles(role,task),task,
                                meta["reference"],meta["names"],model.capacity).cpu().numpy()
        for (tr,q,t,_),ids in zip(part,chosen,strict=True):
            if tr.protein not in table:
                table[tr.protein] = topology(tr)
            atoms = np.unique(ids[ids>=0])
            for mode in ARMS:
                values[mode].append(extract(tr,q,t,atoms,table[tr.protein],history=mode=="full"))
    return {mode:np.stack(x) for mode,x in values.items()}


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    proto = read_protocol()
    samples = MIXTURE_SOURCE/"protocol.json"
    if ex.sha(samples) != proto["train_protocol_sha256"]:
        raise ValueError("Changed selected motion training cohort")
    all_rows = ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    registry = json.loads(REGISTRY.read_text())
    rows = {
        "train":[all_rows[i] for i in json.loads(samples.read_text())["training_indexes"]],
        "primary":ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),
        "secondary":ex.cases(read_development(registry)),
    }
    del all_rows
    rows = {k:[r for r in v if r[1].task in STRUCTURE_TASKS] for k,v in rows.items()}
    for part in rows.values():
        static_metadata(part)
    cases = cohort_files()
    locked = {part:read(path) for part,(_,path,_) in cases.items()}
    group = {part:{d["system"]:d["cluster"] for d in spec} for part,(spec,_,_) in cases.items()}
    tasks = {part:np.asarray([r[1].task for r in v]) for part,v in rows.items()}
    labels = {part:np.asarray([r[3] for r in v]) for part,v in rows.items()}
    clustered = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    path = RESULT/"selected_motion.jsonl.gz"
    with gzip.open(path,"wt") as output:
        for seed in proto["cfg"]["seeds"]:
            model,_ = restore_bundle(PREVIOUS/f"group_{seed}.pt","cuda:0")
            table = {}
            values = {k:collect(model,v,table,proto["study"]["projection_batch"]) for k,v in rows.items()}
            for q in STRUCTURE_TASKS:
                train = tasks["train"]==q
                models = {}
                for mode in ARMS:
                    x = values["train"][mode][train]
                    keep = np.isfinite(x).any(0)
                    models[mode] = fit(x[:,keep],labels["train"][train],q), keep
                for part,(_,_,field) in cases.items():
                    selected = tasks[part]==q
                    forecasts = []
                    for mode,(predictor,keep) in models.items():
                        y = predict(predictor,values[part][mode][selected][:,keep],q)
                        forecasts.append(ex.score(y,labels[part][selected],tasks[part][selected]))
                    for r,full,latest in zip((v for v in rows[part] if v[1].task==q),*forecasts,strict=True):
                        details = key_fields(r)
                        expert = locked[part][key(details)]
                        if details["target"]!=expert["target"]:
                            raise ValueError("Changed reference result")
                        protein = details["protein"]
                        numbers = [float(full),float(latest),expert[field]]
                        clustered[part][q][group[part][protein]][protein].append(numbers)
                        output.write(json.dumps(dict(**details,cohort=part,seed=seed,scores=numbers),
                                                allow_nan=False)+"\n")
            print(seed,"selected motion",round(time.monotonic()-start,1),flush=True)
    result = {}
    for part,data in clustered.items():
        result[part] = {}
        for q,m in data.items():
            by_domain = np.asarray([np.mean([np.mean(y,axis=0) for y in x.values()],axis=0) for x in m.values()])
            change = by_domain[:,1]-by_domain[:,0]
            result[part][q] = dict(score=by_domain.mean(0).tolist(), cohorts=len(m),
                                   benefit_of_history=bootstrap_ci(change,26124129+q))
    ex.save(RESULT/"selected_motion.json",dict(history_ns=2,horizon_ns=16,
        columns=[*ARMS,"locked"], rows={k:len(v) for k,v in rows.items()},
        seconds=time.monotonic()-start, sha256=ex.sha(path), scores=result))


if __name__ == "__main__":
    main()
