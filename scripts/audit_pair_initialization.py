"""Test directly observed pair distances as legal initial conditions for archived GLEs."""

from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_sparse_anchor_forecaster import project_development
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import bootstrap_ci, load_lock
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import evaluate
from scripts.train_relation_bottleneck import PREVIOUS, RESULT, key_fields

ARMS = ("estimated", "exact_present", "exact_history")


def observed_distances(rows, selected):
    """Measure a pair only when both requested alpha carbons were acquired."""
    value = np.zeros((len(rows),3),np.float32)
    possible = np.zeros(len(rows),bool)
    for i, ((tr,q,t,_), support) in enumerate(zip(rows,selected,strict=True)):
        ids = {j for j in support.flatten() if j >= 0 and tr.atom_labels[j].endswith(":CA")}
        operands = [{j for j in ids if q.mask[j]==role} for role in (1,2)]
        if all(len(g)==1 for g in operands):
            a,b = [next(iter(g)) for g in operands]
            value[i] = np.linalg.norm(tr.xyz[t-2:t+1,a]-tr.xyz[t-2:t+1,b],axis=-1)
            possible[i] = True
    return value,possible


def summarize(parts, cluster):
    means = defaultdict(lambda:defaultdict(list))
    keys = sorted(parts["estimated"][0])
    for k in keys:
        row = parts["estimated"][0][k]
        score = [np.mean([seed[k]["score"] for seed in s]) for s in parts.values()]
        means[row["task"]][cluster[k[0]]].append(score)
    report = {}
    for q, domains in means.items():
        scores = np.asarray([np.mean(s,axis=0) for s in domains.values()])
        report[q] = dict(groups=len(scores), mean=dict(zip(parts,scores.mean(0).tolist(),strict=True)),
            gain_ci95={key: bootstrap_ci(scores[:,0]-scores[:,i],26123244+q+i)
                       for i,key in enumerate(parts) if i})
    return report


def settings():
    registry = json.loads(REGISTRY.read_text())
    scores = Path("results/regime_rollout")
    return {
        "primary": (ex.cases(ex.read("validation", [ex.CFG["validation_replica"]])),
                    ex.REG["folds"]["validation"], scores/"locked_specialists_dev.jsonl.gz", "score"),
        "secondary": (ex.cases(read_development(registry)), registry["validation"],
                     scores/"secondary_development/matched_scores.jsonl.gz", "comparator"),
    }


def main():
    torch.set_num_threads(1)
    load_lock()
    start = time.monotonic()
    proto = json.loads((PREVIOUS/"protocol.json").read_text())
    cfg,study = proto["cfg"],proto["study"]
    out = RESULT/"pair_initialization"
    out.mkdir(parents=True,exist_ok=True)
    cohorts = {}
    for cohort,(full, specs, path, field) in settings().items():
        rows = [row for row in full if row[1].task in (4,5)]
        static_metadata(rows)
        cluster = {r["system"]:r["cluster"] for r in specs}
        baseline = read(path)
        records, evidence = [], defaultdict(list)
        diagnostic = []
        for seed in cfg["seeds"]:
            p = PREVIOUS/f"group_{seed}.pt"
            net,stats = restore_bundle(p,"cuda:0")
            before, indices = project_development(net,rows,"cuda:0",study["projection_batch"],
                                                  geometry_batch=study["geometry_batch"])
            distance, seen = observed_distances(rows, indices.cpu().numpy())
            shape = torch.as_tensor(seen,device=before.history.device)
            exact = before.history.new_tensor(distance)[:,:,None]
            standardized = (exact-stats[before.task,None,0])/stats[before.task,None,1]
            present = before.history.clone()
            present[shape,-1,:2] = standardized[shape,-1]
            history = before.history.clone()
            history[shape,:,:2] = standardized[shape]
            states = (before.history,present,history)
            rebuilt = (before.history[:, :, 0]*stats[before.task,None,1,0]+stats[before.task,None,0,0]).cpu().numpy()
            q = before.task.cpu().numpy()
            note = out/f"{cohort}_measurement_{seed}.jsonl.gz"
            with gzip.open(note,"wt") as stream:
                for (r,ok,a,b) in zip(rows,seen,distance,rebuilt,strict=True):
                    stream.write(json.dumps(dict(**key_fields(r),selected_pair=bool(ok),
                        observed=a.tolist() if ok else None, estimated=b.tolist()), allow_nan=False)+"\n")
            diagnostic.append(dict(seed=seed,sha256=ex.sha(note),rows=len(rows),task={
                t:dict(coverage=float(seen[q==t].mean()), mean_error_nm=float(np.abs(rebuilt[seen&(q==t),-1]
                   -distance[seen&(q==t),-1]).mean()),
                    estimated_other_side=float(((rebuilt[seen&(q==t),-1]<.8)
                        !=(distance[seen&(q==t),-1]<.8)).mean())) for t in (4,5)}))
            for name, state in zip(ARMS,states,strict=True):
                dest=out/f"{cohort}_{name}_{seed}.jsonl.gz"
                evaluate(net.dynamics,replace(before,history=state),rows,stats,seed,cfg,dest)
                raw = read(dest)
                if any(baseline[k]["target"]!=v["target"] for k,v in raw.items()):
                    raise ValueError("Pair audit changed targets")
                evidence[name].append(raw)
                records.append(dict(seed=seed,arm=name,rows=len(raw),sha256=ex.sha(dest)))
            print(cohort,seed,"pair initialization",diagnostic[-1],flush=True)
        evidence["specialist"] = [{k:dict(v,score=v[field]) for k,v in baseline.items()}]
        scored = summarize(evidence,cluster)
        cohorts[cohort]=dict(scores=scored,measurement=diagnostic,records=records)
        print(cohort,scored,flush=True)
    ex.save(out/"summary.json",dict(history_ns=2,horizon_ns=16,scope="selected two-atom initialization diagnosis",
                                   cohorts=cohorts,seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
