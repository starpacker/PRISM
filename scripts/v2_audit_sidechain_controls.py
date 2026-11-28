"""Audit task-preserving probe parity and direct T03 reference under equal retention."""

from collections import defaultdict
from dataclasses import replace
import json

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.layout_proposer import layout_history, physical_encodings
from prism.v2.operators import execute
from prism.v2.proposer_probes import ridge_prediction
from prism.v2.sidechain_proposer import expanded_bank
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_layout_proposer as layout
from scripts import v2_train_region_proposer as base
from scripts import v2_train_sidechain_proposer as side
from scripts.v2_train_open_relational_projector import writez


def training_extreme(prior, cfg, layout_config):
    largest = None
    for case in prior["train"]:
        info, _, scores = layout.archive_load(case, layout_config)
        if not len(scores):
            continue
        candidate = int(scores[:, -1].argmax())
        key = scores[candidate, -1]
        if largest is None or key > largest[0]:
            task = next(r for r in info["tasks"] if r["offset"] <= candidate < r["offset"]+r["n_pairs"])
            largest = key, case, task, candidate-task["offset"]
    _, case, task, position = largest
    packed, _, _ = side.load(case, cfg)
    task_description = next(t for t in packed["tasks"] if t["hash"] == task["task_sha256"])
    fit, held = (np.array(task_description[k]) for k in ("fit","held"))
    from prism.v2.taskspec import parse_task
    spec = parse_task(task_description["task"])
    root = deploy.source_root()
    rep, stride = base.kernel.geometry(root, case)
    trajectory = atlas.build_structure(rep, np.arange(0,rep.n_frames,stride))
    reference = replace(trajectory, xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    pair = task["pairs"][position]
    bank = expanded_bank(reference, limit=prior["anchor_limit"])
    values = np.stack([execute(bank[i].node, trajectory) for i in pair])
    series = physical_encodings(values,[bank[i] for i in pair])
    first, second = (layout_history(series, ((0,1),), ids, temporal=False) for ids in (fit,held))
    truth = execute(spec.observable,trajectory)
    prediction = ridge_prediction(first,truth[fit][None,:,None],second)[1]
    _, _, archived = layout.archive_load(case,layout_config)
    return dict(system=case["system"],cluster=case["cluster"],task=task["family"],pair=pair,
        physical_programs=[packed["candidates"][i]["name"] for i in pair],
        fit_origins=len(fit),held_origins=len(held), reference_standard_deviation_nm=[float(truth[x].std()) for x in (fit,held)],
        coordinate_standard_deviation_by_block=[v.std(axis=1).tolist() for v in (first,second)],
        reconstruction_nm_range=[float(prediction.min()),float(prediction.max())],
        reference_held_nm_range=[float(truth[held].min()),float(truth[held].max())],
        singleton=task["single_score"], pair_score=archived[task["offset"]+position].tolist())


def main():
    prior,cfg=side.configuration()
    _,_,layout_cfg=layout.registered()
    paired = defaultdict(list)
    parity = np.zeros(4)
    compared = 0
    selected = {}
    import gzip
    with gzip.open(side.DEST/"development_rows.json.gz","rt") as f:
        for r in json.load(f):
            selected[r["system"],r["replica"],r["task_hash"]] = r
    cases = prior["train"] + prior["development"]
    for case, original in zip(cases,base.packs(cases,prior),strict=True):
        info,x,y=side.load(case,cfg)
        prior_rows={r["task_sha256"]:r for r in original["tasks"]}
        for i, task in enumerate(info["tasks"]):
            former = prior_rows[task["hash"]]
            if (task["outcome_hash"]!=former["outcome_hash"] or task["fit"]!=former["fit_origins"]
                    or task["held"]!=former["score_origins"]):
                raise ValueError("published task labels or windows changed")
            before = np.column_stack([former[k] for k in side.FIELDS])
            count = info["n_backbone"]
            parity = np.maximum(parity, np.max(np.abs(before - y[i,:count]),axis=0))
            compared += count
            if case["track"]=="train" or task["family"]!="T03":
                continue
            direct = np.flatnonzero(x[i,:,-1]==1)
            if len(direct)!=1:
                continue
            key=case["system"],case["replica"],task["hash"]
            proposal=selected[key]["ids"]["expanded"]
            paired[case["track"]].append(dict(system=case["system"],cluster=case["cluster"],
                task_hash=task["hash"], direct=y[i,direct[0]].tolist(), proposed=y[i,proposal].tolist()))
    result = {}
    for track,rows in paired.items():
        by_cluster=defaultdict(list)
        for r in rows:
            by_cluster[r["cluster"]].append(np.asarray(r["proposed"])-r["direct"])
        delta=np.stack([np.mean(rs,axis=0) for rs in by_cluster.values()])
        draws=np.random.default_rng(cfg["seed"]).integers(len(delta),size=(5000,len(delta)))
        result[track]=dict(tasks=len(rows),clusters=len(delta),proposed_minus_direct=delta.mean(axis=0).tolist(),
                          ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975],axis=0).T.tolist())
    if np.max(parity)>1e-9:
        raise ValueError(f"same candidates received different measurements {parity}")
    output=layout.DEST/"control_rows.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output,dict(paired))
    coverage._write(layout.DEST/"probe_controls.json",dict(fields=side.FIELDS, backbone_scores_verified=compared,
        backbone_max_difference=parity.tolist(), direct_t03=result,max_training_case=training_extreme(prior,cfg,layout_cfg),
        rows_sha256=base.file_hash(output),scope="Retrospective diagnostic using the original registered score and archived selections."))


if __name__ == "__main__":
    main()
