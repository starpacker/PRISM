"""Count full native contact edges visible to the frozen sparse selector."""

from collections import defaultdict
from functools import lru_cache
import gzip
import json
import time

import numpy as np
import torch

from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import select_support
from scripts import run_atom_alignment as ex
from scripts.audit_sparse_anchor_forecaster import from_saved
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import STATIC, extras, static_metadata
from scripts.train_trajectory_distillation import RESULT


@lru_cache(maxsize=100)
def carbon_alpha(atom_labels):
    return np.flatnonzero([name.endswith(":CA") for name in atom_labels])


def edges(reference, ca, role, directed):
    left, right = np.triu_indices(len(ca),k=4)
    if directed:
        valid = (role[ca[left]]==1) & (role[ca[right]]==2)
        left,right = left[valid],right[valid]
    start,end = ca[left],ca[right]
    native = np.linalg.norm(reference[start]-reference[end],axis=-1) < .8
    return start[native],end[native]


def measure_case(row, ids, rng):
    tr,q,origin,_ = row
    ca = carbon_alpha(tr.atom_labels)
    unique = np.unique(ids[ids>=0])
    residues = np.unique(tr.resid[unique])
    retained = np.isin(ca,unique).sum()
    frames = tr.xyz[origin-2:origin+17]
    reference = STATIC[tr.protein][0]
    graphs = {}
    contact_matrices = {}
    for name,ref in (("static_reference",reference),("registered_label_graph",tr.xyz[0])):
        a,b = edges(ref,ca,q.mask,q.task==6)
        visible = np.isin(a,unique) & np.isin(b,unique)
        residues_visible = np.isin(tr.resid[a],residues) & np.isin(tr.resid[b],residues)
        contact = np.linalg.norm(frames[:,a]-frames[:,b],axis=-1) < .8
        true_retained = contact.mean(-1) if len(a) else None
        contact_matrices[name] = contact
        if name == "registered_label_graph":
            expected = q.y[origin-2:origin+17] if q.task==1 else 1-q.y[origin-2:origin+17]
            np.testing.assert_allclose(true_retained,expected,atol=1e-7)
        error = np.abs(contact[:,visible].mean(-1)-true_retained) if visible.any() else None
        graphs[name] = dict(edges=int(len(a)),exact_visible=int(visible.sum()),
            both_residues_visible=int(residues_visible.sum()),
            history_mae=float(error[:3].mean()) if error is not None else None,
            future_mae=float(error[3:].mean()) if error is not None else None)
    # Observation control. Drawing E static edges uses at most 2E atoms and
    # depends on neither observed nor future coordinates of this trajectory.
    static = contact_matrices["static_reference"]
    actual = contact_matrices["registered_label_graph"].mean(-1)
    edge_budget = min(len(unique)//2,static.shape[1])
    unbiased = None
    if edge_budget:
        sample = np.stack([rng.choice(static.shape[1],edge_budget,replace=False) for _ in range(16)])
        error = np.abs(static[:,sample].mean(-1) - actual[:,None])
        unbiased = dict(edges=edge_budget,history_mae=float(error[:3].mean()),
                        future_mae=float(error[3:].mean()))
    return dict(protein=tr.protein,task=q.task,temperature=tr.temp,replica=tr.replica,origin=origin,
        query=q.key,distinct_atoms=len(unique),distinct_residues=len(residues),
        exact_ca=int(retained),all_ca=len(ca),graphs=graphs,static_edge_control=unbiased)


@torch.inference_mode()
def audit_seed(rows,seed,device,out):
    model,_ = from_saved("a128_z32",seed,device)
    metrics = []
    rng = np.random.default_rng(26116291)
    with gzip.open(out,"wt") as stream:
        for i in range(0,len(rows),48):
            part = rows[i:i+48]
            xyz,elem,resid,role,task,_ = ex.batch(part,device)
            meta = extras(part,device)
            index = select_support(model.selector,xyz,elem,resid,canonical_roles(role,task),task,
                                   meta["reference"],meta["names"],model.capacity).cpu().numpy()
            for row,ids in zip(part,index,strict=True):
                record = measure_case(row,ids,rng)
                metrics.append(record)
                stream.write(json.dumps(record,allow_nan=False)+"\n")
    return metrics


def aggregate(records):
    summary = {}
    for task in (1,6):
        rows = [r for r in records if r["task"]==task]
        domains = sorted({r["protein"] for r in rows})
        group = {s:[r for r in rows if r["protein"]==s] for s in domains}
        avg = lambda get: float(np.mean([np.mean([get(r) for r in rs]) for rs in group.values()]))
        graphs = {}
        for k in ("static_reference","registered_label_graph"):
            def rate(row,field):
                r = row["graphs"][k]
                return r[field]/max(1,r["edges"])

            eligible = [r["graphs"][k] for r in rows if r["graphs"][k]["exact_visible"]]
            graphs[k] = dict(average_edges=avg(lambda r:r["graphs"][k]["edges"]),
                visible_edges=avg(lambda r:r["graphs"][k]["exact_visible"]),
                exact_coverage=avg(lambda r:rate(r,"exact_visible")),
                residue_coverage=avg(lambda r:rate(r,"both_residues_visible")),
                any_exact_edge=avg(lambda r:r["graphs"][k]["exact_visible"]>0),
                history_mae_with_a_visible_edge=float(np.mean([r["history_mae"] for r in eligible])) if eligible else None,
                future_mae_with_a_visible_edge=float(np.mean([r["future_mae"] for r in eligible])) if eligible else None)
        controls = [row["static_edge_control"] for row in rows if row["static_edge_control"] is not None]
        control_summary = {k:float(np.mean([r[k] for r in controls])) for k in ("edges","history_mae","future_mae")}
        control_summary["eligible_windows"] = len(controls)
        summary[task]=dict(windows=len(rows),domains=len(domains),average_ca=avg(lambda r:r["exact_ca"]),
            average_total_ca=avg(lambda r:r["all_ca"]),average_distinct_residues=avg(lambda r:r["distinct_residues"]),
            average_distinct_atoms=avg(lambda r:r["distinct_atoms"]),graphs=graphs,static_edge_control=control_summary)
    return summary


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    registry=json.loads(REGISTRY.read_text())
    selected=[r for r in ex.cases(read_development(registry)) if r[1].task in (1,6)]
    static_metadata(selected)
    RESULT.mkdir(parents=True,exist_ok=True)
    results={}
    for seed in (26112631,26112632):
        raw=RESULT/f"contact_coverage_{seed}.jsonl.gz"
        records=audit_seed(selected,seed,"cuda:0",raw)
        results[seed]=dict(rows=len(records),sha256=ex.sha(raw),metrics=aggregate(records))
        print(seed,results[seed]["metrics"],flush=True)
    ex.save(RESULT/"contact_coverage.json",dict(scope="48-domain development diagnostic",
        source="a128_z32",development_registry_sha256=ex.sha(REGISTRY),
        predictions=False,results=results,seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
