"""Train five canonical-fold physical transition models with an audited held-out access denial."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import numpy as np

from prism.v2.relational_dynamics import KINDS, MODEL_STRIDE_NS, PARAMETERS, generate_paths, load_model
from scripts import v2_train_relational_dynamics as parent

DEST = parent.DEST/"folds"
SEED = parent.SEEDS[0]


def partition(cases, folds, fold):
    if (len(cases)!=30 or len({r["system"] for r in cases})!=30 or {r["cluster"] for r in cases}!=set(folds)
            or Counter(folds.values())!={i:6 for i in range(5)} or fold not in range(5)):
        raise ValueError("unexpected R1 canonical fold registration")
    return ([r for r in cases if folds[r["cluster"]]!=fold], [r for r in cases if folds[r["cluster"]]==fold])


class TrainingOnly:
    def __init__(self, arrays, allowed):
        self.arrays = arrays
        self.systems = {r["system"] for r in allowed}
        self.opened = []

    def __getitem__(self, system):
        if system not in self.systems:
            raise ValueError("attempt to access a withheld R1 trajectory")
        self.opened.append(system)
        return self.arrays[system]


def parents():
    paths=(parent.PROTOCOL, parent.DEST/"config.json", parent.DEST/"training_sources.json",
           Path(parent.__file__),Path(__file__),Path("prism/v2/relational_dynamics.py"))
    return {str(p):parent.digest(p) for p in paths}


def freeze():
    cfg = parent.read(parent.DEST/"config.json")
    folds = parent.read(parent.PROTOCOL)["training_cluster_folds"]
    source = parent.read(parent.DEST/"training_sources.json")
    protocols = {}
    for fold in range(5):
        allowed,held=partition(source["cases"],folds,fold)
        protocols[str(fold)]=dict(fit=sorted(r["cluster"] for r in allowed),
                                  held=sorted(r["cluster"] for r in held))
    if {r["cluster"]:r["fold"] for r in cfg["cases"]} != folds:
        raise ValueError("physical parent R1 sources disagree with source fold register")
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError(DEST/"config.json")
    parent.save(DEST/"config.json",dict(schema=parent.SCHEMA,training_seed=SEED,parents=parents(),
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        folds=protocols,folds_by_cluster=folds,fit_recipe="original fixed R1 estimator, equal mass per source then family and mapping window; restart fixed seed in each ordered 24-cluster training roster",
        payload_access="reject a lookup outside the 24 permitted sources before retrieving its physical trace. Auxiliary pool and static reference are local to each source. No pooled parent fit or normalizations.",
        negative_control="repeat fold 0 after removing all withheld blocks from the archive and inserting synthetic NaNs in their place; compare window-list digest and every parameter and verify 24 actual accesses",
        held_replay="read one held source per fold only after five checkpoint files have been written; replay on its licensed native prefix and compare to its independently archived physical traces. Held outcomes do not enter fitting or this check."))


def fit_fold(allowed,arrays):
    view=TrainingOnly(arrays,allowed)
    dataset,ids,sizes=parent.training_examples(allowed,view,SEED)
    model,stat=parent.fit_parameters(*dataset)
    if set(view.opened)!=view.systems or len(view.opened)!=len(view.systems):
        raise ValueError("unexpected fitting trajectory access pattern")
    identity=json.dumps(ids,separators=(",",":"),allow_nan=False).encode()
    return model,stat,sizes,identity,view.opened


def train(cfg):
    manifest=parent.read(parent.DEST/"training_sources.json")
    data=parent.DEST/"r1_traces.npz"
    if parent.digest(data)!=manifest["data_sha256"]:
        raise ValueError("changed physical input archive")
    with np.load(data) as arrays:
        for fold in range(5):
            out=DEST/f"fold_{fold}.json"
            if out.exists():
                raise FileExistsError(out)
            tick=perf_counter()
            allowed,held=partition(manifest["cases"],cfg["folds_by_cluster"],fold)
            model,stat,sizes,ids,opened=fit_fold(allowed,arrays)
            elapsed=perf_counter()-tick
            raw=DEST/f"windows_fold_{fold}.json.gz"
            with gzip.GzipFile(str(raw),"wb",mtime=0) as stream:
                stream.write(ids)
            parent.save(out,dict(schema=parent.SCHEMA,kinds=KINDS,stride_ns=MODEL_STRIDE_NS,train_seed=SEED,fold=fold,
                config_sha256=parent.digest(DEST/"config.json"),fit_clusters=sorted(c["cluster"] for c in allowed),
                held_clusters=sorted(c["cluster"] for c in held),actual_opened=opened,windows_sha256=parent.digest(raw),
                uncompressed_window_ids_sha256=sha256(ids).hexdigest(),mapping_windows_by_K=sizes,
                parameters={k:getattr(model,k).tolist() for k in PARAMETERS},fit=stat,seconds=elapsed))
            print("checkpoint",out,stat["n_rows"],flush=True)


def audit(cfg):
    import mdtraj as md
    import tomllib
    from dataclasses import replace
    from prism.v2 import atlas
    from prism.v2.operators import execute
    from prism.v2.taskspec import parse_task

    outputs = [DEST/f"fold_{i}.json" for i in range(5)]
    hashes = {p.name:parent.digest(p) for p in outputs}
    cases=parent.read(parent.DEST/"training_sources.json")["cases"]
    sources=parent.read(parent.DEST/"config.json")["cases"]
    indices={r["system"]:r for r in sources}
    root=Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    tick=perf_counter()
    with np.load(parent.DEST/"r1_traces.npz") as arrays:
        allowed,held=partition(cases,cfg["folds_by_cluster"],0)
        poisoned={r["system"]:arrays[r["system"]] for r in allowed}
        poisoned.update({r["system"]:np.array([[np.nan]]) for r in held})
        model,_,_,ids,opened=fit_fold(allowed,poisoned)
        saved=load_model(outputs[0])
        max_error=max(float(np.max(np.abs(getattr(model,k)-getattr(saved,k)))) for k in PARAMETERS)
        match=parent.read(outputs[0])["uncompressed_window_ids_sha256"]==sha256(ids).hexdigest()
        if max_error>1e-12 or not match:
            raise ValueError("withheld poison affected fitted transition or selected training windows")
        records=[]
        for fold,path in enumerate(outputs):
            _,held=partition(cases,cfg["folds_by_cluster"],fold)
            c=held[0]
            original=indices[c["system"]]
            rep,stride=parent.base.geometry(root,original)
            frames=np.arange(18,21)
            observed=atlas.build_structure(rep,frames*stride)
            static=replace(observed,xyz_nm=md.load_pdb(str(root/original["pdb"])).xyz.astype(float))
            # This native audit only opens an allowed three-frame prefix for a fixed query.
            task=parse_task(original["queries"][0]["task"])
            row=next(r for r in c["queries"] if r["id"]==task.id)
            var=c["variables"][row["target"]]
            native=execute(task.observable,observed)
            ref=float(execute(task.observable,static)[0])
            derived=arrays[c["system"]][row["target"],frames]
            m=load_model(path)
            z=np.random.default_rng(245).normal(size=(1,16,50,1))
            raw=generate_paths(m,[var["kind"]],[native],[ref],innovations=z)
            old=generate_paths(m,[var["kind"]],[derived],[var["reference"]],innovations=z)
            if ref!=var["reference"] or not np.array_equal(raw,old):
                raise ValueError("held-out native prefix replay changed")
            records.append(dict(fold=fold,held_cluster=c["cluster"],system=c["system"],query=task.id,
                frames=frames.tolist(),history=3,paths=list(raw.shape),sha256=sha256(raw.tobytes()).hexdigest()))
    parent.save(DEST/"audit.json",dict(seconds=perf_counter()-tick,hashes=hashes,withheld_nan_control=dict(
        fold=0,poisoned_sources=6,opened_during_fit=opened,exact_window_ids=match,max_abs_parameter_error=max_error),
        held_native_prefix_replay=records,failures=[]))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","train","audit"))
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze()
        return
    cfg=parent.read(DEST/"config.json")
    if parents()!=cfg["parents"]:
        raise ValueError("fold training parent lineage changed")
    try:
        (train if args.stage=="train" else audit)(cfg)
    except Exception:
        parent.save(DEST/f"{args.stage}.failure.json",dict(stage=args.stage,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
