"""Train an empirical VAMP-2 surrogate on R1 only and score it on the open-projector deployment cohort."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from scripts import v2_evaluate_deployed_prism as ev
from scripts import v2_evaluate_open_relational as open_eval
from scripts import v2_train_open_relational_projector as training
from scripts import v2_train_progressive_projector as critic
from scripts import v2_benchmark_atlas_multitask as joint
from prism.v2.operators import execute

DEST=ev.BASE/"atlas_native_kinetic_projector_v1"
ORIGINAL=training.OUT
CACHE=Path("/tmp/prism_native_kinetic_projector_v1")
MASK=(3,4,16,17,25,41,49)
LAG=5


def freeze():
    paths=[ORIGINAL/"config.json",ORIGINAL/"fit.json",open_eval.DEST/"config.json",ev.DEST/"queries.json.gz",
           Path("prism/v2/progressive_projector.py"),Path(__file__)]
    ev._write(DEST/"config.json",dict(schema="R1-empirical-kinetic-open-projector-v1",parents={str(p):ev.digest(p) for p in paths},
        objective="Empirical rank-one VAMP-2 on the current physical mapping. Circular targets use sin/cos, linear coordinates retain physical values. Standardize dimensions on the fit segment, ridge relative to covariance (1e-6). Learn canonical directions on one contiguous half of an R1 trajectory, score the squared correlation on the independently held other half, then reverse. Separately construct lagged pairs within each real 100-ps trace and half, fixed lag=5 steps (0.5ns).",
        candidates="Identical bounded graph-derived first/second auxiliary candidates and program supports as the closed R1 open projective benchmark. Forecast history and W caps identical. Score spatial slow modes without delay embedding. No downstream event or prediction loss enters the kinetic fit.",
        transfer="Use physical features on the observed prefix for the same grouped-fold gain critic; zero task direction, horizon, dwell and threshold-dependent margins. A declared physical target is still supplied. Learn thresholds by five R1 cluster held-out kinetic scores. No fit on development.",
        benchmark="Identical 962 common origins at T02/T04/T11 plus 28 extra protein-regions. Use fixed final multistep kernel, three training and three sampling seeds, equal W/caps and all frozen metrics. Compare R1 kinetic policy against deployed R1 task-utility policy, fixed target and same-H historical VAR. Triplet comparisons and exact realized H/actual storage fractions. Native prefixes only until all predicted paths sealed.",
        original_method="Published native harmonic model trace score is reproduced independently in vamp_author_v1. This experiment is an empirical VAMP-2 PRISM adaptation, including a transferable R1 regression critic for unseen proteins; the author Gaussian model and its trace objective are separate."))


def kinetic_value(features):
    features=np.asarray(features,dtype=float)
    halves=np.array_split(features,2)
    scored=[]
    for a,b in (halves,halves[::-1]):
        z=a.std(axis=0)
        z=np.where(z>1e-12,z,1.)
        x,y=a[:-LAG]/z,a[LAG:]/z
        x=x-x.mean(0); y=y-y.mean(0)
        def whitener(v):
            c=v.T@v/len(v)
            val,vec=np.linalg.eigh(c)
            regular=1e-6*max(1.,float(np.trace(c)/len(c)))
            return (vec/np.sqrt(np.maximum(val,0.)+regular))@vec.T
        px,py=whitener(x),whitener(y)
        u,_,v=np.linalg.svd(px@(x.T@y/len(x))@py,full_matrices=False)
        vx,vy=(b[:-LAG]/z)@(px@u[:,0]),(b[LAG:]/z)@(py@v[0])
        vx-=vx.mean();vy-=vy.mean()
        denom=np.linalg.norm(vx)*np.linalg.norm(vy)
        scored.append(float((vx@vy/denom)**2) if denom>1e-12 else 0.)
    return float(np.mean(scored))


def train_case(source):
    cfg=ev.json_file(ORIGINAL/"config.json")
    _,case,_,_,_=source
    if case["track"]!="train" or case["replica"]!=1 or case["cluster"] not in cfg["training_cluster_folds"]:
        raise ValueError("kinetic learning requires only the 30 registered R1 clusters")
    started=perf_counter()
    filename=case["system"]+".json.gz"
    # Read observed features only. Never copy task utility labels, task forecasts, or path scores into this fit.
    original=training.second.read_gzip(ORIGINAL/"jobs"/filename)["rows"]
    known={training.controls._window_key(r["identity"]):r for r in original}
    shared,native=training.base.projected_case(source)
    ref=shared.projected.reference
    out=[]
    for q in joint.batches(shared):
        start=q.starts[0]
        prefix=replace(native,xyz_nm=native.xyz_nm[start-20:start+1])
        rules,library,_=training.graph(q,ref,prefix)
        values={k:execute(c.node,native)[:,None] for k,c in library.items()}
        x=q.target
        if len(x)!=native.n_frames:raise ValueError("kinetic trace length differs from registered native point")
        values["target"]=np.stack([np.sin(x),np.cos(x)],axis=1) if q.family=="T02" else x[:,None]
        utility={name:kinetic_value(np.column_stack([values["target"],*(values[training.node_id(c)] for c in aux)]))
                 for name,aux in rules.items()}
        for ident in training.spacetime.batch_ids(shared.projected,q):
            row=known[training.controls._window_key(ident)]
            fs=[]
            for feature in row["features"]:
                a={k:feature[k] for k in ("stage","source","destination","signature")}
                x=np.array(feature["features"])
                x[list(MASK)]=0.
                a.update(features=x.tolist(),gain=utility[a["destination"]]-utility[a["source"]])
                fs.append(a)
            if set(utility)!={"target",*(v["destination"] for v in fs)}:
                raise ValueError("kinetic and task-utility action banks differ")
            out.append(dict(identity=ident,fold=cfg["training_cluster_folds"][case["cluster"]],features=fs,loss={k:1.-v for k,v in utility.items()}))
    if len(out)!=len(known):raise ValueError("incomplete same-R1 training features")
    ev.packed_write(DEST/"r1"/filename,dict(system=case["system"],cluster=case["cluster"],rows=out,elapsed_s=perf_counter()-started))
    return len(out)


def train(workers):
    tick=perf_counter()
    sources=critic.training_sources(ev.json_file(ORIGINAL/"config.json"))
    (DEST/"r1").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:counts=list(pool.map(train_case,sources))
    inputfiles=sorted((DEST/"r1").glob("*.json.gz"))
    rows=[r for f in inputfiles for r in ev.rows_file(f)["rows"]]
    if sum(counts)!=len(rows) or len(rows)!=687 or len(inputfiles)!=30:raise ValueError("training denominator changed")
    scales={f:1. for f in ev.CAPS}
    policy,grid=critic.fit_policy(rows,scales)
    for m in policy["models"].values():
        if np.max(np.abs(np.array(m["coef"])[list(MASK)]))>1e-12:raise ValueError("task-semantic columns leaked into fitted kinetic policy")
    ev._write(DEST/"fit.json",dict(config_sha256=ev.digest(DEST/"config.json"),policy=training.versioned(policy),grid=grid,
        train_counts=counts,transfer_critic_clusters=len({r["identity"]["cluster"] for r in rows}),variables_are_physical=True,
        folds=sorted({r["fold"] for r in rows}),elapsed_s=perf_counter()-tick,input_sha256={p.name:ev.digest(p) for p in inputfiles}))


def setup():
    open_eval.DEST=DEST
    open_eval.FIT=DEST
    open_eval.CACHE=CACHE
    open_eval.POLICIES={"kinetic":"policy"}


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["freeze","train","prepare","forecast"])
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    if args.stage=="freeze":freeze()
    elif args.stage=="train":train(args.workers)
    else:
        setup()
        if args.stage=="prepare":open_eval.prepare(args.workers)
        else:open_eval.predict_kernel("multi",args.workers)
