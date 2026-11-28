"""Calibrate two shared transition parameters on native R1 5 ns free physical paths."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import mdtraj as md
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2 import atlas
from prism.v2.labels import in_state
from prism.v2.operators import angle,atom,distance,execute
from prism.v2.query_projector import project_query
from prism.v2.relational_dynamics import (KINDS,MODEL_STRIDE_NS,OWN,PARAMETERS,
    RelationalDynamics,generate_paths,load_model)
from prism.v2.taskspec import parse_task
from scripts import v2_train_relational_dynamics as one
from scripts import v2_benchmark_atlas_rotamer as rot

DEST=one.DEST.parent/"atlas_relational_multistep_v2"
SIGMAS=(1.,.7,1.3)
MESSAGES=(1.,0.,2.)
GRID=tuple((s,m) for s in SIGMAS for m in MESSAGES)
FAMILIES=one.FAMILIES
LAYOUTS=("single","mixed")
SEEDS=one.SEEDS
N_WINDOWS=12
N_DRAWS=16
SAMPLER=20270117
SCHEMA="prism-relational-free-path-calibration-v2"


def adjust(model,sigma,message):
    if sigma<=0 or message<0:
        raise ValueError("invalid noise or message multiplier")
    a,b,c,d=(np.array(getattr(model,name)) for name in PARAMETERS)
    for arr in (a,b,c,d):
        arr[...,OWN:]*=message
    c[0]+=2*np.log(sigma)
    return RelationalDynamics(a,b,c,d)


def path_loss(kind,paths,truth,reference):
    draws=paths.shape[1]
    if kind=="torsion":
        a=.5*np.sort(paths,axis=1)
        s,c=np.sin(a),np.cos(a)
        spread=(s*np.cumsum(c,axis=1)-c*np.cumsum(s,axis=1)).sum(axis=1)*(2./draws**2)
        return (2*np.abs(np.sin((paths-truth[:,None])/2)).mean(axis=1)-spread).mean(axis=-1)
    weights=(2*np.arange(draws)-draws+1)/draws**2
    mean_abs=np.abs(paths-truth[:,None]).mean(axis=1)
    spread=np.einsum("s,bst->bt",weights,np.sort(paths,axis=1))
    scale=np.asarray(reference) if kind in ("distance","gyration") else np.pi if kind=="angle" else 1.
    return (mean_abs-spread).mean(axis=-1)/scale


def event_loss(family,paths,truth,directions,thresholds,dwells,basins):
    compare=np.concatenate((paths,truth[:,None]),axis=1)
    if family=="T03":
        labels=rot.core(compare)
        state=(labels[:,:,:-1]>=0)&(labels[:,:,:-1]==labels[:,:,1:])&(labels[:,:,:-1]!=np.asarray(basins)[:,None,None])
    else:
        cut=np.asarray(thresholds)[:,None,None]
        above=np.asarray(directions)[:,None,None]=="above"
        # Match labels.in_state strict threshold semantics for the original direction.
        if not all(k in {"above","below"} for k in directions):
            raise ValueError("unregistered direction")
        state=np.where(above,compare>cut,compare<cut)
        if len(set(dwells))!=1:
            raise ValueError("event scoring needs a common native dwell")
        state=sliding_window_view(state,dwells[0],axis=-1).all(axis=-1)
    hits=np.logical_or.accumulate(state,axis=-1)
    err=(hits[:,:-1].mean(axis=1)-hits[:,-1])**2
    return err[:,-1] if family=="T04" else err.mean(axis=-1)


def fixed_nodes(task,reference):
    """Bind a local C-alpha angle and an end-to-end C-alpha distance with disjoint support."""
    bound=project_query(task,reference)
    target=set(bound.atom_indices)
    chains=reference.chain_id
    ca=np.flatnonzero(reference.atom_name=="CA")
    eligible=[c for c in sorted(set(chains[ca])) if (chains[ca]==c).sum()>=6]
    if not eligible:
        raise ValueError("fixed mixed control needs six C-alpha residues on a target chain")
    chain=max(eligible,key=lambda c:sum(chains[i]==c for i in target))
    ordered=ca[chains[ca]==chain]
    target_res={reference.residue_index[i] for i in target if chains[i]==chain}
    anchor=[j for j,i in enumerate(ordered) if reference.residue_index[i] in target_res]
    if not anchor:
        raise ValueError("target has no C-alpha representation")
    j=int(np.clip(int(np.median(anchor)),1,len(ordered)-2))
    triple=tuple(int(i) for i in ordered[j-1:j+2])
    remaining=[int(i) for i in ordered if i not in triple]
    ends=(remaining[0],remaining[-1])
    if task.observable.op=="distance" and target==set(ends):
        ends=(remaining[0],remaining[-2])
    def point(i):
        return atom(chain=str(chain),resseq=int(reference.residue_index[i]),name="CA")
    return (angle(*(point(i) for i in triple)),distance(*(point(i) for i in ends),quantize=-1)),(triple,ends)


def lengths(family,layout):
    if layout=="single":
        return (3 if family in ("T02","T03") else 4,)
    return (2,1,1)


def sources():
    paths=(Path(__file__),one.DEST/"config.json",one.DEST/"training_sources.json",one.PROTOCOL,
           Path("prism/v2/relational_dynamics.py"),Path("prism/v2/operators.py"),Path("prism/v2/labels.py"),
           Path("scripts/v2_benchmark_atlas_rotamer.py"),*(one.DEST/f"seed_{s}.json" for s in SEEDS))
    return {str(p):one.digest(p) for p in paths}


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError(DEST/"config.json")
    one.save(DEST/"config.json",dict(schema=SCHEMA,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        sources=sources(),seeds=SEEDS,grid=GRID,draws=N_DRAWS,windows_per_source_family=N_WINDOWS,
        data="same canonical 30 R1 sources and four native physical families as one-step initialization. Candidate origins hop five with H21 and all 50 future physical frames. Prefer unique eligible windows; when fewer than 12 exist retain all such windows and fill from unique ineligible origins for path loss only. Event scores always respect per-window original risk.",
        layouts="pure target H3 torsions and H4 lengths; mixed H2 target + H1 local CA bend + H1 endpoint span, disjoint auxiliary support, targeted sequence-median CA triplet and extreme remaining CA pair; identical across all checkpoints",
        dynamics="each seed starts at its own one-step fit; sigma multiplies all innovation SDs, message scales only incoming relational terms in drift and log variance. Simultaneous noise and history recurrences identical.",
        train="finite parameter likelihood-free calibration on model-generated 50-step paths. One deterministic grid, no further updates, no validation or confirmation used. Basins/thresholds/dwells/primary scores unchanged. Common Gaussian samples per window, layout shares target stream.",
        loss="first equal weight across windows within a cluster, then clusters, layouts and families. Within family, primary proper event loss and physical proper path loss each count one half, T02 only path. Scale each stratum by corresponding initial one-step R1 mean, with 1e-6 floor. Physical loss averages variables incl target, all 50 times; C-alpha length CRPS/static reference, angle CRPS/pi, torsion chord energy, contact dimensionless CRPS.",
        controls="retain fixed baseline (1,1), best sigma-only with message fixed, best message-only with sigma fixed, and best full grid. Ties in preregistered grid order.",
        dev="frozen 962 common T02/T04/T11 origins, old native steps and draws/seeds; two physically identical representations for each checkpoint. Report target score, cluster-paired uncertainty, costs and native replay. All confirmation sealed."))


def sample_slots(rng, entries, count):
    eligible=[item for item in entries if item[1]]
    other=[item for item in entries if not item[1]]
    take=min(count,len(eligible))
    return ([eligible[i] for i in rng.choice(len(eligible),take,replace=False)]
            +[other[i] for i in rng.choice(len(other),count-take,replace=False)])


def r1_data(job):
    root,case,protocol=job
    if case["replica"]!=1 or case["track"]!="train":
        raise ValueError("only canonical training R1 trajectories")
    rep,stride=one.base.geometry(root,case)
    obs=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
    static=replace(obs,xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    tasks=[(f,task) for f,_,task,_ in one.base.descriptors(case,protocol,np.count_nonzero(static.atom_name=="CA"))]
    tasks.extend(("T03",parse_task(one.sidechain_dsl(q))) for q in case["sidechains"])
    iorig=np.arange(20,obs.n_frames-50,5)
    rng=np.random.default_rng(int.from_bytes(sha256(f"{SAMPLER}:{case['system']}".encode()).digest()[:8],"little"))
    nodes={}
    def trace(node):
        if node not in nodes:
            nodes[node]=(execute(node,obs),float(execute(node,static)[0]))
        return nodes[node]
    all_rows=defaultdict(list)
    for f,t in tasks:
        arr,ref=trace(t.observable)
        for origin in iorig:
            b=-1
            if f=="T03":
                b=rot.initial_basin(arr[origin-1:origin+1])
                risk=b is not None
            elif f in ("T04","T11"):
                risk=not in_state(np.asarray([arr[origin]]),t.prediction.threshold,t.prediction.direction)[0]
            else:
                risk=True
            item=(t,int(origin),(-1 if b is None else int(b)))
            all_rows[f].append((item,risk))
    rows,physical=[],[]
    programs={}
    for f in FAMILIES:
        for (t,origin,b),risk in sample_slots(rng,all_rows[f],N_WINDOWS):
            if t.hash not in programs:
                aux,support=fixed_nodes(t,static)
                programs[t.hash]=(t.observable,*aux),support
            ns,support=programs[t.hash]
            values,refs=zip(*(trace(n) for n in ns),strict=True)
            physical.append(np.stack([x[origin-20:origin+51] for x in values],axis=-1))
            rows.append(dict(system=case["system"],cluster=case["cluster"],family=f,query=t.id,origin=origin,
                kinds=[n.op for n in ns],references=refs,aux_atoms=support,threshold=t.prediction.threshold,
                direction=t.prediction.direction,dwell=t.dwell_frames,basin=b,at_risk=bool(risk)))
    return rows,np.stack(physical)


def prepare():
    tick=perf_counter()
    root=Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    cfg=one.read(one.DEST/"config.json")
    protocol=one.read(one.PROTOCOL)["t11_protocol"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        out=list(pool.map(r1_data,[(root,c,protocol) for c in cfg["cases"]]))
    rows=[r for s,_ in out for r in s]
    if len(rows)!=30*4*N_WINDOWS:
        raise ValueError("missing calibration data")
    np.savez_compressed(DEST/"r1_windows.npz",physical=np.concatenate([x for _,x in out]))
    one.save(DEST/"r1_windows.json",dict(rows=rows,elapsed_s=perf_counter()-tick,
        data_sha256=one.digest(DEST/"r1_windows.npz"),config_sha256=one.digest(DEST/"config.json")))


def train(seed):
    tick=perf_counter()
    cfg=one.read(DEST/"r1_windows.json")
    if cfg["data_sha256"]!=one.digest(DEST/"r1_windows.npz"):
        raise ValueError("changed R1 data")
    with np.load(DEST/"r1_windows.npz") as archive:
        data=archive["physical"]
    rows=cfg["rows"]
    anchor=load_model(one.DEST/f"seed_{seed}.json")
    losses=np.full((len(GRID),2,len(rows),2),np.nan)
    gen_s=0.
    for f in FAMILIES:
        family=[i for i,r in enumerate(rows) if r["family"]==f]
        for start in range(0,len(family),48):
            ix=np.array(family[start:start+48])
            r=[rows[i] for i in ix]
            norms=np.asarray([a["references"] for a in r])
            z=np.stack([np.random.default_rng(np.random.SeedSequence([SAMPLER,seed,int(i)])).normal(size=(N_DRAWS,50,3)) for i in ix])
            for l,layout in enumerate(LAYOUTS):
                h=lengths(f,layout)
                kinds=r[0]["kinds"][:len(h)]
                histories=[data[ix,21-v:21,j] for j,v in enumerate(h)]
                for g,(sigma,msg) in enumerate(GRID):
                    mark=perf_counter()
                    path=generate_paths(adjust(anchor,sigma,msg),kinds,histories,list(norms.T[:len(h)]),innovations=z[...,:len(h)])
                    gen_s+=perf_counter()-mark
                    losses[g,l,ix,0]=np.mean([path_loss(kind,path[...,j],data[ix,21:,j],norms[:,j]) for j,kind in enumerate(kinds)],axis=0)
                    if f!="T02":
                        event=event_loss(f,path[...,0],data[ix,21:,0],[u["direction"] for u in r],
                            [u["threshold"] for u in r],[u["dwell"] for u in r],[u["basin"] for u in r])
                        losses[g,l,ix,1]=np.where([u["at_risk"] for u in r],event,np.nan)
    grouped=[]
    for f in FAMILIES:
        members=[i for i,r in enumerate(rows) if r["family"]==f]
        for l,layout in enumerate(LAYOUTS):
            for term in range(1 if f=="T02" else 2):
                cmeans=[]
                for cluster in sorted({rows[i]["cluster"] for i in members}):
                    idx=[i for i in members if rows[i]["cluster"]==cluster and np.isfinite(losses[0,l,i,term])]
                    if idx:
                        cmeans.append(losses[:,l,idx,term].mean(axis=1))
                if not cmeans:
                    raise ValueError("registered calibration objective has no qualifying cluster")
                vals=np.mean(cmeans,axis=0)
                grouped.append(dict(family=f,layout=layout,term=("path","event")[term],clusters=len(cmeans),scores=vals.tolist()))
    objectives=np.mean([np.mean([np.array(v["scores"])/max(v["scores"][0],1e-6) for v in grouped if v["family"]==f],axis=0)
        for f in FAMILIES],axis=0)
    choices={a:int(min(opts,key=lambda i:objectives[i])) for a,opts in {
        "one":[0],"noise":[i for i,(s,m) in enumerate(GRID) if m==1.],
        "message":[i for i,(s,m) in enumerate(GRID) if s==1.],"multi":list(range(len(GRID)))}.items()}
    np.savez_compressed(DEST/f"train_losses_{seed}.npz",losses=losses)
    for arm,idx in choices.items():
        sigma,msg=GRID[idx]
        model=adjust(anchor,sigma,msg)
        target=DEST/(f"seed_{seed}.json" if arm=="multi" else f"{arm}_{seed}.json")
        one.save(target,dict(schema=one.SCHEMA,kinds=KINDS,stride_ns=MODEL_STRIDE_NS,train_seed=seed,sigma=sigma,message=msg,
            arm=arm,config_sha256=one.digest(DEST/"config.json"),parent_sha256=one.digest(one.DEST/f"seed_{seed}.json"),
            parameters={n:getattr(model,n).tolist() for n in PARAMETERS}))
    one.save(DEST/f"train_{seed}.json",dict(seed=seed,objectives=objectives.tolist(),choices=choices,grid=GRID,
        terms=grouped,gen_s=gen_s,total_s=perf_counter()-tick,loss_sha256=one.digest(DEST/f"train_losses_{seed}.npz"),
        paths_per_candidate=len(rows)*len(LAYOUTS)*N_DRAWS,physical_step_ns=.1,steps=50,failures=[]))
    print("calibrated",seed,choices,objectives.round(4).tolist(),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","prepare","train"))
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze()
        return
    if one.read(DEST/"config.json")["sources"]!=sources():
        raise ValueError("multistep source changed after registration")
    try:
        if a.stage=="prepare":
            prepare()
        elif a.seed is None:
            with ProcessPoolExecutor(3) as pool:
                list(pool.map(train,SEEDS))
        else:
            train(a.seed)
    except Exception:
        one.save(DEST/f"{a.stage}.failure.json",dict(stage=a.stage,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
