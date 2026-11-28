"""Register static side-chain targets and evaluate rotamer first passage on independent ATLAS paths."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import mdtraj as md
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism import data
from prism.v2 import atlas, dynamics
from prism.v2.operators import execute, parse_node
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage


CENTERS = np.deg2rad([-60.,60.,180.])
WIDTH, STEPS = 21, 50
SEEDS = controls.SEEDS
BINS = 72
LAGS = np.arange(1, STEPS)
ARMS = ("persistence","climatology","var21","angular_markov","angular_duration","direct_hgb")


def core(angles):
    angles=np.asarray(angles,dtype=float)
    if not np.isfinite(angles).all():
        raise ValueError("rotamer paths must contain finite radians")
    delta=np.abs((angles[...,None]-CENTERS+np.pi)%(2*np.pi)-np.pi)
    return np.where(delta.min(axis=-1)<=np.pi/4+1e-12,delta.argmin(axis=-1),-1)


def initial_basin(history):
    last=core(np.asarray(history)[-2:])
    return int(last[0]) if len(last)==2 and last[0]>=0 and last[0]==last[1] else None


def onsets(paths, basin):
    states=core(paths)
    new=(states[...,:-1]!=basin)&(states[...,:-1]>=0)&(states[...,:-1]==states[...,1:])
    return np.logical_or.accumulate(new,axis=-1)


def angle_bins(angles):
    return np.floor((angles+np.pi)%(2*np.pi)/(2*np.pi)*BINS).astype(int)%BINS


def dwell_ages(states):
    ages=np.ones_like(states,dtype=int)
    for t in range(1,states.shape[-1]):
        ages[...,t]=np.where(states[...,t]==states[...,t-1], np.minimum(8,ages[...,t-1]+1), 1)
    return ages


def bucket(age):
    return np.searchsorted([2,4,8],age,side="right")


def features(prefix):
    x=np.asarray(prefix,dtype=float)
    states=core(x)
    return np.column_stack((np.sin(x[:,-1]),np.cos(x[:,-1]),np.sin(x).mean(axis=1),np.cos(x).mean(axis=1),
               np.sin(x[:,-5:]).mean(axis=1),np.cos(x[:,-5:]).mean(axis=1),
               np.mean(2*np.abs(np.sin(np.diff(x,axis=1)/2)),axis=1),dwell_ages(states)[:,-1],
               *((states==k).mean(axis=1) for k in (-1,0,1,2))))


def time_features(x):
    return np.column_stack((np.repeat(x,len(LAGS),axis=0),np.tile(LAGS/len(LAGS),len(x))))


def native_queries(root, case):
    ref=md.load_pdb(str(root/case["pdb"]))
    if coverage._digest(root/case["pdb"])!=case["pdb_sha256"]:
        raise ValueError("changed frozen source PDB")
    quartets,_=md.compute_chi1(ref,periodic=False)
    # Only topology and the atom order returned by MDTraj take part in selection.
    eligible=[]
    for ids in quartets:
        atoms=[ref.top.atom(int(i)) for i in ids]
        r=atoms[0].residue
        if all(a.residue==r and sum(t.name==a.name for t in r.atoms)==1 for a in atoms):
            eligible.append((r.index,atoms))
    queries=[]
    for i in sorted({len(eligible)//3,2*len(eligible)//3} if eligible else set()):
        residue,atoms=eligible[i]
        node=dict(op="torsion",**{token:coverage._center(atom.residue,atom.name) for token,atom in zip("abcd",atoms,strict=True)})
        queries.append(dict(id=f"T03_chi1_{residue}",residue=residue,residue_name=atoms[0].residue.name,
                            atom_indices=[a.index for a in atoms],atom_names=[a.name for a in atoms],observable=node))
    return queries


def freeze(root):
    local=controls.FROZEN_CONFIG
    r3=Path("results/benchmark/projector_atlas_r3_v1.config.json")
    cases=json.loads(local.read_bytes())["cases"]+json.loads(r3.read_bytes())["cases"]
    if coverage._digest(local)!=controls.FROZEN_CONFIG_HASH or len(cases)!=141:
        raise ValueError("T03 needs the frozen full ATLAS development cohort")
    frozen=[]
    for c in cases:
        info={k:v for k,v in c.items() if k!="queries"}
        frozen.append(dict(info,queries=native_queries(root,c)))
    groups=defaultdict(set)
    for c in frozen:
        groups[c["track"]].add(c["cluster"])
    if (len(groups["train"])!=30 or len(groups["validation_protein"])!=51 or
            groups["train"] & groups["validation_protein"] or groups["train"]!=groups["validation_replica"]
            or groups["train"]!=groups["validation_replica_3"]):
        raise ValueError("unexpected canonical cluster split")
    return dict(schema="prism-atlas-T03-chi1-first-passage-v1",cases=frozen,
        parents={str(p):coverage._digest(p) for p in (local,r3,Path("prism/v2/operators.py"))},
        stride_ns=.1,observed_ns=2.,future_ns=5.,width=WIDTH,steps=STEPS,seeds=SEEDS,draws=32,
        target="first entry into a different chi1 rotamer core sustained for two consecutive 0.1 ns samples",
        site_rule="MDTraj chi1 named topology quartets, positions floor(n/3), floor(2n/3), independent of observed events",
        cores_deg=[-60,60,180],core_half_width_deg=45,eligibility="same non-gap core in both final prefix frames",
        score="mean of CDF Brier over onset leads 1..49, terminal Brier secondary",
        fit="30 R1 only; VAR21 sin/cos ridge 0.0001 hop 5; 72 uniform bins, one self-transition pseudocount; "
            "duration counts for 1/2-3/4-7/8+ consecutive samples in current core shrink to Markov with strength 16; "
            "uniform angle emission within each sampled bin",
        direct="HGB on prefix circular summaries, core occupancy, elapsed dwell and lead; 100 steps, 15 leaves, seed 20261224",
        coverage="50 nonoverlapping positive site-windows and 10 positive clusters per development track",
        code_sha256=coverage._digest(Path(__file__)),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())


def read_trace(structure,query):
    measured=execute(parse_node(query["observable"]),structure)
    local=structure.xyz_nm[:,query["atom_indices"]]
    official=md.compute_dihedrals(md.Trajectory(local,topology=None),[[0,1,2,3]],periodic=False)[:,0]
    delta=float(np.max(np.abs(np.angle(np.exp(1j*(measured-official))))))
    if delta>1e-5:
        raise ValueError(f"native chi1 fails geometry cross-check for {query['id']}")
    return measured,delta


def fit(root,cases):
    counts=np.zeros((4,BINS,BINS))
    pairs=[]
    xs,ys=[],[]
    by_basin=defaultdict(list)
    audit=[]
    for case in cases:
        if case["track"]!="train" or case["replica"]!=1:
            raise ValueError("chi1 training requires the frozen R1 split")
        rep,stride=kernel.geometry(root,case)
        traj=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
        origins=list(coverage.window_origins(traj.n_frames,WIDTH,STEPS))
        for q in case["queries"]:
            theta,err=read_trace(traj,q)
            bins=angle_bins(theta)
            ages=bucket(dwell_ages(core(theta)))
            np.add.at(counts,(ages[:-1],bins[:-1],bins[1:]),1)
            v=controls.encode("T02",theta)
            x,y=dynamics.make_windows(v,WIDTH)
            pairs.append((x[::controls.FIT_HOP],y[::controls.FIT_HOP]))
            risk=0
            for o in origins:
                h=theta[o+1-WIDTH:o+1]
                b=initial_basin(h)
                if b is not None:
                    truth=onsets(theta[o+1:o+1+STEPS],b)
                    xs.append(h);ys.append(truth);by_basin[b].append(truth)
                    risk+=1
            audit.append(dict(system=case["system"],cluster=case["cluster"],query=q["id"],frames=len(theta),
                              eligible=risk,max_dihedral_error_rad=err))
    x,y=(np.concatenate(rows) for rows in zip(*pairs,strict=True))
    var=dynamics.TokenDynamics.fit(x,y,ridge=controls.RIDGE)
    marginal=counts.sum(axis=0)+np.eye(BINS)
    marginal/=marginal.sum(axis=-1,keepdims=True)
    conditional=counts+16*marginal[None]
    conditional/=conditional.sum(axis=-1,keepdims=True)
    direct=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False,
                                         l2_regularization=1.,random_state=20261224)
    direct.fit(time_features(features(xs)),np.asarray(ys).ravel())
    state=dict(var=dict(history=WIDTH,ridge=controls.RIDGE,
               **{k:getattr(var,k).tolist() for k in ("mean","scale","coef","noise")}),
               transition_counts=counts.astype(int).tolist(), angular_markov=marginal.tolist(), angular_duration=conditional.tolist(),
               climatology={str(b):np.mean(by_basin[b],axis=0).tolist() for b in range(3)},
               training=audit,var_windows=len(x))
    if set(by_basin)!={0,1,2} or any(not v for v in by_basin.values()):
        raise ValueError("an initial basin lacked training support")
    return state,direct


def angular_paths(prefix,transition,uniform):
    n,steps,_=uniform.shape
    states=core(prefix)
    age=np.full(n,dwell_ages(states)[-1])
    previous=np.full(n,states[-1])
    angle=np.full(n,prefix[-1])
    paths=np.empty((n,steps))
    for t in range(steps):
        index=angle_bins(angle)
        rows=transition[bucket(age),index] if transition.ndim==3 else transition[index]
        chosen=(uniform[:,t,0,None]>rows).sum(axis=1)
        angle=-np.pi+2*np.pi*(chosen+uniform[:,t,1])/BINS
        next_state=core(angle)
        age=np.where(next_state==previous,np.minimum(8,age+1),1)
        previous=next_state
        paths[:,t]=angle
    return paths


def restore(state):
    packed=state["var"]
    var=dynamics.TokenDynamics(WIDTH,*(np.asarray(packed[k]) for k in ("mean","scale","coef","noise")),packed["ridge"])
    transitions={key:np.cumsum(np.asarray(state[key]),axis=-1) for key in ("angular_markov","angular_duration")}
    for matrix in transitions.values():
        matrix[...,-1]=1.
    return var,transitions


def predict(prefix,b,identity,var,kernels,climate,direct):
    if len(prefix)!=WIDTH or initial_basin(prefix)!=b:
        raise ValueError("forecast requires a legal chi1 prefix")
    result=dict(persistence=[np.zeros(len(LAGS)).tolist()],climatology=[climate[str(b)]],
                direct_hgb=[np.maximum.accumulate(direct.predict_proba(time_features(features(prefix[None])))[:,1]).tolist()])
    seed_key=int.from_bytes(sha256(json.dumps(identity).encode()).digest()[:4],"little")
    for seed in SEEDS:
        rng=np.random.default_rng(np.random.SeedSequence([seed,seed_key]))
        noise=rng.normal(size=(1,32,STEPS,2))
        observed=controls.encode("T02",prefix)
        paths=controls.decode("T02",dynamics.generate_batch(var,observed[None],noise)[0])
        draws=rng.uniform(size=(32,STEPS,2))
        forecasts={"var21":paths} | {arm:angular_paths(prefix,transition,draws) for arm,transition in kernels.items()}
        for arm,values in forecasts.items():
            result.setdefault(arm,[]).append(onsets(values,b).mean(axis=0).tolist())
    return result


def packed_write(path,payload):
    with path.open("xb") as out,gzip.GzipFile(fileobj=out,mode="wb",mtime=0) as f:
        f.write(json.dumps(payload,separators=(",",":"),allow_nan=False).encode())


def packed_read(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def predict_cases(root,cases,state,direct):
    var,kernels=restore(state)
    rows=[]
    for case in cases:
        rep,stride=kernel.geometry(root,case)
        frame_count=len(range(0,rep.n_frames,stride))
        for origin in coverage.window_origins(frame_count,WIDTH,STEPS):
            # Materialize exactly 21 initial frames for every query at this origin.
            observed=atlas.build_structure(rep,(np.arange(1-WIDTH,1)+origin)*stride)
            for q in case["queries"]:
                prefix,error=read_trace(observed,q)
                b=initial_basin(prefix)
                row=dict(system=case["system"],cluster=case["cluster"],track=case["track"],replica=case["replica"],
                         origin=origin,query=q["id"],initial_basin=b,prefix=prefix.tolist(),geometry_max_rad=error)
                if b is not None:
                    identity=[case["system"],case["replica"],origin,q["id"]]
                    row["cdf"]=predict(prefix,b,identity,var,kernels,state["climatology"],direct)
                rows.append(row)
    return rows


def score(root,cases,predictions,state,direct):
    indexed={(r["system"],r["replica"],r["origin"],r["query"]):r for r in predictions}
    if len(indexed)!=len(predictions):
        raise ValueError("duplicate rotamer forecasts")
    var,kernels=restore(state)
    rows,replays=[],[]
    replay_counts=Counter()
    for case in cases:
        rep,stride=kernel.geometry(root,case)
        full=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
        for q in case["queries"]:
            theta,error=read_trace(full,q)
            for origin in coverage.window_origins(len(theta),WIDTH,STEPS):
                identity=[case["system"],case["replica"],origin,q["id"]]
                row=indexed.pop(tuple(identity))
                history=theta[origin-WIDTH+1:origin+1]
                if not np.array_equal(history,row["prefix"]) or initial_basin(history)!=row["initial_basin"]:
                    raise ValueError("reference and forecast eligibility disagree")
                b=row["initial_basin"]
                if b is None:
                    if "cdf" in row:
                        raise ValueError("ineligible window has forecast")
                    continue
                future=theta[origin+1:origin+1+STEPS]
                truth=onsets(future,b)
                hits=np.flatnonzero(truth)
                scores={}
                for arm in ARMS:
                    cdf=np.asarray(row["cdf"][arm])
                    if (cdf.shape[1:]!=(49,) or np.any(np.diff(cdf,axis=1)<0) or np.any((cdf<0)|(cdf>1))
                            or not np.isfinite(cdf).all()):
                        raise ValueError("invalid predicted onset CDF")
                    residual=(cdf-truth)**2
                    scores[arm]=dict(onset_brier=float(residual.mean()),terminal_brier=float(residual[:,-1].mean()))
                rows.append(dict(system=case["system"],cluster=case["cluster"],track=case["track"],replica=case["replica"],
                                 origin=origin,query=q["id"],initial_basin=b,event_lead=int(hits[0])+1 if len(hits) else None,
                                 future_rad=future.tolist(),scores=scores,mdtraj_max_abs_rad=error))
                # Replay the first two eligible independent-prefix calls per track.
                role=case["track"]
                if replay_counts[role]<2:
                    separate=atlas.build_structure(rep,(np.arange(1-WIDTH,1)+origin)*stride)
                    v,_=read_trace(separate,q)
                    rec=predict(v,b,identity,var,kernels,state["climatology"],direct)
                    if rec!=row["cdf"]:
                        raise ValueError("native prefix replay differs")
                    replays.append(dict(track=role,identity=identity,exact_cdf_values=sum(np.size(s) for s in rec.values())))
                    replay_counts[role]+=1
    if indexed or len(replay_counts)!=3:
        raise ValueError("missing scored roles or unconsumed forecasts")
    return rows,replays


def summarize(predictions,rows):
    tracks=sorted({r["track"] for r in predictions})
    result={}
    rng=np.random.default_rng(controls.BOOTSTRAP_SEED)
    for track in tracks:
        selected=[r for r in rows if r["track"]==track]
        groups=sorted({r["cluster"] for r in selected})
        positive={r["cluster"] for r in selected if r["event_lead"] is not None}
        events=sum(r["event_lead"] is not None for r in selected)
        # The frozen full source cohort has exactly one representative system per cluster/track.
        if len(groups)!=len({r["system"] for r in selected}):
            raise ValueError("unexpected multiple proteins per group in the T03 comparison")
        scores={}
        for metric in ("onset_brier","terminal_brier"):
            grouped={arm:np.array([np.mean([r["scores"][arm][metric] for r in selected if r["cluster"]==g]) for g in groups])
                     for arm in ARMS}
            idx=rng.integers(len(groups),size=(5000,len(groups)))
            pairs={}
            for a,b in (("angular_duration","angular_markov"),("angular_duration","var21"),("angular_duration","direct_hgb"),
                        ("angular_markov","var21"),("var21","climatology")):
                d=grouped[a]-grouped[b]
                pairs[a+"-"+b]=dict(mean=float(d.mean()),ci95=np.quantile(d[idx].mean(axis=1),[.025,.975]).tolist())
            scores[metric]=dict(macro={k:float(v.mean()) for k,v in grouped.items()},paired=pairs)
        result[track]=dict(registered=sum(r["track"]==track for r in predictions),eligible=len(selected),
                           clusters=len(groups),events=events,positive_clusters=len(positive),gate=events>=50 and len(positive)>=10,
                           scores=scores)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","predict","score"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    dest=args.out
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    if args.stage=="freeze":
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/"config.json").exists():
            raise FileExistsError(dest/"config.json")
        try:
            coverage._write(dest/"config.json",freeze(root))
        except Exception:
            coverage._write(dest/f"freeze.failure.{time.time_ns()}.json",dict(error=traceback.format_exc()))
            raise
        print("frozen",coverage._digest(dest/"config.json"),flush=True)
        return
    cfg=json.loads((dest/"config.json").read_bytes())
    if cfg["code_sha256"]!=coverage._digest(Path(__file__)) or any(coverage._digest(Path(k))!=v for k,v in cfg["parents"].items()):
        raise ValueError("changed T03 frozen protocol")
    training=[c for c in cfg["cases"] if c["track"]=="train"]
    development=[c for c in cfg["cases"] if c["track"]!="train"]
    start=time.perf_counter()
    try:
        if args.stage=="predict":
            state,direct=fit(root,training)
            if (dest/"direct.joblib").exists() or (dest/"fit.json").exists():
                raise FileExistsError(dest)
            joblib.dump(direct,dest/"direct.joblib",compress=5)
            state.update(direct_sha256=coverage._digest(dest/"direct.joblib"),config_sha256=coverage._digest(dest/"config.json"),
                         fit_s=time.perf_counter()-start)
            coverage._write(dest/"fit.json",state)
            state=json.loads((dest/"fit.json").read_bytes())
            predictions=predict_cases(root,development,state,joblib.load(dest/"direct.joblib"))
            packed_write(dest/"forecast.json.gz",dict(rows=predictions,fit_sha256=coverage._digest(dest/"fit.json"),
                         fit_and_predictions_s=time.perf_counter()-start,failures=[]))
        else:
            state=json.loads((dest/"fit.json").read_bytes())
            predicted=packed_read(dest/"forecast.json.gz")
            if state["direct_sha256"]!=coverage._digest(dest/"direct.joblib") or predicted["fit_sha256"]!=coverage._digest(dest/"fit.json"):
                raise ValueError("T03 cannot restore registered training and predictions")
            result, replay=score(root,development,predicted["rows"],state,joblib.load(dest/"direct.joblib"))
            packed_write(dest/"raw.json.gz",dict(rows=result,forecast_sha256=coverage._digest(dest/"forecast.json.gz")))
            coverage._write(dest/"replay.json",dict(examples=replay,failures=[]))
            coverage._write(dest/"summary.json",dict(coverage=summarize(predicted["rows"],result),failures=[],
                training_fitting_s=state["fit_s"],fit_and_predictions_s=predicted["fit_and_predictions_s"],
                scoring_and_replay_s=time.perf_counter()-start,source_hashes={k:coverage._digest(dest/k) for k in
                            ("config.json","fit.json","raw.json.gz","direct.joblib","forecast.json.gz","replay.json")}))
        print(args.stage,dest,flush=True)
    except Exception:
        coverage._write(dest/f"{args.stage}.failure.{time.time_ns()}.json",dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-start))
        raise


if __name__=="__main__":
    main()
