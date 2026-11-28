"""Fit factorial coupling and first-passage objectives to the original R1 chi1 physical targets."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import numpy as np
import torch

from prism.v2 import atlas,dynamics
from prism.v2.streaming_memory import MultiTimescaleMemory
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_register_atlas_neural_evaluation as reg

DEST=reg.BASE/"atlas_chi1_coupled_passage_v1"
SEEDS=(20261231,20270101,20270102)
ARMS=("joint_energy","joint_passage","diagonal_energy","diagonal_passage")
UPDATES,BATCH,DRAWS=96,60,8
TEMPERATURE=.06
RATE=.009
LEADS=(1,2,5,10,20,35,50)
SOURCE=reg.CONTEXT
digest=reg.digest


def native_sources():
    return (SOURCE/"config.json", SOURCE/"fit.joblib", SOURCE/"summary.json",
        reg.DEST/"registry.json",reg.DEST/"summary.json",reg.DEST/"combined.json.gz",reg.ROT/"config.json",
        reg.SPEC/"config.json",Path("prism/v2/operators.py"),Path("prism/v2/benchmark_scores.py"),
        Path("prism/v2/dynamics.py"),Path("prism/v2/streaming_memory.py"),Path(__file__).relative_to(coverage.ROOT))


def freeze(dest):
    cfg=reg.read(SOURCE/"config.json")
    summary=reg.read(SOURCE/"summary.json")
    training=[{k:c[k] for k in ("system","replica","track","cluster","seq_hash","pdb","pdb_sha256","xtc","xtc_stat","queries")}
              for c in cfg["cases"] if c["track"]=="train"]
    if (summary["source_hashes"]["fit.joblib"]!=digest(SOURCE/"fit.joblib") or {c["cluster"] for c in training}!=set(cfg["folds"])
            or len(training)!=30 or any(c["replica"]!=1 or len(c["queries"])!=2 for c in training)):
        raise ValueError("changed 30-cluster canonical R1 geometry or target-EMA anchor")
    protocol=dict(schema="prism-chi1-coupled-passage-factorial-v1",training=training,
        sources={str(p):digest(p) for p in native_sources()},seeds=SEEDS,arms=ARMS,
        factorial="joint original two-channel lag matrices and residual covariance versus two independently refit scalar "
           "R1 lag regressions and independent innovations; identical per-component correction architecture and update schedule",
        model="two observed and two 1 ns EMA state scalars; physical angle from atan2(sin,cos); unconstrained internal vector length as in original EMA. "
           "Per-component calibrated drift and log innovation scale with four shared-form features and no new cross-component signal.",
        objective="paired-draw proper circular energy on 7 leads; passage arms additionally minimize the equally weighted "
           "49-lead squared CDF error with independent halves of an eight-draw ensemble. Training membership is sigmoid((cosine_to_core-cos(pi/4))/.06); "
           "multiply consecutive same-core memberships, max over the two alternative cores and cumulative max over time. Development uses the original hard event.",
        samples="all R1 site windows with 21 observed + 50 future frames at hop 5; risk requires the same non-gap core in the final two observed frames. "
          "Cycle 30 clusters twice per update; choose eligible R1 windows uniformly in each cluster without replacement until exhaustion; "
          "same training windows and shocks in every factorial arm, fixed final step, no development fitting or model selection",
        optim=dict(batch=BATCH,updates=UPDATES,paths=DRAWS,lr=RATE,adam=True,clip=1.,temperature=TEMPERATURE,
             circular_energy_leads=LEADS,regularization=.002,passage_loss_coefficient=1.),
        evaluation="main: all 2961 frozen T03 windows with original 3 sampling seeds and 32 paths; retain hard 49-lead and terminal Brier, "
            "secondary circular path energy. Zero-shot transfer to 962 unchanged T02 windows, without T02 fitting. "
            "Report all three development roles and paired cluster bootstrap; no confirmation data.",
        controls=["historical coupled target EMA","refit uncoupled target EMA","original VAR21","HGB","rotamer spatial and temporal controls",
                  "four-task shared neural one- and multi-step checkpoints"],bootstrap_seed=controls.BOOTSTRAP_SEED,
        n_bootstrap=5000,code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    coverage._write(dest/"config.json",protocol)


def factors(model):
    t=model.transition
    return dict(mean=t.mean.tolist(),scale=t.scale.tolist(),coef=t.coef.tolist(),noise=t.noise.tolist(),decay=float(model.decays[0]))


def diagonal_fit(x,y):
    fits=[MultiTimescaleMemory.fit(x[...,i:i+1],y[...,i:i+1],half_lives_ns=(1.,),stride_ns=.1,ridge=controls.RIDGE) for i in range(2)]
    coef=np.zeros((5,2))
    for i,m in enumerate(fits):
        coef[i,i],coef[2+i,i],coef[-1,i]=m.transition.coef[:,0]
    return dict(mean=[m.transition.mean.item() for m in fits],scale=[m.transition.scale.item() for m in fits],
                coef=coef.tolist(),noise=np.diag([m.transition.noise.item() for m in fits]).tolist(),decay=fits[0].decays[0])


def prepare(dest,cfg):
    began=time.perf_counter()
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    xparts,yparts,training,basins,groups,logs=[],[],[],[],[],[]
    for i,case in enumerate(cfg["training"]):
        rep,stride=kernel.geometry(root,case)
        sampled=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
        for q in case["queries"]:
            theta,err=rot.read_trace(sampled,q)
            xy=controls.encode("T02",theta)
            h,y=dynamics.make_windows(xy,21)
            xparts.append(h[::controls.FIT_HOP]);yparts.append(y[::controls.FIT_HOP])
            starts=np.arange(0,len(theta)-70,controls.FIT_HOP)
            traj=theta[starts[:,None]+np.arange(71)]
            initial=np.asarray([rot.initial_basin(s[:21]) for s in traj],dtype=object)
            use=np.flatnonzero(initial!=None)  # per-site risk before any future is examined
            b=initial[use].astype(int)
            truths=[rot.onsets(row[21:],v) for row,v in zip(traj[use],b,strict=True)]
            training.append(traj[use]);basins.append(b);groups.append(np.full(len(b),i))
            logs.append(dict(cluster=case["cluster"],system=case["system"],query=q["id"],ordered_atoms=q["atom_indices"],
                geometry_rad_max=err,native_frames=len(theta),one_step_windows=len(xparts[-1]),eligible_starts=starts[use].tolist(),
                first_passage_events=sum(int(t[-1]) for t in truths),candidates=len(starts)))
        if coverage._tag(rep.path)!=case["xtc_stat"]:
            raise ValueError("native source changed during R1 projection")
    x,y=np.concatenate(xparts),np.concatenate(yparts)
    coupled=joblib.load(SOURCE/"fit.joblib")["models"]["target_ema"]
    checked=MultiTimescaleMemory.fit(x,y,half_lives_ns=(1.,),stride_ns=.1,ridge=controls.RIDGE)
    a,b=factors(coupled),factors(checked)
    delta=max(float(np.max(np.abs(np.asarray(a[k])-b[k]))) for k in a)
    if delta>1e-10:
        raise ValueError(f"refitted R1 chi1 EMA disagrees with registered anchor: {delta}")
    payload=dest/"training.npz"
    with payload.open("xb") as out:
        np.savez_compressed(out,angles=np.concatenate(training),basins=np.concatenate(basins),clusters=np.concatenate(groups))
    coverage._write(dest/"training.json",dict(anchors=dict(joint=a,diagonal=diagonal_fit(x,y)),sites=logs,
        refit_max_abs=delta,one_step_windows=len(x),risk_windows=sum(len(z) for z in training),
        content_sha256=digest(payload),config_sha256=digest(dest/"config.json"),elapsed_s=time.perf_counter()-began))


def stable_unit(x):
    return x/torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1e-8)


def soft_passage(paths,basins,temperature):
    centers=paths.new_tensor(rot.CENTERS)
    unit_centers=torch.stack((centers.sin(),centers.cos()),dim=-1)
    closeness=stable_unit(paths)@unit_centers.T
    strength=torch.sigmoid((closeness-np.cos(np.pi/4))/temperature)
    pair=strength[:,:,1:]*strength[:,:,:-1]
    alternative=torch.arange(3,device=paths.device)[None,:]!=basins[:,None]
    return torch.cummax((pair*alternative[:,None,None]).amax(dim=-1),dim=-1).values


def circular_energy(paths,angles):
    at=[t-1 for t in LEADS]
    v=stable_unit(paths[:,:,at])
    theta=angles[:,at]
    truth=torch.stack((theta.sin(),theta.cos()),dim=-1)
    half=v.shape[1]//2
    error=torch.linalg.vector_norm(v-truth[:,None],dim=-1).mean()
    pair=torch.linalg.vector_norm(v[:,:half]-v[:,half:],dim=-1).mean()
    return error-.5*pair


class AngularEMA(torch.nn.Module):
    """Keep the R1 stochastic two-channel transition and learn marginal drift and diffusion corrections."""
    def __init__(self,anchor):
        super().__init__()
        for k in ("mean","scale","coef","noise"):
            self.register_buffer(k,torch.as_tensor(anchor[k],dtype=torch.float64))
        self.register_buffer("sigma",self.noise.square().sum(dim=1).sqrt())
        self.decay=anchor["decay"]
        self.weights=torch.nn.Parameter(torch.zeros((2,4,2),dtype=torch.float64))

    def forward(self,angles,noise):
        xy=torch.stack((angles.sin(),angles.cos()),dim=-1)
        history=(xy-self.mean)/self.scale
        past=history[:,0]
        for t in range(20):
            past=self.decay*past+(1-self.decay)*history[:,t]
        current=history[:,-1,None]
        past=past[:,None]
        paths=[]
        for z in noise.unbind(dim=2):
            c=current.tanh()
            features=torch.stack((torch.ones_like(c),c,(past-current).tanh(),c.square()),dim=-1)
            delta=(features.unsqueeze(-1)*self.weights).sum(dim=-2).tanh()
            drift=past@self.coef[:2]+current@self.coef[2:4]+self.coef[4]
            nxt=drift+self.sigma*.50*delta[...,0]+(.65*delta[...,1]).exp()*(z@self.noise.T)
            past=self.decay*past+(1-self.decay)*current
            current=nxt
            paths.append(nxt*self.scale+self.mean)
        return torch.stack(paths,dim=2)


def batch_schedule(groups,seed):
    rng=np.random.default_rng(seed)
    ids=[np.flatnonzero(groups==i) for i in range(30)]
    if len(set(groups))!=30 or any(len(v)<2 for v in ids):
        raise ValueError("incomplete canonical R1 schedule")
    schedules=[np.concatenate([rng.permutation(v) for _ in range((UPDATES*2+len(v)-1)//len(v))])[:UPDATES*2].reshape(UPDATES,2)
               for v in ids]
    return np.concatenate(schedules,axis=1)


def fit(dest,cfg,seed):
    meta=reg.read(dest/"training.json")
    if meta["content_sha256"]!=digest(dest/"training.npz") or meta["config_sha256"]!=digest(dest/"config.json"):
        raise ValueError("R1 training inputs changed")
    with np.load(dest/"training.npz",allow_pickle=False) as data:
        angles=torch.as_tensor(data["angles"],dtype=torch.float64)
        initial=torch.as_tensor(data["basins"],dtype=torch.long)
        groups=data["clusters"]
    truth=torch.from_numpy(np.stack([rot.onsets(v,b) for v,b in zip(angles[:,21:].numpy(),initial.numpy(),strict=True)])).double()
    schedule=batch_schedule(groups,seed)
    results={}
    for arm in ARMS:
        started=time.perf_counter()
        factor,lossname=arm.split("_")
        model=AngularEMA(meta["anchors"][factor])
        optim=torch.optim.Adam(model.parameters(),lr=RATE)
        generator=torch.Generator().manual_seed(seed+208)
        history=[]
        for indices in schedule:
            rng=torch.randn((BATCH,DRAWS,50,2),generator=generator,dtype=torch.float64)
            paths=model(angles[indices,:21],rng)
            energy=circular_energy(paths,angles[indices,21:])
            cdf=soft_passage(paths,initial[indices],TEMPERATURE)
            a,b=cdf[:,:DRAWS//2].mean(dim=1),cdf[:,DRAWS//2:].mean(dim=1)
            event=((a-truth[indices])*(b-truth[indices])).mean()
            loss=energy+.002*model.weights.square().mean()
            if lossname=="passage":
                loss=loss+event
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            history.append([float(x.detach()) for x in (loss,energy,event)])
        if not np.isfinite(history).all():
            raise ValueError("nonfinite R1 training objective")
        results[arm]=dict(weights=model.weights.detach().numpy().tolist(),loss_energy_soft_brier=history,
                     elapsed_s=time.perf_counter()-started)
    coverage._write(dest/f"fit_{seed}.json",dict(seed=seed,models=results,training_sha256=digest(dest/"training.json"),
        config_sha256=digest(dest/"config.json"),batches_sha256=__import__("hashlib").sha256(schedule.tobytes()).hexdigest()))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","prepare","train"))
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        if args.stage=="freeze":
            freeze(args.out)
        else:
            cfg=reg.read(args.out/"config.json")
            if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
                raise ValueError("registered protocol inputs changed")
            if args.stage=="prepare":
                prepare(args.out,cfg)
            elif args.seed is not None:
                fit(args.out,cfg,args.seed)
            else:
                raise ValueError("training requires a frozen seed")
    except Exception:
        coverage._write(args.out/f"{args.stage}_{args.seed}.{time.time_ns()}.failure.json",dict(error=traceback.format_exc()))
        raise
    print(args.stage,args.seed,time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
