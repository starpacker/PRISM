"""Train a multi-component nonlinear utility critic using only frozen R1 diagnostics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prism.v2.proposer_critic import ComponentProposer, LOSS_WEIGHTS, composite, training_components
from prism.v2.sidechain_proposer import SidechainRegionProposer
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_region_proposer as base
from scripts import v2_train_sidechain_proposer as side
from scripts.v2_train_open_relational_projector import writez

DEST = side.DEST.with_name("atlas_component_critic_v1")
SEEDS = (20261128, 20261129, 20261130)
ARMS = ("components", "ranked")
EVAL = ("previous", "components", "ranked", "ranked_no_identity", "ranked_indirect", "candidate_oracle")


def freeze():
    prior, old = side.configuration()
    sources = [side.DEST/"config.json", side.DEST/"fit.json", Path(__file__),
               Path("prism/v2/proposer_critic.py"), *(side.file_for(r) for r in prior["train"])]
    coverage._write(DEST/"config.json", dict(
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        inherited_sha256=old["sha256"], sources={str(p):base.file_hash(p) for p in sources},
        recipe=dict(seeds=SEEDS, hidden=[96,48], epochs=20, batch=4096, learning_rate=.002,
                    weight_decay=.001, rank_weight=.35, swap_weight=.25),
        score="Same raw task/readout/closure composite as the archived sidechain study. "
              "Predict log1p per component with R1 mode scales. Enforce geometric identity only "
              "for executable coordinate equivalence. Leave out identity and indirect-only arms.",
        fitting="Each component uses Huber. The ranking arm learns bounded relative cost differences "
                "for candidates within the same task and the difference of such contrasts when the target is swapped.",
        scale_scope="Input moments and path/event target scales fitted exclusively on the 120 frozen R1 clusters.",
        development="Reuse the sidechain benchmark tracks after locking the weights. No test or rollout outcomes."))


def registered():
    prior, old = side.configuration()
    path = DEST/"config.json"
    cfg = base.read(path)
    if cfg["inherited_sha256"] != old["sha256"] or any(base.file_hash(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("critic training sources changed")
    return prior, old, dict(cfg, sha256=base.file_hash(path))


def training_data(prior, old):
    sources = [side.load(case,old) for case in prior["train"]]
    cells = Counter((meta["cluster"],t["family"]) for meta,_,_ in sources for t in meta["tasks"])
    families = Counter(f for _,f in cells)
    data, risks, modes, sample_weight, starts, swaps = [], [], [], [], [], []
    offset = 0
    for meta,x,y in sources:
        count = x.shape[1]
        offsets = offset + count*np.arange(len(x))
        for task,begin,variables,metrics in zip(meta["tasks"],offsets,x,y,strict=True):
            weight = 1/(families[task["family"]]*cells[meta["cluster"],task["family"]])
            data.append(variables)
            risks.append(metrics)
            modes.append(np.full(count,task["task"]["prediction"]["type"]!="path"))
            sample_weight.append(np.full(count,weight/count))
            starts.append((begin,count))
        for group in side.region_groups(meta["tasks"]):
            pairs = {tuple(sorted(pair)) for pair in zip(group,group[1:]+group[:1],strict=True)}
            swaps.extend((offsets[a],offsets[b],count) for a,b in sorted(pairs))
        offset += len(x)*count
    x,y,mode,weights = tuple(map(np.concatenate,(data,risks,modes,sample_weight)))
    y, combined = training_components(y).astype(np.float32), y[:,-1].astype(np.float32)
    weights = weights/weights.sum()
    loc = weights @ x
    scale = np.sqrt(weights @ (x-loc)**2)
    scale[scale<1e-8]=1.
    physical_scale = np.maximum(np.stack([np.quantile(y[mode==m],.65,axis=0) for m in (0,1)]),.005)
    standardized = np.clip((x-loc)/scale, -12,12).astype(np.float32)
    return (standardized,np.log1p(y/physical_scale[mode.astype(int)]).astype(np.float32),combined,mode,
            weights.astype(np.float32),np.asarray(starts),np.asarray(swaps),
            dict(mean=loc.tolist(),scale=scale.tolist(),component_scale=physical_scale.tolist(),
                 anchor_limit=prior["anchor_limit"]))


def fit_one(arrays, arm, seed, recipe, device):
    inputs, targets, truth, mode, weights, starts, swaps, spec = arrays
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,y,raw,flags,w = [torch.as_tensor(a,device=device) for a in (inputs,targets,truth,mode,weights)]
    physical_scale=torch.as_tensor(spec["component_scale"],dtype=torch.float32,device=device)
    loss_weights=torch.as_tensor(LOSS_WEIGHTS,device=device)
    h1,h2=recipe["hidden"]
    net=nn.Sequential(nn.Linear(x.shape[1],h1),nn.ReLU(),nn.Linear(h1,h2),nn.ReLU(),nn.Linear(h2,3)).to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=recipe["learning_rate"],weight_decay=recipe["weight_decay"])

    def expected(idx):
        prediction=torch.expm1(net(x[idx]).clamp(0,12))*physical_scale[flags[idx].long()]
        return (prediction[:,0]*(x[idx,-1]<.5)*loss_weights[0]
                + torch.where(flags[idx],prediction[:,1].clamp(max=1),prediction[:,1])*loss_weights[1]
                + prediction[:,2].clamp(max=5)*loss_weights[2])

    def relative(a,b):
        return (a-b)/(a+b).clamp_min(1e-6)

    results=[]
    clock=perf_counter()
    for epoch in range(recipe["epochs"]):
        shuffled=rng.permutation(len(x))
        current=[]
        for start in range(0,len(x),recipe["batch"]):
            ids=shuffled[start:start+recipe["batch"]]
            loss=nn.functional.smooth_l1_loss(net(x[ids]),y[ids],reduction="none",beta=.4).mean(axis=1)
            loss=(loss*w[ids]).sum()/w[ids].sum()
            if arm=="ranked":
                pop,n=starts[rng.integers(len(starts),size=1024)].T
                i,j=pop+rng.integers(n),pop+rng.integers(n)
                loss=loss+recipe["rank_weight"]*nn.functional.smooth_l1_loss(
                    relative(expected(i),expected(j)),relative(raw[i],raw[j]),beta=.25)
                a,b,n=swaps[rng.integers(len(swaps),size=512)].T
                i,j=rng.integers(n),rng.integers(n)
                predicted=relative(expected(a+i),expected(a+j))-relative(expected(b+i),expected(b+j))
                target=relative(raw[a+i],raw[a+j])-relative(raw[b+i],raw[b+j])
                loss=loss+recipe["swap_weight"]*nn.functional.smooth_l1_loss(predicted,target,beta=.25)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            current.append(loss.detach())
        results.append(float(torch.stack(current).mean().item()))
    layers=[dict(weight=m.weight.detach().cpu().tolist(),bias=m.bias.detach().cpu().tolist())
            for m in net if isinstance(m,nn.Linear)]
    return dict(**spec,layers=layers,seed=seed,epochs=results,seconds=perf_counter()-clock)


def fit(device):
    prior, old, cfg = registered()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device=torch.device(device)
    data=training_data(prior,old)
    models={}
    for arm in ARMS:
        models[arm]=[]
        for seed in cfg["recipe"]["seeds"]:
            state=fit_one(data,arm,seed,cfg["recipe"],device)
            models[arm].append(state)
            print(arm,seed,round(state["epochs"][-1],6),round(state["seconds"],2),flush=True)
    coverage._write(DEST/"fit.json",dict(config_sha256=cfg["sha256"],models=models,rows=len(data[0]),
        tasks=len(data[5]),matched_task_pairs=len(data[6]),device=str(device),torch=str(torch.__version__)))


def evaluate():
    prior, old, cfg=registered()
    fit_path=DEST/"fit.json"
    saved=base.read(fit_path)
    if saved["config_sha256"]!=cfg["sha256"]:
        raise ValueError("weights differ from critic registration")
    previous=SidechainRegionProposer.from_state(base.read(side.DEST/"fit.json")["models"]["expanded_matched"]).ranker
    models={k:[ComponentProposer.from_state(m) for m in pack] for k,pack in saved["models"].items()}
    rows=[]
    for case in prior["development"]:
        meta,x,y=side.load(case,old)
        swaps={}
        for group in side.region_groups(meta["tasks"]):
            swaps.update(zip(group,group[1:]+group[:1],strict=True))
        acts, predicted, per_seed=[],[],[]
        for i,task in enumerate(meta["tasks"]):
            frame=x[i]
            event=task["task"]["prediction"]["type"]!="path"
            pooled, seed_scores={},{}
            for arm, network in models.items():
                scores=[composite(m.estimates(frame,event)) for m in network]
                pooled[arm]=np.mean(scores,axis=0)
                seed_scores[arm]=[int(score.argmin()) for score in scores]
            pooled["ranked_no_identity"]=np.mean([composite(m.estimates(frame,event,exact_geometry=False))
                                                for m in models["ranked"]],axis=0)
            pooled["ranked_indirect"]=np.where(frame[:,-1]>.5,np.inf,pooled["ranked"])
            pooled["previous"]=-previous.predict(frame)
            decision={k:int(values.argmin()) for k,values in pooled.items()}
            decision["candidate_oracle"]=int(y[i,:,-1].argmin())
            acts.append(decision)
            predicted.append(pooled)
            per_seed.append(seed_scores)
        for i,task in enumerate(meta["tasks"]):
            row={k:meta[k] for k in ("system","cluster","replica","track")}
            other=swaps.get(i)
            swap_scores={}
            if other is not None:
                for arm in EVAL[:-1]:
                    score=predicted[other][arm]
                    if arm=="ranked_indirect":
                        score=np.where(x[i,:,-1]>.5,np.inf,score)
                    swap_scores[arm]=y[i,int(score.argmin())].tolist()
            rows.append(dict(**row,family=task["family"],task_hash=task["hash"],swap_hash=meta["tasks"][other]["hash"] if other is not None else None,
                selected=acts[i],per_seed=per_seed[i],operator={arm:meta["candidates"][j]["name"] for arm,j in acts[i].items()},
                direct={arm:bool(x[i,j,-1]>.5) for arm,j in acts[i].items()},
                scores={arm:y[i,j].tolist() for arm,j in acts[i].items()},swapped=swap_scores))

    path=DEST/"development_rows.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path,rows)
    results={}
    for track,family in sorted({(r["track"],r["family"]) for r in rows}):
        group=[r for r in rows if r["track"]==track and r["family"]==family]
        cluster=defaultdict(list)
        for r in group:
            cluster[r["cluster"]].append(r)
        draws=np.random.default_rng(old["seed"]).integers(len(cluster),size=(5000,len(cluster)))

        def estimate(v,d):
            return dict(mean=v.mean(axis=0).tolist(),ci95=np.quantile(v[d].mean(axis=1),[.025,.975],axis=0).T.tolist())

        means={k:np.array([np.mean([r["scores"][k] for r in selected],axis=0)
                           for selected in cluster.values()]) for k in EVAL}
        swaps=[[r for r in values if r["swapped"]] for values in cluster.values()]
        swaps=[s for s in swaps if s]
        crossed={}
        if swaps:
            subsample=np.random.default_rng(old["seed"]).integers(len(swaps),size=(5000,len(swaps)))
            crossed={k:estimate(np.array([np.mean([np.asarray(r["scores"][k])-r["swapped"][k]
                         for r in s],axis=0) for s in swaps]),subsample) for k in EVAL[:-1]}
        results[track+"/"+family]=dict(tasks=len(group),clusters=len(cluster),swappable=sum(map(len,swaps)),
            means={k:x.mean(axis=0).tolist() for k,x in means.items()},
            contrasts={k:estimate(x-means["previous"],draws) for k,x in means.items()},
            direct={k:sum(r["direct"][k] for r in group) for k in EVAL},correct_minus_swap=crossed)
    coverage._write(DEST/"summary.json",dict(rows=len(rows),fields=side.FIELDS,tracks=results,
        fit_sha256=base.file_hash(fit_path),rows_sha256=base.file_hash(path)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","evaluate"))
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    if args.stage=="fit":
        fit(args.device)
    else:
        {"freeze":freeze,"evaluate":evaluate}[args.stage]()
