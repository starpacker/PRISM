"""Frozen-encoder secondary E3 order and E4 recovery-time heads."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import time
import tomllib

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

from prism.atom_data import order_class
from prism.atom_model import AtomModel
from prism.atom_rich import AtomRichModel
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.analyze_atom_alignment import bootstrap_ci
from scripts.run_atom_alignment import ART, CFG, MANIFEST, REG, RESULT, batch, read, save, sha

PROTOCOL = Path("configs/atom_secondary.toml")
P = tomllib.loads(PROTOCOL.read_text())
H = P["horizon"]
CLASSES = P["classes"]
STORE = ART / "secondary"
FOLDS = (("replica","replica",4,"seen"), ("unseen_protein","unseen_protein",4,"seen"),
         ("unseen_query","replica",3,"query"), ("unseen_composition","replica",3,"composition"))


def recovery(q, t):
    """Return confirmation time (0 if none) and final observed at-risk time."""
    if t >= len(q.y) or not np.isfinite(q.y[t]) or q.y[t] < P["threshold"]:
        return None
    future = q.y[t+1:t+H+1]
    missing = np.flatnonzero(~np.isfinite(future))
    future = future[:missing[0]] if len(missing) else future
    below = future < P["threshold"]
    hits = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
    if len(hits):
        when = int(hits[0] + P["dwell"])
        return when, when
    return 0, len(future)


def records(traces, train, protocol="seen"):
    rows = {8: [], 9: []}
    for tr in traces:
        # An administrative 101-frame cap never censors a scheduled train window.
        times = (range(2, min(len(tr.xyz), CFG["frames"]-H), P["train_origin_stride"])
                 if train else P["eval_starts"])
        for q in tr.queries:
            group = "composition" if q.composition_holdout else ("query" if q.heldout else "seen")
            if q.task not in rows or group != protocol:
                continue
            for t in times:
                if t >= len(tr.xyz):
                    continue
                if q.task == 8:
                    target = order_class(q,t,H)
                    if target == "ineligible":
                        continue
                else:
                    target = recovery(q,t)
                    if target is None:
                        continue
                rows[q.task].append((tr,q,t,target))
    return rows


def balanced(rows, limit, seed):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[r[0].protein].append(r)
    for values in buckets.values():
        rng.shuffle(values)
    out = []
    while buckets and len(out) < limit:
        for name in rng.permutation(sorted(buckets)):
            out.append(buckets[name].pop())
            if not buckets[name]:
                del buckets[name]
            if len(out) == limit:
                break
    return out


def static_features(rows):
    result = []
    for tr,q,t,_ in rows:
        # The static reference segment identity, size and query order are shared.
        operands = q.key.split("/")[-1].split("_")
        result.append([tr.temp,t, len(np.unique(tr.resid[q.mask == 1])),
                       len(np.unique(tr.resid[q.mask == 2])),
                       int(operands[0].startswith("E")), int(len(operands)>1 and operands[1].startswith("E"))])
    return np.array(result, dtype=np.float32)


def observable_features(rows):
    hist = [(q.components[t-2:t+1].ravel() if q.task == 8 else q.y[t-2:t+1]) for _,q,t,_ in rows]
    return np.column_stack([static_features(rows), np.stack(hist)])


@torch.inference_mode()
def generated_features(model, rows, device, seed):
    """Intercept only the emitted future position tensor, then append static metadata."""
    rich = isinstance(model, AtomRichModel)
    if rich:
        static_metadata(rows)
    collected = []
    def capture(module, args, generated):
        b,d,t,c = generated.shape
        collected.append(generated.reshape(b,d,4,t//4,c).mean((1,3)).flatten(1).cpu().numpy())
    hook = model.dynamics.register_forward_hook(capture)
    try:
        torch.manual_seed(seed)
        for i in range(0,len(rows),CFG["batch_size"]):
            part = rows[i:i+CFG["batch_size"]]
            model(*batch(part,device), horizon=H, draws=P["features_draws"],
                  **(extras(part,device) if rich else {}))
    finally:
        hook.remove()
    return np.column_stack([static_features(rows),np.concatenate(collected)])


def censor_curve(event, follow):
    """Train reverse-KM. G[k] is probability of observing the kth saved future frame."""
    curve = np.ones(H+1)
    for k in range(1,H+1):
        at_risk = (follow >= k-1) & ((event == 0) | (event >= k))
        censored = (event == 0) & (follow == k-1)
        curve[k] = curve[k-1] * (1-censored.sum()/at_risk.sum()) if at_risk.any() else curve[k-1]
    return curve


def ipcw_contributions(survival, event, follow, g):
    """Unnormalized case contributions to the cohort-mean Brier at each lead."""
    out = np.zeros_like(survival, dtype=float)
    for k in range(1,H+1):
        if g[k] <= 0:
            out[:,k-1] = np.nan
            continue
        occurred = (event > 0) & (event <= k)
        observed = ~occurred & (follow >= k)
        out[occurred,k-1] = survival[occurred,k-1]**2 / g[event[occurred]]
        out[observed,k-1] = (1-survival[observed,k-1])**2 / g[k]
    return out


def fit_classifier(x, y):
    classes = np.unique(y)
    if not len(classes):
        raise ValueError("no train rows for secondary endpoint")
    if len(classes) == 1:
        return (classes, None)
    clf = HistGradientBoostingClassifier(max_iter=P["fit_iterations"], max_leaf_nodes=P["max_leaf_nodes"],
                                         early_stopping=False, l2_regularization=P["l2_regularization"],
                                         random_state=P["seed"]).fit(x,y)
    return (clf.classes_, clf)


def probs(head, x, n_classes):
    classes, model = head
    p = np.zeros((len(x),n_classes))
    p[:,classes] = 1 if model is None else model.predict_proba(x)
    return p


def targets_for(rows, task):
    if task == 8:
        return np.array([CLASSES.index(r[3]) if r[3] in CLASSES else -1 for r in rows])
    return np.array([r[3] for r in rows],dtype=int).T


def fit_head(x, y, task):
    if task == 8:
        return fit_classifier(x, y)
    event, follow = y
    mask = follow[:,None] >= np.arange(3,H+1)
    i,j = np.where(mask)
    return fit_classifier(np.column_stack([x[i],j+3]), (event[i] == j+3).astype(int))


def train_prior(y, task):
    if task == 8:
        return np.bincount(y,minlength=4)/len(y)
    event, follow = y
    hazard = [((event == k).sum()/(follow >= k).sum() if (follow >= k).any() else 0.) for k in range(1,H+1)]
    return np.cumprod(1-np.array(hazard))


def forecast_head(x, head, task):
    if task == 8:
        return probs(head,x,4)
    hazard = np.zeros((len(x),H))
    for k in range(3,H+1):
        hazard[:,k-1] = probs(head,np.column_stack([x,np.full(len(x),k)]),2)[:,1]
    return np.cumprod(1-hazard,axis=1)


def locked_models(device):
    freeze = ART / "frozen.json"
    if not freeze.is_file():
        raise RuntimeError("secondary training requires frozen model family")
    locked = json.loads(freeze.read_text())
    selection_path = ART / "selection.json"
    if "selection.json" not in locked or locked["selection.json"] != sha(selection_path):
        raise ValueError("model family selection is not frozen")
    selections = json.loads(selection_path.read_text())
    out, meta = {}, {}
    for mode in P["modes"]:
        for seed in P["frozen_model_seeds"]:
            key = f"{mode}_{seed}"
            family = selections[mode]["chosen"]
            if family not in ("original", "rich"):
                raise ValueError(f"unknown family {family}")
            relative = (Path("rich") if family == "rich" else Path(".")) / f"{key}.pt"
            path = ART / relative
            digest = locked[str(relative)]
            if digest != sha(path):
                raise ValueError(f"frozen model changed: {path}")
            state = torch.load(path,map_location=device,weights_only=True)
            model = (AtomRichModel if family == "rich" else AtomModel)(mode).to(device).eval()
            model.load_state_dict(state["model"])
            out[key] = model
            meta[key] = dict(family=family, sha256=digest, checkpoint_step=int(state["step"]))
    return out, meta


def coverage(y, task):
    if task == 8:
        return {"classes": dict(zip(CLASSES, np.bincount(y[y>=0],minlength=4).tolist(),strict=True)),
                "right_censored": int((y<0).sum())}
    event, follow = y
    return {"n": len(event), "events": int((event>0).sum()), "right_censored_before_16": int(((event==0)&(follow<H)).sum()),
            "confirmed_at": [int((event==k).sum()) for k in range(1,H+1)],
            "observed_at_risk": [int((follow>=k).sum()) for k in range(1,H+1)],
            "known_state": [int(((follow>=k)|((event>0)&(event<=k))).sum()) for k in range(1,H+1)]}


def train(device):
    models, checkpoints = locked_models(device)
    start = time.perf_counter()
    rows = records(read("train",CFG["train_replicas"]),True)
    selected, registry, heads, detail = {}, [], {}, {}
    for task, cases in rows.items():
        fit_cases = [r for r in cases if task != 8 or r[3] in CLASSES]
        part = balanced(fit_cases,P["max_train_per_endpoint"],P["seed"]+task)
        selected[task] = part
        for tr,q,t,target in part:
            registry.append([task,tr.protein,tr.replica,tr.temp,q.key,t,target])
        y = targets_for(part,task)
        heads[task,"prior"] = train_prior(y,task)
        if task == 9:
            heads["censor_curve"] = censor_curve(*y)
        heads[task,"observable"] = fit_head(observable_features(part),y,task)
        detail[task] = {"all_eligible":coverage(targets_for(cases,task),task),"selected":coverage(y,task)}
    for name, model in models.items():
        for task,part in selected.items():
            x = generated_features(model,part,device,P["seed"]+task)
            heads[task,name] = fit_head(x,targets_for(part,task),task)
        print("secondary fit",name,flush=True)
    STORE.mkdir(parents=True,exist_ok=True)
    with gzip.open(STORE / "training_rows.json.gz","wt") as f:
        json.dump(registry,f)
    joblib.dump(heads,STORE / "heads.joblib")
    save(STORE / "frozen.json",{"protocol_sha256":sha(PROTOCOL),"split_sha256":sha(MANIFEST),
         "atom_freeze_sha256":sha(ART/"frozen.json"),"checkpoints":checkpoints,"seconds":time.perf_counter()-start,
         "fit_rows_sha256":sha(STORE/"training_rows.json.gz"),"heads_sha256":sha(STORE/"heads.joblib"),
         "config":P,"coverage":detail,"train_G":heads["censor_curve"].tolist(),"device":str(device)})


def case_losses(y, prediction, task, curve):
    if task == 9:
        return ipcw_contributions(prediction,*y,curve)
    loss = np.full((len(prediction),1),np.nan)
    known = y>=0
    loss[known,0] = ((prediction[known]-np.eye(4)[y[known]])**2).sum(1)
    return loss


def grouped_mean(values, groups):
    protein = defaultdict(list)
    for val,(cluster,name) in zip(values,groups,strict=True):
        if np.isfinite(val).all():
            protein[cluster,name].append(val)
    clusters = defaultdict(list)
    for (cluster,_),v in protein.items():
        clusters[cluster].append(np.mean(v,axis=0))
    return np.array([np.mean(v,axis=0) for _,v in sorted(clusters.items())])


def summarize(rows, y, task, losses, clusters, subset):
    group_keys = [(clusters[tr.protein],tr.protein) for tr,_,_,_ in rows]
    indexes = [i for i,r in enumerate(rows) if subset is None or r[0].temp == subset]
    if not indexes:
        return {}
    keys = [group_keys[i] for i in indexes]
    out = {"rows":len(indexes), "temperature":subset,"support":coverage(y[indexes] if task==8 else y[:,indexes],task)}
    aligned = losses["aligned"][indexes]
    comparison = {}
    for name,all_values in losses.items():
        vals = all_values[indexes]
        mean = grouped_mean(vals,keys)
        delta = grouped_mean(vals-aligned,keys)
        comparison[name] = {"clusters":len(mean),"score":float(mean.mean()) if len(mean) else None,
             "score_by_lead":mean.mean(0).tolist() if len(mean) and task==9 else None,
             "control_minus_aligned":float(delta.mean()) if len(delta) else None,
             "paired_ci95":bootstrap_ci(delta.mean(1),P["seed"]) if len(delta)>1 and name!="aligned" else None}
    out["methods"] = comparison
    return out


def evaluate(device):
    if not (RESULT/"evaluation.json").is_file():
        raise RuntimeError("primary evaluation must be complete before secondary evaluation")
    meta = json.loads((STORE/"frozen.json").read_text())
    for key,path in (("protocol_sha256",PROTOCOL),("split_sha256",MANIFEST),
                     ("atom_freeze_sha256",ART/"frozen.json"),("heads_sha256",STORE/"heads.joblib")):
        if meta[key] != sha(path):
            raise ValueError(f"secondary freeze mismatch: {key}")
    models,_ = locked_models(device)
    heads = joblib.load(STORE/"heads.joblib")
    results, costs = [], {}
    clusters = {r["system"]:r["cluster"] for f in REG["folds"].values() for r in f}
    tmp = RESULT/"secondary_cases.tmp.gz"
    with gzip.open(tmp,"wt") as f:
        for fold,source,rep,protocol in FOLDS:
            start = time.perf_counter()
            grouped = records(read(source,[rep]),False,protocol)
            for task,rows in grouped.items():
                if not rows:
                    results.append({"fold":fold,"task":task,"rows":0})
                    continue
                y = targets_for(rows,task)
                prior = np.tile(heads[task,"prior"],(len(rows),1))
                predictions = {"prior":prior,"observable":forecast_head(observable_features(rows),heads[task,"observable"],task)}
                for name,model in models.items():
                    x = generated_features(model,rows,device,P["seed"]+task)
                    predictions[name] = forecast_head(x,heads[task,name],task)
                losses = {n:case_losses(y,p,task,heads["censor_curve"]) for n,p in predictions.items()}
                for mode in P["modes"]:
                    losses[mode] = np.mean([losses.pop(f"{mode}_{seed}") for seed in P["frozen_model_seeds"]],axis=0)
                for T in [None,*CFG["temperatures"]]:
                    entry = summarize(rows,y,task,losses,clusters,T)
                    if entry:
                        results.append({"fold":fold,"task":task,**entry})
                for i,(tr,q,t,target) in enumerate(rows):
                    f.write(json.dumps({"fold":fold,"protein":tr.protein,"cluster":clusters[tr.protein],"temp":tr.temp,
                                        "replica":tr.replica,"query":q.key,"task":task,"time":t,"target":target,
                                        "predictions":{n:p[i].tolist() for n,p in predictions.items()}},allow_nan=False)+"\n")
            costs[fold] = time.perf_counter()-start
            print("secondary evaluation",fold,flush=True)
    raw = RESULT/"secondary_cases.jsonl.gz"
    tmp.replace(raw)
    save(RESULT/"secondary.json",{"status":"secondary_posthoc","protocol_sha256":sha(PROTOCOL),
        "heads_sha256":meta["heads_sha256"],"scores_sha256":sha(raw),"seconds":costs,"device":str(device),
        "frozen_training":meta,"comparisons":results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        (train if args.stage=="train" else evaluate)(torch.device(args.device))


if __name__ == "__main__":
    main()
