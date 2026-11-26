"""Diagnose the frozen representation by fitting matched-history direct experts."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.evaluate_regime_secondary import REGISTRY, read_development, load_weights
from scripts.regime_confirmation import paired_tasks
from scripts.refine_atom_alignment import static_metadata
from scripts.summarize_regime_rollout import key, read
from scripts.train_mixture_calibration import GeometryModel, RESULT, RUN, SOURCE, encode
from scripts.train_relational_rollout import STORE


def features(encoding):
    history=encoding.history.flatten(1).cpu().numpy()
    return np.column_stack((history,encoding.temp.cpu().numpy(),encoding.time.cpu().numpy()))


def fit(inputs, labels, task):
    options=dict(max_iter=95,max_leaf_nodes=15,early_stopping=False,
                 l2_regularization=4.,random_state=26113799)
    if task not in ex.CONT:
        return [HistGradientBoostingClassifier(**options).fit(inputs,labels)]
    return [HistGradientBoostingRegressor(loss="quantile",quantile=q,**options).fit(inputs,labels)
            for q in (np.arange(8)+.5)/8.]


def predict(models, inputs, task):
    if task not in ex.CONT:
        return models[0].predict_proba(inputs)[:,1,None]
    return np.column_stack([m.predict(inputs) for m in models])


def score(examples, predictions, reference, reference_field, specs):
    records=defaultdict(lambda:defaultdict(list))
    groups={r["system"]:r["cluster"] for r in specs}
    rows=[]
    matched=[]
    for arm, values in predictions.items():
        model=[]
        competitor=[]
        for (tr,q,t,y),score in zip(examples,values,strict=True):
            case=dict(protein=tr.protein,replica=tr.replica,temp=tr.temp,origin=t,
                      task=q.task,query=q.key,target=y)
            target=reference[key(case)]
            if abs(y-target["target"])>1.e-12:
                raise ValueError("Mismatched direct-probe outcome")
            model.append(score)
            competitor.append(target[reference_field])
            rows.append(dict(**case,seed=arm,score=float(score),expert=float(competitor[-1])))
        matched.append(model)
    ids=[(tr.protein,groups[tr.protein],q.task,y) for tr,q,_,y in examples]
    result=paired_tasks(ids,np.mean(matched,axis=0),competitor,draws_seed=26113960)
    return result,rows


def main():
    torch.set_num_threads(1)
    started=time.monotonic()
    new=json.loads((RUN/"protocol.json").read_text())
    old=json.loads((STORE/"protocol.json").read_text())
    if new["split_sha256"]!=ex.sha(ex.MANIFEST) or new["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Representation protocol no longer matches frozen cohorts")
    manifest=json.loads(REGISTRY.read_text())
    all_train=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[all_train[j] for j in new["training_indexes"]]
    del all_train
    tests=dict(primary=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),
               secondary=ex.cases(read_development(manifest)))
    for r in (train,*tests.values()):
        static_metadata(r)
    cfg=new["cfg"]
    measurements=defaultdict(dict)
    for seed in cfg["seeds"]:
        checkpoint=load_weights(SOURCE/f"geometry_utility_{seed}.pt","cuda:0")
        net=GeometryModel(old["config"]).to("cuda:0").eval()
        net.load_state_dict(checkpoint["model"])
        features_train=features(encode(net,train,"cuda:0",cfg))
        train_y=np.array([r[3] for r in train])
        train_q=np.array([r[1].task for r in train])
        fitted={task:fit(features_train[train_q==task],train_y[train_q==task],task) for task in range(10)}
        for name,examples in tests.items():
            x=features(encode(net,examples,"cuda:0",cfg))
            out=np.empty(len(examples))
            y=np.array([r[3] for r in examples])
            task_index=np.array([r[1].task for r in examples])
            for task,expert in fitted.items():
                group=task_index==task
                out[group]=ex.score(predict(expert,x[group],task),y[group],task_index[group])
            measurements[name][seed]=out
            print(name,seed,len(examples),flush=True)
    reference=Path("results/regime_rollout")
    controls={
        "primary":(reference/"locked_specialists_dev.jsonl.gz","score",ex.REG["folds"]["validation"]),
        "secondary":(reference/"secondary_development/matched_scores.jsonl.gz","comparator",manifest["validation"]),
    }
    results={}
    for name,examples in tests.items():
        path, field, specs=controls[name]
        scores,rows=score(examples,measurements[name],read(path),field,specs)
        raw=RESULT/f"latent_probe_{name}.jsonl.gz"
        with gzip.open(raw,"wt") as stream:
            for row in rows:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
        results[name]=dict(comparison=scores,rows=len(examples),raw_sha256=ex.sha(raw))
        print(name,{q:round(v["contender"],5) for q,v in scores.items()},flush=True)
    ex.save(RESULT/"latent_probe.json",dict(scope="development only; task-specific diagnostic",
            history_ns=2,horizon_ns=16,training=len(train),results=results,seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
