"""Probe whether frozen legal history predicts event timing without a generator."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from prism.regime_rollout import CONTINUOUS, first_dwell, regime_labels
from scripts import run_atom_alignment as ex
from scripts.audit_coherent_regime import restore
from scripts.audit_edge_projection import encode
from scripts.audit_mixture_bottleneck import features
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.train_coherent_regime import MIXTURE_SOURCE, RESULT, RUN


LEADS=(7,12,16)


@torch.inference_mode()
def summarize_input(model,stats,rows,protocol,device):
    data=encode(model,rows,device,protocol["study"])
    labels=regime_labels(data.truth,data.task,stats[data.task,1,0]).cpu().numpy()
    onset=first_dwell(data.truth,data.task).cpu().numpy()
    return features(data),labels,onset


def main():
    started=time.monotonic()
    torch.set_num_threads(1)
    protocol=json.loads((RUN/"protocol.json").read_text())
    registry=json.loads(REGISTRY.read_text())
    base=MIXTURE_SOURCE/"protocol.json"
    if protocol["train_protocol_sha256"]!=ex.sha(base) or ex.sha(REGISTRY)!=protocol["secondary_sha256"]:
        raise ValueError("Changed data for confirmation probe")
    raw=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[raw[i] for i in json.loads(base.read_text())["training_indexes"] if raw[i][1].task not in CONTINUOUS]
    del raw
    dev=[r for r in ex.cases(read_development(registry)) if r[1].task not in CONTINUOUS]
    static_metadata(train)
    static_metadata(dev)
    qt,qd=[np.asarray([r[1].task for r in x]) for x in (train,dev)]
    cluster={r["system"]:r["cluster"] for r in registry["validation"]}
    path=RESULT/"timing_probe.jsonl.gz"
    summary={}
    counts={}
    with gzip.open(path,"wt") as f:
        for seed in protocol["cfg"]["seeds"]:
            model,stats=restore("source",seed,"cuda:0")
            x_train,y_train,_=summarize_input(model,stats,train,protocol,"cuda:0")
            x_dev,y_dev,onset=summarize_input(model,stats,dev,protocol,"cuda:0")
            accounting=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            for q in sorted(set(qt)):
                t=qt==q
                d=qd==q
                predictor=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=12,
                    l2_regularization=3.,early_stopping=False,random_state=26118378)
                predictor.fit(x_train[t],y_train[t])
                probability=np.zeros((int(d.sum()),4))
                probability[:,predictor.classes_]=predictor.predict_proba(x_dev[d])
                cdf=probability[:,1:].cumsum(1)
                actual=(onset[d,None]>0)&(onset[d,None]+2<=np.asarray(LEADS))
                loss=(cdf-actual)**2
                counts[int(q)]=np.bincount(y_train[t],minlength=4).tolist()
                choices=[row for row,b in zip(dev,d,strict=True) if b]
                for i,(tr,query,origin,_) in enumerate(choices):
                    accounting[int(q)][cluster[tr.protein]][tr.protein].append(
                        np.concatenate((loss[i],cdf[i],actual[i])))
                    f.write(json.dumps(dict(seed=seed,protein=tr.protein,query=query.key,task=int(q),
                        replica=tr.replica,temp=tr.temp,origin=origin,true_mode=int(y_dev[d][i]),
                        prediction_mode=probability[i].tolist(),brier=loss[i].tolist()),allow_nan=False)+"\n")
            summary[seed]={q:np.mean([np.mean([np.mean(v,axis=0) for v in ps.values()],axis=0)
                                       for ps in clusters.values()],axis=0)
                           for q,clusters in accounting.items()}
            print(seed,"timing probe",round(time.monotonic()-started,1),flush=True)
    evidence={}
    for q in counts:
        b,p,a=np.mean([out[q] for out in summary.values()],axis=0).reshape(3,len(LEADS))
        evidence[q]=dict(brier=b.tolist(),generated_cdf=p.tolist(),true_cdf=a.tolist())
    ex.save(RESULT/"timing_probe.json",dict(scope="48-domain direct timing diagnostic",history_ns=2,
        leads_ns=LEADS,rows=len(dev),train_rows=len(train),train_mode_counts=counts,
        sha256=ex.sha(path),seconds=time.monotonic()-started,scores=evidence))


if __name__=="__main__":
    main()
