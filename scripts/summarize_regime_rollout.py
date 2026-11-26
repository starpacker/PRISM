"""Compare two-seed regime rollouts to the locked experts on matched development rows."""

from collections import defaultdict
import gzip
import json

import numpy as np

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.regime_confirmation import paired_tasks
from scripts.train_regime_rollout import RESULT, RUN


def key(row):
    return tuple(row[name] for name in ("protein", "task", "query", "origin", "temp", "replica"))


def read(path):
    values = {}
    with gzip.open(path,"rt") as stream:
        for text in stream:
            row=json.loads(text)
            index=key(row)
            if index in values:
                raise ValueError(f"Duplicated prediction {index}")
            values[index]=row
    return values


def main():
    protocol=json.loads((RUN/"protocol.json").read_text())
    seeds=protocol["config"]["seeds"]
    experts=read(RESULT/"locked_specialists_dev.jsonl.gz")
    keys=sorted(experts)
    clusters={r["system"]:r["cluster"] for r in ex.REG["folds"]["validation"]}
    identities=[(k[0],clusters[k[0]],k[1],experts[k]["target"]) for k in keys]
    reference=[experts[k]["score"] for k in keys]
    previous=json.loads(open("results/relational_rollout/summary.json").read())["results"]["free"]
    outputs={}
    for arm in protocol["arms"]:
        forecast=[read(RESULT/f"{arm}_{seed}.jsonl.gz") for seed in seeds]
        if any(values.keys()!=experts.keys() for values in forecast):
            raise ValueError("Model and comparator evaluated different windows")
        for values in forecast:
            if any(abs(values[k]["target"]-experts[k]["target"])>1e-12 for k in keys):
                raise ValueError("Targets disagree between identical scored cases")
        averages=np.mean([[v[k]["score"] for k in keys] for v in forecast],axis=0)
        comparison=paired_tasks(identities,averages,reference,draws_seed=26112819)
        per_task=defaultdict(lambda:defaultdict(list))
        timing=defaultdict(lambda:defaultdict(list))
        for k in keys:
            row=experts[k]
            if k[1] not in ex.CONT:
                rates = [v[k]["event_rate"] for v in forecast]
                per_task[k[1]][k[0]].append([np.mean(rates),row["target"]])
                timing[k[1]][k[0]].append([v[k]["truth_onset"] for v in forecast])
        geometry=[json.loads((RESULT/f"geometry_{arm}_{seed}.json").read_text()) for seed in seeds]
        for q, name in enumerate(TASKS):
            item=comparison[name]
            item["previous_free_coupled_gle"]=previous[name]["rollout"]["coupled"][0]
            item["geometry"]={k:float(np.mean([g[str(q)][k] for g in geometry])) for k in geometry[0][str(q)]}
            if q in per_task:
                means=[np.mean(v,axis=0) for v in per_task[q].values()]
                item["generated_and_observed_event_rates"]=np.mean(means,axis=0).tolist()
        outputs[arm]=comparison
        for name,item in comparison.items():
            print(arm,name,round(item["contender"],5),round(item["comparator"],5),
                  round(item["gain"],5),item.get("generated_and_observed_event_rates"))
    ex.save(RESULT/"summary.json",dict(scope="development; familywise values are diagnostic",
            seeds=seeds,history_ns=2,lead_ns=16,windows=len(keys),results=outputs))


if __name__=="__main__":
    main()
