"""Paired, protein-weighted estimates for the relational development run."""

from collections import defaultdict
import gzip
import json

import numpy as np

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.train_relational_rollout import RESULT, STORE


def mean_ci(x, seed):
    samples = np.asarray(x, dtype=float)
    mean = samples.mean(0)
    rng = np.random.default_rng(seed)
    selected = rng.integers(len(samples), size=(10000,len(samples)))
    limits = np.quantile(samples[selected].mean(1),[.025,.975],axis=0)
    return dict(value=mean.tolist(),pointwise95=limits.T.tolist())


def main():
    p = json.loads((STORE/"protocol.json").read_text())
    seeds = p["config"]["seeds"]
    registry = ex.REG["folds"]["validation"]
    if len({r["cluster"] for r in registry}) != len(registry):
        raise ValueError("This paired summary requires one domain per sequence cluster")
    specialists = defaultdict(lambda: defaultdict(list))
    with gzip.open(RESULT / "specialist_scores.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            specialists[str(row["task"])][row["protein"]].append(row["score"])
    archived = json.loads((RESULT / "archived_baselines_validation.json").read_text())["score"]
    out = {}
    for support in p["supports"]:
        fits = [json.loads((RESULT/f"hard_{support}_{s}.json").read_text()) for s in seeds]
        physical = [json.loads((RESULT/f"{support}_{s}.json").read_text())["geometry"] for s in seeds]
        methods = fits[0]["metrics_by_protein"]
        tasks = {}
        for index,t in enumerate(TASKS):
            key = str(index)
            proteins = sorted(methods["persistent"][key])
            scores = {
                m: np.stack([[f["metrics_by_protein"][m][key][protein] for protein in proteins]
                             for f in fits]).mean(0)
                for m in methods
            }
            tasks[t] = {
                "proteins":len(proteins),
                "specialist":float(np.mean([np.mean(specialists[key][protein]) for protein in proteins])),
                "specialist_gain":mean_ci(np.asarray([np.mean(specialists[key][protein]) for protein in proteins])
                                          - scores["coupled"][:,0],26112687+index),
                "observable_history":archived["observable"][key],
                "geometry":{k:float(np.mean([g[key][k] for g in physical])) for k in physical[0][key]},
                "rollout":{m:values.mean(0).tolist() for m,values in scores.items()},
                "coupled_gain":{m:mean_ci(values-scores["coupled"],26112669+index)
                                for m,values in scores.items() if m!="coupled"},
            }
        out[support]=tasks
    payload=dict(scope="development; descriptive paired intervals; lower scores and errors are better",
                 order=["task_score", "latent_1ns", "latent_4ns", "latent_8ns","latent_16ns"],
                 seeds=seeds,results=out)
    ex.save(RESULT/"summary.json",payload)
    for support,tasks in out.items():
        print(support)
        for task, data in tasks.items():
            v=data["rollout"]
            g=data["geometry"]
            print(task,round(g["current_mae"],4),round(g["both_ca"],4),
                  " / ".join(f"{v[m][0]:.5f}" for m in ("coupled","diagonal","markov","persistent")),
                  f"latent 16: {v['coupled'][-1]:.5f}/{v['persistent'][-1]:.5f}")


if __name__=="__main__":
    main()
