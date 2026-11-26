"""Compare calibrated free trajectories on the two matched development cohorts."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.evaluate_regime_secondary import REGISTRY
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import RESULT, RUN


def mean_events(predictions, keys, expert):
    grouping=defaultdict(lambda:defaultdict(list))
    for key in keys:
        protein,task,*_=key
        if task in ex.CONT:
            continue
        fields=["event_rate","draw_dwell","true_dwell","no_event_branch_switches","no_event_branch_draws"]
        rates=np.mean([[x[key][f] for f in fields] for x in predictions],axis=0)
        grouping[task][protein].append([expert[key]["target"],*rates])
    metrics={}
    for task,cases in grouping.items():
        means=np.stack([np.mean(v,axis=0) for v in cases.values()]).mean(0)
        got,pred,dwell,true_dwell,false,branches=means
        metrics[TASKS[task]]=dict(observed_rate=got,generated_rate=pred,
            average_longest_dwell_observed=true_dwell/got if got else None,
            average_longest_dwell_generated=dwell/pred if pred else None,
            no_event_branch_switch_rate=false/branches if branches else None)
    return metrics


def summarize(cohort, protocol, specs, comparator_path, score_key, *, result_dir=RESULT):
    raw=read(comparator_path)
    cases=sorted(raw)
    clusters={r["system"]:r["cluster"] for r in specs}
    paired=[(key[0],clusters[key[0]],key[1],raw[key]["target"]) for key in cases]
    comparison=np.asarray([raw[k][score_key] for k in cases])
    result={}
    start=None
    for a in protocol["arms"]:
        paths=[]
        for seed in protocol["cfg"]["seeds"]:
            root=result_dir/f"{cohort}_{a}_{seed}"
            rows=root.with_suffix(".jsonl.gz")
            meta=json.loads(root.with_suffix(".json").read_text())
            if meta["sha256"]!=ex.sha(rows):
                raise ValueError(f"Changed prediction artifact: {rows}")
            paths.append(read(rows))
        if any(v.keys()!=raw.keys() for v in paths):
            raise ValueError("Forecasts and experts must score exactly the same windows")
        for v in paths:
            if any(abs(v[k]["target"]-raw[k]["target"])>1e-12 for k in cases):
                raise ValueError("Outcomes diverge on paired windows")
        forecasts=np.mean([[x[k]["score"] for k in cases] for x in paths],axis=0)
        if start is None:
            start=forecasts
        result[a]=dict(against_specialists=paired_tasks(paired,forecasts,comparison,draws_seed=26113818),
                      against_initial=paired_tasks(paired,forecasts,start,draws_seed=26113818),
                      event_diagnostics=mean_events(paths,cases,raw),rows=len(cases))
    return result


def main():
    protocol=json.loads((RUN/"protocol.json").read_text())
    evidence=Path("results/regime_rollout")
    result={
        "primary":summarize("primary",protocol,ex.REG["folds"]["validation"],
                            evidence/"locked_specialists_dev.jsonl.gz","score"),
        "secondary":summarize("secondary",protocol,json.loads(REGISTRY.read_text())["validation"],
                              evidence/"secondary_development/matched_scores.jsonl.gz","comparator"),
    }
    ex.save(RESULT/"summary.json",dict(scope="development diagnostics",history_ns=2,horizon_ns=16,
            seed_pairs=protocol["cfg"]["seeds"],result=result))
    for cohort, arms in result.items():
        for arm,data in arms.items():
            print(cohort,arm,
                  {k:round(v["contender"],5) for k,v in data["against_specialists"].items()},flush=True)


if __name__=="__main__":
    main()
