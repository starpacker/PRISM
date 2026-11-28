"""Separate R1 outcome-aware candidate headroom from finite Monte Carlo seed selection noise."""
import gzip
from pathlib import Path
import numpy as np
from scripts import v2_benchmark_atlas_second_add as study
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


def main():
    matched=study.read_gzip(study.DEST/"oof.json.gz")
    singles={controls._window_key(r):r for r in study.read_gzip(base.DEST/"oof.json.gz")}
    items,compact=[],[]
    for r in matched:
        old=singles[controls._window_key(r)]
        scores={a:np.asarray(old["action_scores"][a]) for a in study.SINGLE}|{a:np.asarray(z) for a,z in r["scores"].items()}
        seeds={len(z) for z in scores.values()}
        if seeds!={3}:
            raise ValueError("hold one of exactly three registered seeds fixed")
        scores_per_seed=[]
        actions=[]
        for held in range(3):
            choose=np.arange(3)!=held
            estimated={a:-float(np.mean(vals[choose])) for a,vals in scores.items()}
            one={a:estimated[a] for a in study.SINGLE}
            pair={a:estimated[a] for a in r["scores"]}
            greedy,joint=study.decide(one,pair)
            best_single=max(one,key=one.get)
            best_pair=max(pair,key=pair.get) if pair else None
            route=dict(target_long="target_long",oracle_single=best_single,oracle_greedy=greedy,
                       oracle_joint=joint,oracle_pair_or_target=best_pair or "target_long")
            actions.append(dict(held_seed_index=held,**route))
            scores_per_seed.append({m:float(scores[a][held]) for m,a in route.items()})
        merged=dict(r,scored={a:float(np.mean([d[a] for d in scores_per_seed])) for a in scores_per_seed[0]})
        items.append(merged)
        compact.append(dict(track=r["track"],system=r["system"],query=r["query"],origin=r["origin"],
                     family=r["family"],routes=actions,held_seed_scores=scores_per_seed))
    summary=study.summarize(items,True)
    # The held-seed selection produces three choices per training window. Those are stored individually.
    for families in summary.values():
        for scopes in families.values():
            for output in scopes.values():
                output.pop("actions",None)
                output.pop("path_change_joint_greedy",None)
    study.write_gzip("r1_hold_seed.raw.json.gz",compact)
    coverage._write(study.DEST/"r1_hold_seed.summary.json",dict(interpretation="Exploratory R1 outcome-aware diagnostics. "
        "Select spatial programs by the observed future and scores from two registered path seeds, score with the third, rotate all 3. "
        "The held-out seed reduces Monte Carlo selection bias; the real future outcome is shared.",
        source_sha256=coverage._digest(Path(__file__)),parents={str(p):coverage._digest(p) for p in
             (study.DEST/"oof.json.gz",base.DEST/"oof.json.gz",study.DEST/"r1_hold_seed.raw.json.gz")},by_track=summary))


if __name__=="__main__":
    main()
