"""Cross-check R1 calibration with utility normalization learned anew inside every critic split."""
from pathlib import Path
from time import perf_counter
import numpy as np
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_open_relational_projector as study
from scripts import v2_train_progressive_projector as trainer


def normalize(rows):
    scales={}
    for family in base.FAMILIES:
        selected=[r for r in rows if r["identity"]["family"]==family]
        scales[family]=max(float(np.average([r["loss"]["target"] for r in selected],weights=trainer.weights(selected))),1e-12)
    normalized=[dict(r,features=[dict(e,gain=e["raw_gain"]/scales[r["identity"]["family"]]) for e in r["features"]]) for r in rows]
    return normalized,scales


def strict_policy(rows):
    normalized,scales=normalize(rows)
    saved=trainer.fit(normalized)
    held=[]
    for fold in sorted({r["fold"] for r in rows}):
        remaining,inner_scales=normalize([r for r in rows if r["fold"]!=fold])
        state=trainer.fit(remaining)
        held.extend(trainer.predict([r for r in rows if r["fold"]==fold],state))
    saved["thresholds"],grid=trainer.calibrated(held,scales)
    return study.versioned(saved),scales


def main():
    tick=perf_counter()
    parent=base.read(study.OUT/"fit.json")
    rows=[r for f in sorted((study.OUT/"jobs").glob("*.json.gz")) for r in second.read_gzip(f)["rows"]]
    fold_scales={}
    result={}
    for label,records in (("policy",rows),("static_policy",study.static_rows(rows))):
        state,scales=strict_policy(records)
        if state["support"]!=parent[label]["support"] or state["models"]!=parent[label]["models"]:
            raise ValueError("full R1 feature statistics or final utility coefficients changed")
        temp=study.ProgressiveProjector.from_state(state)
        result[label]=state
        held_results=[]
        for f in range(5):
            train=[r for r in records if r["fold"]!=f]
            hold=[r for r in records if r["fold"]==f]
            local,local_scales=strict_policy(train)
            fold_scales[str(f)]=local_scales
            prior=parent["fold_controls"][str(f)][label]
            for (r,g),(_,previous) in zip(trainer.predict(hold,local),trainer.predict(hold,prior),strict=True):
                actual=trainer.route(g,local["thresholds"])[0]
                archived=trainer.route(previous,prior["thresholds"])[0]
                held_results.append(dict(identity=r["identity"],choice=actual,previous=archived,
                     score=r["loss"][actual],original_score=r["loss"][archived],thresholds=local["thresholds"]))
        result[label+"_outer_rows"]=held_results
    coverage._write(study.OUT/"fold_scale_audit.json",dict(fit_sha256=coverage._digest(study.OUT/"fit.json"),
        code_sha256=coverage._digest(Path(__file__)),fold_scales=fold_scales,
        description="all candidate dynamics and outcome labels stay fixed; learn target loss scale only on actual critic training complement for every inner and outer refit",
        full_thresholds={k:result[k]["thresholds"] for k in ("policy","static_policy")},
        unchanged_full_deployment=all(result[k]==parent[k] for k in ("policy","static_policy")),
        outer_decision_changes={k:sum(r["choice"]!=r["previous"] for r in result[k+"_outer_rows"]) for k in ("policy","static_policy")},
        outer_rows={k:result[k+"_outer_rows"] for k in ("policy","static_policy")},seconds=perf_counter()-tick))
    print("Full deployed models including thresholds unchanged:",all(result[k]==parent[k] for k in ("policy","static_policy")),
          {k:result[k]["thresholds"] for k in ("policy","static_policy")})


if __name__=="__main__":
    main()
