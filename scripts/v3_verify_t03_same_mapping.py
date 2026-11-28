"""Replay one native torsion under a counterfactual second task with fixed physics."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from scripts import v3_score_t03_angular_dwell as bench


OUTPUT=bench.DEST/"same_mapping_audit.json"


def verify_group(job):
    cfg,model,bridge,rows=job
    # The substitute task keeps its own initial basin and static readout reference.
    # Only the retained physical program/history are held fixed for the intervention.
    first,second=rows
    second=second|{"layouts":first["layouts"]}
    actual,checked,_=bench.forecast_group((cfg,[first,second],model,bridge))
    if checked!=len(bench.LAYOUTS)*len(bench.METHODS)*len(cfg["seeds"]):
        raise ValueError("cross-task frozen-mapping check lost a physical path pair")
    changed=0
    for layout in bench.LAYOUTS:
        for method in bench.METHODS:
            for a,b in zip(actual[0]["layouts"][layout][method],actual[1]["layouts"][layout][method],strict=True):
                if a["physical_sha"]!=b["physical_sha"]:
                    raise ValueError("task identity reached physical generation")
                changed+=int(a["cdf"]!=b["cdf"])
    return dict(system=first["system"],replica=first["replica"],origin=first["origin"],
                queries=[first["query"],second["query"]],matched_physics=checked,changed_readouts=changed)


def run():
    cfg,_,_=bench.registered()
    bench.artifact.committed(bench.PRED)
    model=bench.joblib.load(bench.MODEL)
    bridge=bench.base.read(bench.parent.DEST/"fit.json")["readouts"]["torsion"]
    by_case=defaultdict(lambda:defaultdict(list))
    for row in bench.READZ(bench.PREFIX)["rows"]:
        by_case[row["system"],row["replica"]][row["origin"]].append(row)
    cases=[]
    missing=[]
    for key,windows in by_case.items():
        pair=next((rows for rows in windows.values() if len(rows)==2),None)
        if pair is None:
            missing.append(key)
        else:
            cases.append(pair)
    with ProcessPoolExecutor(max_workers=12) as pool:
        output=list(pool.map(verify_group,((cfg,model,bridge,rows) for rows in cases)))
    bench.WRITE(OUTPUT,dict(config=bench.DIGEST(bench.CONFIG),forecast=bench.DIGEST(bench.PRED),
        source_trajectories=len(by_case),unavailable=missing,matched_paths=sum(x["matched_physics"] for x in output),
        changed_readouts=sum(x["changed_readouts"] for x in output),cases=output))


if __name__=="__main__":
    run()
