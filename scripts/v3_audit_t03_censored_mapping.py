"""Replay identical T03 residence physics under a second task readout."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import v3_score_t03_censored_dwell as run


def pair(job):
    cfg, models, bridge, rows = job
    a,b = rows
    second = b | {"layouts":a["layouts"]}
    forecasts, checked, _ = run.forecast_group((cfg,(a,second),models,bridge))
    expected = len(run.LAYOUTS)*len(run.ARMS)*len(cfg["seeds"])
    if checked != expected:
        raise ValueError("T03 same-mapping test failed to exercise every declared arm")
    left,right = (r["layouts"] for r in forecasts)
    changes = sum(x["cdf"]!=y["cdf"] for mapping in run.LAYOUTS for arm in run.ARMS
                  for x,y in zip(left[mapping][arm],right[mapping][arm],strict=True))
    return dict(identity=[a[k] for k in ("system","replica","origin")], queries=[a["query"],b["query"]],
                exact_physical_paths=checked, different_task_readouts=changes)


def audit():
    cfg = run.registered()
    run.checked()
    models=run.load_models()
    bridge=run.base.read(run.parent.DEST/"fit.json")["readouts"]["torsion"]
    groups=defaultdict(lambda:defaultdict(list))
    for row in run.readz(run.previous.PREFIX)["rows"]:
        groups[row["system"],row["replica"]][row["origin"]].append(row)
    cases,missing=[],[]
    for key,windows in groups.items():
        entries = next((rows for rows in windows.values() if len(rows)==2),None)
        if entries is None:
            missing.append(list(key))
        else:
            cases.append(entries)
    with ProcessPoolExecutor(max_workers=12) as pool:
        output=list(pool.map(pair,((cfg["rollout"],models,bridge,r) for r in cases)))
    run.write(run.DEST/"same_mapping_audit.json",dict(forecast=run.digest(run.PRED),source=run.digest(Path(__file__)),
        trajectories=len(groups),missing=missing,matched_paths=sum(x["exact_physical_paths"] for x in output),
        different_task_readouts=sum(x["different_task_readouts"] for x in output),cases=output))


if __name__=="__main__":
    audit()
