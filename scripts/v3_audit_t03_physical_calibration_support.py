"""Check where the calibrated physical hazard can change a frozen T03 path."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v3_calibrate_t03_physical_paths as run


OUTPUT=run.DEST/"intervention_support.json"


def audit(verify=False):
    cfg,p=run.registered(),run.checked()
    run.artifact.committed(run.RAW)
    factors=run.base.read(run.CHOICE)["choices"]
    if factors["base"]!=factors["uniform"] or factors["conditional"][1:]!=[1.,1.]:
        raise ValueError("this support audit is specific to the frozen lower-bound-only intervention")
    archived={run.parent.key(r):r for r in run.readz(run.RAW)}
    inputs={run.parent.key(r):r for r in run.readz(run.old.previous.PREFIX)["rows"]}
    counts=defaultdict(lambda:[0,0,0])
    direct=run.LAYOUTS[0]
    strata=defaultdict(list)
    for row in p["rows"]:
        window=run.parent.key(row)
        raw,prefix=archived.pop(window),inputs.pop(window)
        for l,arms in row["layouts"].items():
            sector=run.old.phase.physical_states(prefix["layouts"][l]["history"])
            affected=bool(sector[-1]!=run.old.phase.GAP and np.all(sector==sector[-1]))
            changed=sum(a["physical_sha"]!=b["physical_sha"] for a,b in zip(arms["base"],arms["conditional"],strict=True))
            if arms["uniform"]!=arms["base"] or (not affected and arms["conditional"]!=arms["base"]):
                raise ValueError("physical hazard intervention changed paths outside its declared support")
            cell=counts[row["track"],l,affected]
            cell[0]+=1
            cell[1]+=len(arms["base"])
            cell[2]+=changed
            if l==direct:
                z=raw["scores"][l]
                values=[float(np.mean(z[a][m])) for a in ("base","conditional") for m in ("all","prob49")]
                strata[row["track"],affected].append((row["cluster"],values+[raw["onset"] is not None]))
    if archived or inputs:
        raise ValueError("physical intervention audit lost original evaluation windows")
    out={}
    for t in cfg["rollout"]["tracks"]:
        out[t]={}
        for l in run.LAYOUTS:
            out[t][l]={}
            for flag in (False,True):
                n,files,changed=counts[t,l,flag]
                detail=dict(windows=n,path_groups=files,changed_path_groups=changed)
                if l==direct:
                    samples=run.artifact.support.equal_clusters(strata[t,flag])
                    detail.update(means=dict(zip(("base_brier","base_terminal","adjusted_brier","adjusted_terminal",
                                                  "observed_terminal"), samples.mean(0).tolist(), strict=True)))
                out[t][l]["within_support" if flag else "outside_support"]=detail
    result=dict(forecast=run.digest(run.PRED),scores=run.digest(run.RAW),source=run.digest(Path(__file__)),
        description="A path can be affected only while it has a lower-bound core age. After any first departure "
                    "the signed state turns positive and never re-enters the adjusted class. The audit checks full "
                    "path, readout and CDF equality in all windows outside this initial support.",
        tracks=out)
    if verify:
        if run.base.read(OUTPUT)!=result:
            raise ValueError("intervention support audit did not replay")
    else:
        run.write(OUTPUT,result)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
