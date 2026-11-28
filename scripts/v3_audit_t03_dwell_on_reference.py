"""Score one-step physical hazards on native states, separately from free rollouts."""

from argparse import ArgumentParser

import numpy as np

from scripts import v3_score_t03_angular_dwell as run


OUTPUT=run.DEST/"one_step_reference_audit.json"


def summarize(cfg,rows):
    keys=("hazard","phase_single","reset_age")
    result={}
    for track in cfg["tracks"]:
        masked=[r for r in rows if r["track"]==track]
        groups=np.asarray([r["cluster"] for r in masked])
        age=np.asarray([r["age"] for r in masked])
        truth=np.asarray([r["changed"] for r in masked])
        current=np.asarray([r["current"] for r in masked])
        probability={a:np.asarray([q[a] for q in masked]) for a in keys}
        for label,keep in (("all",np.full_like(truth,True,dtype=bool)),("core_age_1_3",(current<3)&(age<=3)),
                           ("core_age_4_10",(current<3)&(age>=4)&(age<=10)),("core_age_11_plus",(current<3)&(age>=11)),
                           ("gap",current==3)):
            ids=np.flatnonzero(keep)
            def aggregate(values):
                return float(run.artifact.support.equal_clusters((groups[j],values[j]) for j in ids).mean())
            result[f"{track}/{label}"]=dict(transitions=len(ids),clusters=len(set(groups[ids])),
                realized=aggregate(truth),expected={a:aggregate(p) for a,p in probability.items()},
                brier={a:aggregate((p-truth)**2) for a,p in probability.items()})
    return result


def audit(gap_only=False):
    cfg,_,_=run.registered()
    run.artifact.committed(run.PRED)
    prefix=run.READZ(run.PREFIX)["rows"]
    target={run.parent.key(r):r for r in run.READZ(run.parent.REFERENCE/"raw.json.gz")["rows"]}
    fit=run.joblib.load(run.MODEL)
    path,predictions=OUTPUT,run.PRED
    if gap_only:
        from scripts import v3_score_t03_gap_hazard as gap

        gap.registered()
        run.artifact.committed(gap.PRED)
        fit=gap.expanded_model()
        path,predictions=gap.DEST/"one_step_gap_audit.json",gap.PRED
    old=run.joblib.load(run.earlier.MODEL)["phase_single"]
    parameters=dict(age_cap=cfg["age_cap"],decay=cfg["decay"])
    history=np.asarray([r["layouts"]["direct_chi1"]["history"] for r in prefix])
    static=np.asarray([r["layouts"]["direct_chi1"]["static"] for r in prefix])
    family=np.asarray([r["layouts"]["direct_chi1"]["family"] for r in prefix])
    future=np.asarray([target[run.parent.key(r)]["future_rad"] for r in prefix])
    state=run.dwell.initialize(history,**parameters)
    actual=np.hstack((history[:,-3:],future))
    summary=[]
    for lead in range(cfg["horizon"]):
        current=run.phase.physical_states(state[:,0])
        theta=future[:,lead]
        changed=run.phase.physical_states(theta)!=current
        x=run.dwell.features(state,static,family)
        baseline=old.predict_proba(run.phase.phase_features(actual[:,lead:lead+3],static,family))
        p=fit["hazard"].predict_proba(x)[:,1]
        reset=state.copy()
        reset[:,1]=1.
        replacement=fit["hazard"].predict_proba(run.dwell.features(reset,static,family))[:,1]
        rows=zip(prefix,state[:,1],current,changed,p,1.-baseline[np.arange(len(current)),current],replacement,strict=True)
        summary.extend(dict(cluster=r["cluster"],track=r["track"],age=a,current=c,changed=y,
                            hazard=h,phase_single=b,reset_age=s) for r,a,c,y,h,b,s in rows)
        state=run.dwell.update(state,theta,**parameters)
    run.WRITE(path,dict(contract="Native teacher-forced one-step check; future angles enter this evaluator after the "
                          "free paths are sealed. No forecasts, parameters, or ranking decisions use these values.",
        predictions=run.DIGEST(predictions),rows=len(summary),results=summarize(cfg,summary)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--gap-only",action="store_true")
    audit(parser.parse_args().gap_only)
