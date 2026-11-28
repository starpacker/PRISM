"""Independently verify native propagation continuity, identities and two-draw CRPS."""
import hashlib
import json
from math import dist
from pathlib import Path

import h5py
import numpy as np

from prism.v2.relational_dynamics import generate_paths, load_model
from scripts.v2_bioemu2_distance_control import DEST,REL,TRAIN_SEEDS,digest,save


def two_draw_score(a,b,truth):
    return (abs(a-truth)+abs(b-truth))/2.-abs(a-b)/4.


def main():
    cfg=json.loads((DEST/"config.json").read_text())
    rpt=json.loads((DEST/"comparison.json").read_text())
    pred=json.loads((DEST/"prism_forecast.json").read_text())["rows"]
    scores={(r["system"],r["origin"],r["query"]):r for r in rpt["per_query"]}
    kernels={s:load_model(REL/f"seed_{s}.json") for s in TRAIN_SEEDS}
    max_diff=0.; max_path=0.; checks=0; seeds=0; native_steps=0; matches=0
    for ci,c in enumerate(cfg["cases"]):
        system=c["system"]
        n=json.loads((DEST/(system+"_native.json")).read_text())
        with np.load(DEST/(system+"_anchors.npz")) as f:
            orig=f["coords_angstrom"]; pos=f["native_ca"]; ids=f["origins"]
            top=f["source_records"]
        mapped=np.array(n["indices"])
        ca=np.array(n["ca"])
        if not np.array_equal(mapped[ca],pos) or not all(top[i][12:16].strip()=="CA" for i in mapped[ca]):
            raise ValueError("native heavy-atom map does not recover the same C-alpha chain")
        state=np.array(np.repeat(orig[:,mapped]/10.,2,axis=0),dtype=np.float32)
        fields=[]
        for s in n["steps"]:
            f=DEST/f"{system}_step_{s['step']:02d}.npz"
            with np.load(f) as z:
                if z["initial_sha256"].item()!=hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest():
                    raise ValueError("native path chain broke between two consecutive lags")
                state=z["xyz_nm"]
                if z["seed"].item()!=s["seed"] or state.shape!=(4,len(mapped),3) or not np.isfinite(state).all():
                    raise ValueError("wrong ensemble, seed or coordinates")
                fields.append(state[:,ca,:].astype(float))
                native_steps+=len(state)
        with h5py.File(c["path"],"r") as native:
            ds=native[system]["320"]["0"]["coords"]
            for oi,t0 in enumerate(ids):
                if not np.array_equal(ds[t0],orig[oi]):raise ValueError("initial anchor differs from original source")
                truth=(ds[t0+1:t0+11]/10.).astype(float)
                for q,(frac1,frac2) in enumerate(cfg["pairs"]):
                    x,y=((len(ca)-1)*a//b for a,b in (frac1,frac2))
                    key=(system,int(t0),q)
                    case=next(r for r in pred if (r["system"],r["origin"],r["query"])==key)
                    real=np.array([dist(frame[pos[x]],frame[pos[y]]) for frame in truth])
                    matches+=len(real)
                    target=dist((orig[oi,pos[x]]/10.).astype(float),(orig[oi,pos[y]]/10.).astype(float))
                    if not np.allclose(real,scores[key]["future_nm"],rtol=0,atol=1e-12):raise ValueError("native truth mismatch")
                    bio=np.array([[dist(z[2*oi+k,x],z[2*oi+k,y]) for z in fields] for k in range(2)])
                    values={"bioemu2":bio,"persistence":np.full((2,10),target)}
                    for ts,m in kernels.items():
                        seed=20270120+ci*1000+int(t0)*10+q
                        path=generate_paths(m,("distance",),([case["start_nm"]],),[case["start_nm"]],
                                            seed=seed,draws=2,steps=100)[0,:,9::10,0]
                        max_path=max(max_path,float(np.max(np.abs(path-case["arms"][str(ts)]["paths"]))))
                        values[str(ts)]=path
                        seeds+=1
                    for method,(a,b) in values.items():
                        score=float(np.mean(two_draw_score(a,b,real)))
                        max_diff=max(max_diff,abs(score-scores[key]["scores"][method]))
                        checks+=1
    if max_path>1e-12 or max_diff>1e-12:
        raise ValueError(f"independent physical path or score discrepancy: {max_path}, {max_diff}")
    save(DEST/"audit.json",dict(native_path_transitions=native_steps,exact_reference_values=matches,
         prism_seeded_generated_sets=seeds,window_scores=checks,max_path_delta=max_path,max_crps_delta=max_diff,
         comparison_sha256=digest(DEST/"comparison.json"),code_sha256=digest(Path(__file__)),failures=[]))


if __name__=="__main__":
    main()
