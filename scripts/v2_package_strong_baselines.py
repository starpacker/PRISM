"""Freeze immutable target-only native baseline weights, with one matched-H chi1 R1 refit."""
from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import traceback

import joblib
import numpy as np
import sklearn
import torch

from prism.v2 import dynamics
from prism.v2.strong_baselines import FAMILY_METHODS,SCHEMA,T11_SCALE_NM
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask_rolling as rolling
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_train_atlas_neural_memory as neural
from scripts import v2_train_relational_dynamics as one

BASE=Path("results/benchmark")
DEST=BASE/"atlas_strong_baselines_v1"
JOINT=BASE/"atlas_multitask_foldwise_t11_v1.fit.json"
SMALL=BASE/"atlas_joint_retention_v1/fit.json"
TYPED=BASE/"atlas_shared_noise_v1/fit.json"
PARENT=BASE/"atlas_neural_memory_eval_v1"
SIDE=BASE/"atlas_t03_rotamer_v1"
CTX=BASE/"atlas_t03_context_v1"
HGB4=BASE/"atlas_t04_contact_memory_probe_v1.fit.joblib"
HGB4CFG=BASE/"atlas_t04_contact_memory_probe_v1.config.json"
HGB11=BASE/"atlas_t11_onset_memory_v1.direct.joblib"
HGB11FIT=BASE/"atlas_t11_onset_memory_v1.fit.json"
NET=BASE/"atlas_neural_memory_v1"
KEYS=("mean","scale","coef","noise")


def sources():
    files=(JOINT,SMALL,TYPED,SIDE/"config.json",SIDE/"fit.json",SIDE/"direct.joblib",CTX/"fit.joblib",HGB4,HGB4CFG,
        HGB11,HGB11FIT,one.DEST/"training_sources.json",one.DEST/"config.json",one.PROTOCOL,one.CANONICAL,
        NET/"config.json",NET/"training.json",*(NET/f"four_multi_{s}.pt" for s in one.SEEDS),
        *(NET/f"seed_{s}.json" for s in one.SEEDS),Path("prism/v2/strong_baselines.py"),Path(__file__),
        Path("prism/v2/streaming_memory.py"),Path("prism/v2/volatility_memory.py"),Path("prism/v2/dynamics.py"),
        Path("prism/v2/neural_memory.py"),Path("prism/v2/query_projector.py"),Path("prism/v2/operators.py"))
    return {str(p):one.digest(p) for p in files}


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError(DEST/"config.json")
    cases=one.training_registration()
    t11=one.read(one.PROTOCOL)["t11_protocol"]
    if t11["event"]["training_scale_nm"]!=T11_SCALE_NM:
        raise ValueError("T11 training size scale differs")
    one.save(DEST/"config.json",dict(schema=SCHEMA,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        files=sources(),R1=[{k:c[k] for k in ("cluster","system","seq_hash","replica","xtc","xtc_stat","pdb_sha256")} for c in cases],
        methods=FAMILY_METHODS,clock_ns=.1,observed_ns=2.,horizon_ns=5.,extra_fit="T03 VAR3 only; same 60 R1 chi1 sites and exact same one-step response times/stride/ridge as T03 VAR21. Refit VAR21 too and compare with parent before accepting.",
        development="complete original 962 common origins in each T02/T04/T11 plus 2961 chi1 risk windows; use original MC identities and compare the frozen legacy scores or CDFs. Sample a genuinely new native validation PDB separately. No prospective confirmation trajectories.",
        deployed_inputs="static PDB and TaskSpec for named physical support, original observed raw radians or nm; caller may supply explicit independent innovations or seed. No protein ID in predictors.",
        direct_scope="T04 fixed 0.8 nm and two-frame dwell; T03 original static chi1 and three registered cores; T11 original R1-trained size-dependent threshold and 0.2 ns dwell. Excludes ratios, new clocks and thresholds outside those learned.",
        comparison="fixed score and direct based on target only. Learned spatial STOP/rank and non-target auxiliaries need extra observed channels and a separate Projector package."))


def restore_var(s):
    return dynamics.TokenDynamics(s["history"],*(np.asarray(s[k]) for k in KEYS),s.get("ridge",controls.RIDGE))


def side_fit():
    src=one.read(one.DEST/"training_sources.json")
    side=one.read(SIDE/"config.json")
    root=one.DEST/"r1_traces.npz"
    if one.digest(root)!=src["data_sha256"]:
        raise ValueError("R1 physical archive changed")
    sources={c["system"]:c for c in src["cases"]}
    data=[]
    with np.load(root) as arrays:
        for c in side["cases"]:
            if c["track"]!="train":
                continue
            if c["replica"]!=1:
                raise ValueError("side-chain fit must use R1 only")
            info=sources[c["system"]]
            for q in c["queries"]:
                entry=next(r for r in info["queries"] if r["id"]==q["id"])
                x,y=dynamics.make_windows(controls.encode("T02",arrays[c["system"]][entry["target"]]),21)
                data.append((x[::controls.FIT_HOP],y[::controls.FIT_HOP]))
    x,y=(np.concatenate(pair) for pair in zip(*data,strict=True))
    full=dynamics.TokenDynamics.fit(x,y,ridge=controls.RIDGE)
    original=restore_var(one.read(SIDE/"fit.json")["var"])
    err=max(float(np.max(np.abs(getattr(original,k)-getattr(full,k)))) for k in KEYS)
    if err>1e-9 or len(x)!=11760 or len(data)!=60:
        raise ValueError(f"chi1 matched-time fit failed to reproduce VAR21, error {err}")
    return dynamics.TokenDynamics.fit(x[:,-3:],y,ridge=controls.RIDGE),dict(inputs=len(x),sites=len(data),var21_max_parameter_error=err)


def build():
    cfg=one.read(DEST/"config.json")
    if cfg["files"]!=sources():
        raise ValueError("changed baseline parents")
    if (DEST/"models.joblib").exists():
        raise FileExistsError("strong baseline weights already sealed")
    tic=perf_counter()
    joint=one.read(JOINT)
    small=one.read(SMALL)["models"]
    side=one.read(SIDE/"fit.json")
    typed=one.read(TYPED)
    hgb4=joblib.load(HGB4)
    hgb11=joblib.load(HGB11)
    unit={}
    for grp in ("phi","psi","distance","gyration"):
        unit[grp,"var21"]=restore_var(joint["var"][grp])
        unit[grp,"same_h_var"]=restore_var(small[grp+"/target_long"])
    for grp in ("distance","gyration"):
        unit[grp,"rolling_target"]=rolling.restore_route(joint["models"][grp+":target"],controls.RIDGE)
    unit["gyration","linear_typed_noise"]=rolling.restore_route(typed["parameters"]["T11/shared_drift_family_noise"]["state"],controls.RIDGE)
    unit["chi1","var21"]=restore_var(side["var"])
    unit["chi1","target_ema"]=joblib.load(CTX/"fit.joblib")["models"]["target_ema"]
    tick=perf_counter()
    unit["chi1","same_h_var"],extra=side_fit()
    extra["elapsed_s"]=perf_counter()-tick
    models,norms=neural.load_ensemble(NET)
    decoder={f"four_multi_{s}":models["four_multi",s] for s in one.SEEDS}
    direct={("T04",a):hgb4[a] for a in ("hgb_ema_rms3","direct_hgb")}
    direct.update({("T11",a):hgb11[a] for a in ("hgb21_cdf","hgb3_cdf")})
    direct["T03","direct_hgb"]=joblib.load(SIDE/"direct.joblib")
    weights=dict(generators=unit,direct=direct,decays=dict(T04=one.read(HGB4CFG)["decay"],
        T11=one.read(HGB11FIT)["models"]["gyration:target_stream"]["decay"]),typed_norms=typed["normalizations"],
        neural=decoder,neural_norms=norms)
    out=DEST/"models.joblib"
    tmp=DEST/"models.joblib.tmp"
    joblib.dump(weights,tmp,compress=3)
    tmp.replace(out)
    cost={}
    group={"T02":"phi","T03":"chi1","T04":"distance","T11":"gyration"}
    for f,names in FAMILY_METHODS.items():
        for a in names:
            d=2 if f in ("T02","T03") else 1
            model=unit.get((group[f],a))
            if isinstance(model,dynamics.TokenDynamics):
                h=model.history
                scalars=h*d
            elif model is not None:
                h=model.observed_frames if hasattr(model,"observed_frames") else model.base.observed_frames
                scalars=int(model.cached_scalars)
            else:
                h=21
                scalars=(2*d if a.startswith("four_multi_") else 0)
            if f=="T11" and a=="linear_typed_noise":
                scalars=2
            cost[f+"/"+a]=dict(retained_input_frames=h,persistent_generated_scalars=scalars,
                persistent_bytes=8*scalars,encoded_width=d,kind="physical_rollout" if scalars else "direct",
                direct_feature_count=(None if scalars else 13 if f=="T03" else 22 if a=="hgb21_cdf" else 4 if a=="hgb3_cdf" else 21 if a=="direct_hgb" else 3))
    one.save(DEST/"manifest.json",dict(schema=SCHEMA,model_file=out.name,model_sha256=one.digest(out),bytes=out.stat().st_size,
        parents=cfg["files"],config_sha256=one.digest(DEST/"config.json"),extra_fit=extra,train_clusters=[c["cluster"] for c in cfg["R1"]],
        costs=cost,decays=weights["decays"],typed_norms=weights["typed_norms"],neural_norms=weights["neural_norms"],
        physical_normalization="T02/T03 native sin/cos; T04 log nm; T11 log(Rg / original size threshold); per-model R1 centering/scales stored in transition. Direct HGB as originally trained.",
        first_passage="T04 terminal probability; T03/T11 CDF from possible onset leads 1..49. Direct methods have zero rollout cache and positive observation, feature and prediction cost.",
        seconds=perf_counter()-tic,software=dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=str(torch.__version__),
        joblib=joblib.__version__,python=platform.python_version()),failures=[]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","build"))
    a=p.parse_args()
    try:
        (freeze if a.stage=="freeze" else build)()
    except Exception:
        if DEST.exists():
            one.save(DEST/(a.stage+".failure.json"),dict(traceback=traceback.format_exc()))
        raise
