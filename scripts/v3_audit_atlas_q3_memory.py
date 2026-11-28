"""Spend a fixed Q3 state budget on causal moments or a spatial auxiliary."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from prism.v3.physical_moment_memory import init_moments
from scripts import v3_audit_atlas_q3_contact as q3


DEST = q3.DEST.with_name("atlas_v3_q3_moment_memory_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("history4", "history21", "memory3", "memory4_time", "memory4_space", "spatial_swap", "spatial_swap_refit")
COMPARISONS = (("memory3","history4"), ("memory3","history21"), ("memory4_time","history4"),
               ("memory4_time","history21"), ("memory4_space","history4"), ("memory4_space","history21"),
               ("memory4_space","memory3"), ("memory4_space","memory4_time"), ("memory4_space","spatial_swap_refit"))
DIGEST, WRITE, READZ = q3.DIGEST, q3.WRITE, q3.READZ


def freeze():
    original, _ = q3.registered()
    cited = (q3.CONFIG, q3.CATALOG, q3.PREFIX, q3.LABELS, q3.PRED, Path(__file__),
             Path("prism/v3/physical_moment_memory.py"), Path(q3.__file__))
    WRITE(CONFIG, dict(commit=q3.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in cited},
        stride_ns=original["stride_ns"], folds=original["folds"], ridge_alpha=original["ridge_alpha"],
        seed=original["bootstrap_seed"], draws=original["bootstrap_draws"], min_gain=.05,
        half_lives=[(a,b) for a in (.1,.3) for b in (.7,1.4)], medium_ns=.45,
        source="Revisit the same sequence-held R1 diagnostic after the spatial-only gate. No independent "
               "development or confirmation trajectories enter these fits.",
        initialization="Latest target, fast and slow causal EMA initialized from the 21 legal observations. "
                       "An optional fourth scalar is a third EMA, slow weighted variance, or one measured "
                       "native/off-network auxiliary. Every moment can be updated causally from a new target value.",
        choices="Choose the fast/slow times on the calibration fold at 24 bytes. For the 32-byte temporal and "
                "spatial arms use the same times, then choose fourth scalar type on that fold. Preserve original "
                "H4/H21 predictions exactly. Each held group is excluded from calibration and fitting.",
        statistics="Original R1 risk windows and the exact same 50-lead censored Gaussian CRPS diagnostic. "
                   "Paired bootstrap by sequence cluster. Primary decision is incremental evidence for real "
                   "matched-budget stochastic rollout, which is not part of this study.",
        bytes=dict(history4=32,history21=168,memory3=24,memory4_time=32,memory4_space=32)))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("Q3 moment-memory sources changed")
    return cfg


def memory(data, cfg, half_lives, choice=None):
    series = data["target"]
    fast, slow, variance = init_moments(series,cfg["stride_ns"],half_lives).T
    common = [fast,slow,series[:,-1]]
    if choice == "variance":
        common.insert(0,variance)
    if choice == "medium":
        medium = init_moments(series,cfg["stride_ns"],(cfg["medium_ns"],cfg["medium_ns"]))[:,0]
        common.insert(0,medium)
    return data | {"target":np.column_stack(common)}


def infer(snapshot, data, cfg):
    base = memory(data,cfg,snapshot["half_lives"])
    time = memory(data,cfg,snapshot["half_lives"],snapshot["temporal"])
    active = data["mask"][:,q3.ROLES.index(snapshot["spatial"])]
    models = snapshot["models"]
    reference = q3.predict_arm(models["memory3"],base)
    return dict(memory3=reference, memory4_time=q3.predict_arm(models["memory4_time"],time),
        memory4_space=q3.fallback(q3.predict_arm(models["memory4_space"],base),reference,active),
        spatial_swap=q3.fallback(q3.predict_arm(models["memory4_space"],base,"swap"),reference,active),
        spatial_swap_refit=q3.fallback(q3.predict_arm(models["spatial_swap_refit"],base),reference,active))


def fit_fold(job):
    cfg, data, truth, parent = job
    started = perf_counter()
    held, calibration = parent["held"], parent["calibration"]
    groups = np.asarray([cfg["folds"][g] for g in data["groups"]])
    train = q3.subset(data,(groups!=held)&(groups!=calibration))
    tune = q3.subset(data,groups==calibration)
    test = q3.subset(data,(groups==held)&data["scored"])
    if test["ids"] != list(map(tuple,parent["ids"])) or set(test["ids"]) & set(truth):
        raise ValueError("Q3 moment control changed the held risk windows")
    y = np.asarray([truth[k] for k in train["ids"]])
    z = np.asarray([truth[k] for k in tune["ids"]])

    def fit_arm(train_x,tune_x,spec, *, variant="actual", fallback=None, active=None):
        model = q3.fit(cfg,train_x,tune_x,y,z,spec,variant)
        prediction = q3.predict_arm(model,tune_x)
        if fallback is not None:
            prediction = q3.fallback(prediction,fallback,active)
        return model,q3.pair_mean(tune,q3.risk(prediction,z))

    anchors = {tuple(h):fit_arm(memory(train,cfg,h),memory(tune,cfg,h),(3,None)) for h in cfg["half_lives"]}
    half_lives = min(anchors,key=lambda h:anchors[h][1])
    baseline = anchors[half_lives][0]
    temporals = {kind:fit_arm(memory(train,cfg,half_lives,kind),memory(tune,cfg,half_lives,kind),(4,None))
                 for kind in ("variance","medium")}
    temporal = min(temporals,key=lambda v:temporals[v][1])
    x_train,x_tune = memory(train,cfg,half_lives),memory(tune,cfg,half_lives)
    fallback = q3.predict_arm(baseline,x_tune)
    spatials = {role:fit_arm(x_train,x_tune,(3,role),fallback=fallback,active=tune["mask"][:,i])
                for i,role in enumerate(q3.ROLES)}
    spatial = min(spatials,key=lambda v:spatials[v][1])
    swap_fit = q3.fit(cfg,x_train,x_tune,y,z,(3,spatial),"swap")
    models = dict(memory3=baseline,memory4_time=temporals[temporal][0],memory4_space=spatials[spatial][0],
                  spatial_swap_refit=swap_fit)
    snapshot = dict(half_lives=half_lives,temporal=temporal,spatial=spatial,models=models)
    model = DEST/"models"/f"fold{held}.joblib"
    joblib.dump(snapshot,model,compress=3)
    result = infer(snapshot,test,cfg)
    return dict(held=held,calibration=calibration,ids=test["ids"],fit_groups=sorted(set(train["groups"])),
        calibration_groups=sorted(set(tune["groups"])),half_lives=half_lives,temporal=temporal,spatial=spatial,
        scale={a:models["memory4_space" if a=="spatial_swap" else a]["scale"].tolist() for a in result},
        mean={a:p[0].tolist() for a,p in result.items()},
        active=test["mask"][:,q3.ROLES.index(spatial)].tolist(),model=str(model),model_sha256=DIGEST(model),
        cal=dict(half_lives={f"{a}/{b}":p[1] for (a,b),p in anchors.items()},
                 temporal={a:p[1] for a,p in temporals.items()},spatial={a:p[1] for a,p in spatials.items()}),
        seconds=perf_counter()-started)


def predict(workers):
    cfg = registered()
    q3.committed(CONFIG,q3.PRED)
    _,data,truth = q3.ready_inputs()
    parent = READZ(q3.PRED)
    jobs = [(cfg,data,{k:y for k,y in truth.items() if cfg["folds"][k[0]]!=f["held"]},f) for f in parent["folds"]]
    (DEST/"models").mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folded = list(pool.map(fit_fold,jobs))
    q3.seal(PRED,dict(config=DIGEST(CONFIG),parent=DIGEST(q3.PRED),folds=folded,workers=workers,
                wall_s=perf_counter()-started,worker_s=sum(f["seconds"] for f in folded)))


def saved_probabilities(f):
    mean = {a:np.asarray(p) for a,p in f["mean"].items()}
    result = {}
    for arm,p in mean.items():
        scale = np.broadcast_to(f["scale"][arm],p.shape)
        if arm.startswith("memory4_space") or arm.startswith("spatial_swap"):
            scale = np.where(np.asarray(f["active"])[:,None],scale,f["scale"]["memory3"])
        result[arm] = p,scale
    return result


def summarize(cfg,rows):
    risks = q3.support.equal_clusters((r["id"][0],[r["crps"][a] for a in ARMS]) for r in rows)
    means = risks.mean(0)
    draws = np.random.default_rng(cfg["seed"]).integers(len(risks),size=(cfg["draws"],len(risks)))
    paired = {}
    for a,b in COMPARISONS:
        i,j = ARMS.index(a),ARMS.index(b)
        contrast = risks[:,i]-risks[:,j]
        paired[f"{a}-{b}"] = dict(delta=float(contrast.mean()),
            relative_improvement=float(1-means[i]/means[j]),
            ci=np.quantile(contrast[draws].mean(1),[.025,.975]).tolist())
    return dict(means=dict(zip(ARMS,means.tolist(),strict=True)),paired=paired,windows=len(rows),clusters=len(risks))


def score():
    cfg, predictions = registered(),READZ(PRED)
    q3.committed(PRED)
    if (predictions["config"],predictions["parent"]) != (DIGEST(CONFIG),DIGEST(q3.PRED)):
        raise ValueError("moment forecasts have inconsistent lineage")
    _,data,truth = q3.ready_inputs()
    parent = {tuple(row["key"]):row["crps"] for row in READZ(q3.SCORE)}
    rows = []
    for f in predictions["folds"]:
        ids = list(map(tuple,f["ids"]))
        seen = set(f["fit_groups"])|set(f["calibration_groups"])
        if any(k[0] in seen or cfg["folds"][k[0]]!=f["held"] for k in ids):
            raise ValueError("moment model scored an exposed cluster")
        y = np.asarray([truth[k] for k in ids])
        scores = {a:q3.risk(p,y) for a,p in saved_probabilities(f).items()}
        rows.extend(dict(id=k,crps={a:float(p[i]) for a,p in scores.items()}
                                  |{a:parent[k][a] for a in ("history4","history21")}) for i,k in enumerate(ids))
    if set(map(tuple,(r["id"] for r in rows)))!=set(parent) or len(rows)!=int(data["scored"].sum()):
        raise ValueError("moment audit changed Q3 scoring coverage")
    q3.seal(RAW,rows)
    WRITE(SUMMARY,dict(predictions=DIGEST(PRED),scores=DIGEST(RAW),all=summarize(cfg,rows)))


def verify():
    cfg = registered()
    _,data,truth = q3.ready_inputs()
    raw,aggregate = READZ(RAW),q3.base.read(SUMMARY)
    if (aggregate["predictions"],aggregate["scores"],aggregate["all"]) != (DIGEST(PRED),DIGEST(RAW),summarize(cfg,raw)):
        raise ValueError("moment-memory aggregate failed to replay")
    index = {tuple(row["id"]):row for row in raw}
    count = 0
    for f in READZ(PRED)["folds"]:
        path = Path(f["model"])
        if DIGEST(path)!=f["model_sha256"]:
            raise ValueError("moment probe model changed")
        take = np.array([cfg["folds"][c]==f["held"] for c in data["groups"]])&data["scored"]
        held = q3.subset(data,take)
        y = np.asarray([truth[k] for k in held["ids"]])
        expected = saved_probabilities(f)
        for a,p in infer(joblib.load(path),held,cfg).items():
            np.testing.assert_array_equal(p[0],expected[a][0])
            np.testing.assert_array_equal(p[1],expected[a][1])
            np.testing.assert_array_equal(q3.risk(p,y),[index[k]["crps"][a] for k in held["ids"]])
            count += len(y)
    WRITE(AUDIT,dict(exact=True,windows=len(raw),window_arm_replays=count))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","predict","score","verify"))
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    if args.stage=="predict":
        predict(args.workers)
    else:
        {"freeze":freeze,"score":score,"verify":verify}[args.stage]()
