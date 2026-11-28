"""Training-fold diagnostic with all current geometric channels and intact target history."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from scripts import v3_audit_t07_backbone as backbone
from scripts import v3_audit_t07_geometry as base

native, prior, digest, write = base.native, base.prior, base.digest, base.write
DEST = base.DEST.with_name("mdcath_v3_t07_wide_v1")
CONFIG, PRED, SCORE, SUMMARY = (DEST/p for p in ("config.json","predictions.json.gz","scores.json.gz","summary.json"))
MODELS = Path("workdir")/DEST.name
ARMS = ("target3","static_mapping","wide_geometry","wide_swap")


def freeze():
    cfg, _, _ = backbone.registered()
    paths = [Path(__file__), backbone.CONFIG, backbone.PREFIX, backbone.PRED, base.PRED, base.PREFIX,
             *map(Path,cfg["sources"])]
    cfg.update(commit=prior.git("rev-parse","HEAD"),sources={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths},
        design="Same held training folds. Read intact H3 and at most 15 latest auxiliary values. Static control refits with "
               "exact same available mappings and reference metadata without current auxiliary values. Swapped geometry "
               "changes all same-operator supports with matched cardinality using the already committed alternatives. "
               "Fit and score by temperature, reuse exact target3 forecasts. Geometry support count is static, missing "
               "coordinates represented as missing. This is an unequal-budget opportunity diagnostic, not an equal-budget gate.",
        max_bytes=8*(3+len(base.ROLES)+len(backbone.ROLES)),arms=ARMS)
    write(CONFIG,cfg)


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("registered T07 wide geometry source changed")
    return cfg


def assemble(ca, atomic, temp):
    a,b = base.assemble(ca,temp),backbone.assemble(ca,atomic,temp)
    if a["ids"] != b["ids"]:
        raise ValueError("the two physical libraries use different native windows")
    shape = [a["target"],a["shape"]]
    coordinates, swaps, counts = [], [], []
    for data in (a,b):
        mask = data["mask"]
        # The same static mask and program metadata condition all comparisons.
        shape.extend((mask, data["physical_static"][:, :, -4:].reshape(len(mask),-1)))
        coordinates.append(np.where(mask,data["phys"][:,:,-1],np.nan))
        swaps.append(np.where(mask,data["alt"][:,:,-1],np.nan))
        counts.append(mask.sum(1))
    static = np.column_stack(shape)
    return dict(ids=a["ids"],static=static,wide=np.column_stack((static,*coordinates)),
                swapped=np.column_stack((static,*swaps)),carried=np.sum(counts,axis=0)+3)


def run_fold(job):
    cfg,temp,data,labels,held,old = job
    started = perf_counter()
    folds = cfg["sequence_folds"]
    train = base.select_rows(data,folds,set(range(5))-{held})
    test = base.select_rows(data,folds,{held})
    if [list(k) for k in test["ids"]] != old["test_ids"] or set(train["ids"])!=set(labels):
        raise ValueError("wide geometry split does not match sealed T07 targets")
    y = np.array([labels[k] is not None for k in train["ids"]])
    models = {a:base.HistGradientBoostingClassifier(**cfg["hgb"]).fit(train[a],y) for a in ("static","wide")}
    prediction = dict(target3=old["prediction"]["target3"],static_mapping=models["static"].predict_proba(test["static"])[:,1].tolist(),
        wide_geometry=models["wide"].predict_proba(test["wide"])[:,1].tolist(),wide_swap=models["wide"].predict_proba(test["swapped"])[:,1].tolist())
    model = MODELS/f"wide_{temp}_fold{held}.joblib"
    joblib.dump(models,model,compress=3)
    return dict(temperature_k=temp,fold=held,test_ids=test["ids"],fit_groups=sorted({k[0] for k in train["ids"]}),
        carried_scalars=test["carried"].tolist(),prediction=prediction,seconds=perf_counter()-started,
        model=str(model),model_sha256=digest(model))


def predict(workers):
    cfg = registered()
    ca, atomic = (native.read_gzip(run.PREFIX)["records"] for run in (base,backbone))
    old = {(x["temperature_k"],x["held"]):x for x in native.read_gzip(base.PRED)["records"]}
    labels = base.locked_label_index()
    cases = {t:assemble(ca,atomic,t) for t in cfg["temperatures"]}
    opts = [(cfg,t,x,{k:labels[k] for k in x["ids"] if cfg["sequence_folds"][k[0]]!=f}, f,old[t,f])
            for t,x in cases.items() for f in range(5)]
    MODELS.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(run_fold,opts))
    native.writez(PRED,dict(config_sha256=digest(CONFIG),records=records,workers=workers,wall_s=perf_counter()-start,
                           worker_s=sum(x["seconds"] for x in records)))


def summarize(cfg, rows):
    output = {}
    for temp in cfg["temperatures"]:
        for replica in (None,0,1):
            selection = [r for r in rows if r["key"][1]==temp and (replica is None or r["key"][2]==replica)]
            score = prior.equal_clusters((r["key"][0],[r["brier"][a] for a in ARMS]) for r in selection)
            rng = np.random.default_rng(cfg["seed"])
            dist = score[rng.integers(len(score),size=(cfg["bootstrap_draws"],len(score)))].mean(1)
            paired = {}
            for other in ("target3","static_mapping","wide_swap"):
                i = ARMS.index(other)
                p = .05/3 if other=="target3" and replica is None else .05
                paired[other] = dict(delta=float((score[:,2]-score[:,i]).mean()),
                                     ci=np.quantile(dist[:,2]-dist[:,i],[p/2,1-p/2]).tolist(),interval=1-p)
            name = str(temp)+(f"/replica{replica}" if replica is not None else "/pooled")
            output[name] = dict(windows=len(selection),clusters=len(score),layout_size=dict(Counter(r["carried"]*8 for r in selection)),
                                means=dict(zip(ARMS,score.mean(0).tolist(),strict=True)),wide_geometry_minus=paired)
    return output


def score():
    cfg = registered()
    for p in (CONFIG,PRED):
        backbone.committed(p)
    doc = native.read_gzip(PRED)
    labels, rows = base.locked_label_index(), []
    if doc["config_sha256"] != digest(CONFIG):
        raise ValueError("wide geometry checkpoint belongs to another registration")
    for f in doc["records"]:
        for i,example in enumerate(f["test_ids"]):
            key = tuple(example)
            if key[0] in f["fit_groups"] or cfg["sequence_folds"][key[0]] != f["fold"]:
                raise ValueError("wide geometry model trained on a held protein")
            label = labels.pop(key)
            rows.append(dict(key=key,carried=f["carried_scalars"][i],onset=label,
                             brier={a:(p[i]-(label is not None))**2 for a,p in f["prediction"].items()}))
    if labels:
        raise ValueError("wide geometry changed the original denominator")
    native.writez(SCORE,dict(prediction_sha256=digest(PRED),rows=rows))
    write(SUMMARY,dict(score_sha256=digest(SCORE),prediction_sha256=digest(PRED),tracks=summarize(cfg,rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","predict","score"))
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    if args.stage=="predict":
        predict(args.workers)
    else:
        {"freeze":freeze,"score":score}[args.stage]()
