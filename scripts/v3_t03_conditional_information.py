"""Score static and dynamic T03 peer information beyond the same target history."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v3 import t03_conditional_information as features
from prism.v3 import t03_dwell_reference as survival
from scripts import v3_t03_matched_dwell_feedback as physical

matrix, parent = physical.matrix, physical.parent
digest, read, write = physical.digest, physical.read, physical.write
readz, seal, committed = physical.readz, physical.seal, physical.committed
DEST = physical.DEST.with_name("atlas_v3_t03_conditional_information_v1")
CONFIG, MODEL, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "models.joblib", "fit.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
WIDTHS = ("state", "full")
ROLES = ("manual", "matched_region", "finite", "learned")
MODES = ("static", "dynamic")
ARMS = ("short", "state", "fast", "full", *(
    f"{width}/{role}/{mode}" for width in WIDTHS for role in ROLES for mode in MODES))
PRIMARY = (
    ("manual_dynamic_minus_own_static", "manual/dynamic", "manual/static", False),
    ("learned_dynamic_minus_own_static", "learned/dynamic", "learned/static", False),
    ("manual_minus_strict_swap", "manual/dynamic", "matched_region/dynamic", True),
    ("learned_minus_finite", "learned/dynamic", "finite/dynamic", False),
    ("manual_minus_fixed_target", "manual/dynamic", "target", False),
    ("learned_minus_fixed_target", "learned/dynamic", "target", False),
)


def freeze():
    original = physical.registered()
    paths = (Path(__file__).resolve().relative_to(Path.cwd()), Path(features.__file__), Path(survival.__file__),
             Path(physical.__file__), Path(physical.old_dwell.earlier.angular.__file__), physical.CONFIG,
             physical.BLOCKS, matrix.CONFIG, matrix.PREFIX, physical.old_dwell.PREFIX)
    write(CONFIG, dict(commit=physical.physical.artifact.support.git("rev-parse","HEAD"),
        sources={str(p):digest(p) for p in paths}, fit_clusters=original["fit_clusters"],
        held_r1_clusters=original["calibration_clusters"], history=original["rollout"]["history"],
        leads=original["rollout"]["horizon"]-1, stride_ns=original["rollout"]["stride_ns"],
        age_cap=original["rollout"]["age_cap"], decay=original["rollout"]["decay"], roles=ROLES, arms=ARMS,
        bootstrap_seed=20261229, bootstrap_draws=5000, material_brier=original["minimum_effect"],
        hazard=dict(max_iter=70,max_leaf_nodes=15,learning_rate=.1,min_samples_leaf=80,
                    l2_regularization=5.,early_stopping=False,random_state=20261128),
        outcome_sha256=original["outcome_sha256"], positive_control=dict(seed=20261230,minimum_brier_gain=.01),
        primary=PRIMARY, bytes=dict(short=24,state=24,fast=32,full=168,
            state_with_peer=32,full_with_peer=176),
        input="The target history, protein statics and initial core are identical within each width. "
              "Use H3 raw, signed dwell state from all eligible frames, state plus deterministic fast angular EMA, "
              "or full 21-frame target history with causal derived features. "
              "The static peer inputs are operator, static anchor and compact named-support descriptors. "
              "Only the dynamic arm additionally sees the latest measured peer value.",
        fit="Every score is from a pooled HGB discrete survival head trained on exact R1 source groups. "
            "Static and dynamic heads share samples and feature shape. In spatial heads, pool unique physical mappings "
            "across the frozen roles with a fixed training weight per query-window, divided among mappings. "
            "Use the same fitted head to compare own and strict swap. Missing peers use the target-only row. "
            "The old policy is frozen and trained on all R1, so held R1 is independent for the probe fit only.",
        inference="No readout or hyperparameter tuned on development. The 24 held R1 clusters and 51/30/30 dev "
                  "clusters are scored separately. Exposed development and frozen confirmation are distinct. "
                  "Use original 49-lead Brier, exact onset/censor NLL as supplementary, 95% cluster intervals and "
                  "Bonferroni-adjusted primary Brier intervals within a width and track.",
        synthetic="Use the same R1 target feature distribution and fitted survival algorithm, with independent seeded "
                  "artificial binary peer, and event hazard depending on its interaction with the sign of static "
                  "target feature zero. Compare the true driver with target-only and within-cluster shuffled inputs. "
                  "Synthetic onsets never enter a molecular probe."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("frozen T03 representation artifact changed")
    return cfg


def r1_entries(cfg, partitions, *, labels):
    rows = readz(physical.BLOCKS)["rows"]
    angular = physical.old_dwell.earlier.angular
    observed = cfg["history"]
    for row in rows:
        cluster = row["cluster"]
        if cluster not in partitions:
            continue
        for q in row["queries"]:
            for w in q["windows"]:
                prefix = w["target"][:observed]
                core = angular.initial_basin(prefix)
                if core is None:
                    continue
                peers = {role:dict(item, current=item["trace"][0]) for role,item in w["peers"].items()}
                r = dict(track="held_r1",cluster=cluster,system=cluster,replica=1,origin=w["origin"],query=q["query"],
                    history=prefix,static=q["static"],reference=float(np.arctan2(*q["static"][:2])),
                    basin=core,peers=peers)
                if labels:
                    hit = np.flatnonzero(angular.onsets(np.asarray(w["target"][observed:]),core))
                    r["onset"] = int(hit[0])+1 if len(hit) else cfg["leads"]+1
                yield r


def dev_entries(cfg):
    for group in physical.dev_inputs(physical.registered()):
        for case,target in group:
            r = {k:case[k] for k in (*matrix.KEYS,"origin","query")}
            peers = {role:dict(kind=a["kind"],anchor=a["anchors"][1],current=a["retained"][0],
                               atoms=a["atoms"][1],program=a["mapping_sha256"])
                     for role,a in case["arms"].items() if a["kind"] is not None}
            yield dict(r,history=target["history"],static=target["static"],reference=target["reference"],
                       basin=case["initial_basin"],peers=peers)


def target_design(cfg, records):
    return features.target_features([r["history"] for r in records], [r["static"] for r in records],
        [r["basin"] for r in records], [r["reference"] for r in records],
        age_cap=cfg["age_cap"],decay=cfg["decay"])


def peer_design(row, entry, mode):
    return features.peer_features(entry["kind"],entry["anchor"],entry["current"],entry["atoms"],
        int(row["query"].rsplit("_",1)[-1]),dynamic=mode=="dynamic")


def fit_one(job):
    cfg,name,x,y,weight = job
    tick = perf_counter()
    z,event = survival.discrete_at_risk(x,y,last_identifiable=cfg["leads"])
    weights = np.repeat(weight, np.minimum(y,cfg["leads"]))
    model = HistGradientBoostingClassifier(**cfg["hazard"]).fit(z,event,sample_weight=weights)
    return name,model,dict(windows=len(y),events=int((y<=cfg["leads"]).sum()),risk_rows=len(event),
                           effective_risk_rows=float(weights.sum()),seconds=perf_counter()-tick)


def synthetic_labels(cfg, x, split):
    rng = np.random.default_rng(cfg["positive_control"]["seed"]+split)
    driver = rng.integers(0,2,size=len(x))
    intensity = np.where(driver==(x[:,0]>0.),.085,.004)
    onset = np.minimum(rng.geometric(intensity),cfg["leads"]+1)
    return driver,onset


def fit(workers):
    cfg = registered()
    committed(CONFIG)
    records = list(r1_entries(cfg,set(cfg["fit_clusters"]),labels=True))
    if {r["cluster"] for r in records}!=set(cfg["fit_clusters"]):
        raise ValueError("lost registered R1 fitting groups")
    common = target_design(cfg,records)
    onset = np.asarray([r["onset"] for r in records])
    group_count = Counter(r["cluster"] for r in records)
    weights = np.asarray([len(records)/(len(group_count)*group_count[r["cluster"]]) for r in records])
    jobs = [(cfg,name,x,onset,weights) for name,x in common.items()]
    for mode in MODES:
        indices, peer, physical_weights = [], [], []
        for i,row in enumerate(records):
            unique = {entry["program"]:entry for entry in row["peers"].values()}
            for entry in unique.values():
                indices.append(i)
                peer.append(peer_design(row,entry,mode))
                physical_weights.append(weights[i]/len(unique))
        for width in WIDTHS:
            jobs.append((cfg,f"{width}/{mode}",np.column_stack((common[width][indices],peer)),
                         onset[indices],np.asarray(physical_weights)))
    driver, outcome = synthetic_labels(cfg,common["state"],0)
    jobs += [(cfg,"synthetic_target",common["state"],outcome,weights),
             (cfg,"synthetic_driver",np.column_stack((common["state"],driver)),outcome,weights)]
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fit_one,jobs))
    with MODEL.open("xb") as stream:
        joblib.dump({n:m for n,m,_ in results},stream,compress=3)
    write(FIT,dict(config_sha256=digest(CONFIG),model_sha256=digest(MODEL),clusters=len(group_count),
        fit_seconds=perf_counter()-tick, worker_seconds=sum(s["seconds"] for _,_,s in results),
        fits={n:s for n,_,s in results}))
    print("T03 representation models",len(results),"native fit",len(records),"windows",len(group_count),"clusters",flush=True)


def predict(cfg, models, records):
    target = target_design(cfg,records)
    horizon = cfg["leads"]
    out = {k:survival.hazard_cdf(models[k],x,last_identifiable=horizon) for k,x in target.items()}
    for width in WIDTHS:
        for role in ROLES:
            valid = [i for i,row in enumerate(records) if role in row["peers"]]
            for mode in MODES:
                base = out[width].copy()
                if valid:
                    design = [peer_design(records[i],records[i]["peers"][role],mode) for i in valid]
                    base[valid] = survival.hazard_cdf(models[f"{width}/{mode}"],
                         np.column_stack((target[width][valid],design)),last_identifiable=horizon)
                out[f"{width}/{role}/{mode}"] = base
    rows = [dict(**{k:r[k] for k in (*matrix.KEYS,"origin","query")},basin=r["basin"],
                 matched="matched_region" in r["peers"],bindings={k:p["program"] for k,p in r["peers"].items()},
                 cdf={name:out[name][i].tolist() for name in ARMS}) for i,r in enumerate(records)]
    if records[0]["track"]!="held_r1":
        return rows,[]
    x = target["state"]
    driver,onset = synthetic_labels(cfg,x,1)
    rng = np.random.default_rng(cfg["positive_control"]["seed"]+2)
    permuted = driver.copy()
    by_cluster = defaultdict(list)
    for i,r in enumerate(records):
        by_cluster[r["cluster"]].append(i)
    for group in by_cluster.values():
        permuted[group] = rng.permutation(driver[group])
    contrast = dict(target=survival.hazard_cdf(models["synthetic_target"],x,last_identifiable=horizon),
                    driver=survival.hazard_cdf(models["synthetic_driver"],np.column_stack((x,driver)),last_identifiable=horizon),
                    shuffled=survival.hazard_cdf(models["synthetic_driver"],np.column_stack((x,permuted)),last_identifiable=horizon))
    controls = [dict(cluster=row["cluster"],onset=int(onset[i]),driver=int(driver[i]),shuffled=int(permuted[i]),
                     cdf={k:a[i].tolist() for k,a in contrast.items()}) for i,row in enumerate(records)]
    return rows,controls


def predicted(cfg):
    models = joblib.load(MODEL)
    held = list(r1_entries(cfg,set(cfg["held_r1_clusters"]),labels=False))
    dev = list(dev_entries(cfg))
    if len(dev)!=2961 or {r["cluster"] for r in held}!=set(cfg["held_r1_clusters"]):
        raise ValueError("representation prediction roster changed")
    internal,controls = predict(cfg,models,held)
    external,_ = predict(cfg,models,dev)
    return internal+external,controls


def forecast():
    cfg = registered()
    committed(CONFIG,MODEL,FIT)
    state = read(FIT)
    if (state["config_sha256"],state["model_sha256"])!=(digest(CONFIG),digest(MODEL)):
        raise ValueError("representation heads changed after fitting")
    tick = perf_counter()
    rows,controls = predicted(cfg)
    seal(PRED,dict(config_sha256=digest(CONFIG),fit_sha256=digest(FIT),rows=rows,controls=controls,
                   wall_s=perf_counter()-tick))
    print("sealed conditional representation forecasts",Counter(r["track"] for r in rows),flush=True)


def score_rows(cfg, predictions):
    last = cfg["leads"]
    if digest(parent.LABELS)!=cfg["outcome_sha256"]:
        raise ValueError("independent T03 onset labels changed")
    dev = {parent.key(r):(r["initial_basin"],r["event_lead"]) for r in readz(parent.LABELS)["rows"]}
    held = {parent.key(r):(r["basin"],r["onset"]) for r in r1_entries(cfg,set(cfg["held_r1_clusters"]),labels=True)}
    result = []
    for row in predictions:
        source = held if row["track"]=="held_r1" else dev
        core,onset = source.pop(parent.key(row))
        if core!=row["basin"]:
            raise ValueError("registered T03 risk-set basin changed")
        onset = onset or last+1
        cdf = np.array([row["cdf"][name] for name in ARMS])
        brier = matrix.metrics.scored_cdf(cdf,onset)
        nll = features.onset_nll(cdf,np.full(len(cdf),onset))
        result.append(dict(**{k:row[k] for k in (*matrix.KEYS,"origin","query","matched")},onset=onset,
            brier=dict(zip(ARMS,brier.tolist(),strict=True)),nll=dict(zip(ARMS,nll.tolist(),strict=True))))
    if held or dev:
        raise ValueError("a registered task outcome disappeared")
    return result


def comparison(cfg, records, a, b):
    groups = matrix.group_by_cluster(records)
    boot = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        len(groups),size=(cfg["bootstrap_draws"],len(groups)))
    result = {}
    for metric in ("brier","nll"):
        delta = np.asarray([np.mean([r[metric][a]-r[metric][b] for r in g]) for g in groups])
        score = matrix.paired(delta,boot)
        if metric=="brier":
            alpha = .05/(2*len(PRIMARY))
            score["adjusted_ci"] = np.quantile(delta[boot].mean(1),[alpha,1-alpha]).tolist()
            m = cfg["material_brier"]
            score["material_favorable_clusters"] = int((delta<=-m).sum())
            score["material_unfavorable_clusters"] = int((delta>=m).sum())
        result[metric] = score
    return result


def summarize(cfg, rows, controls):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track"]].append(row)
    result = {}
    for track,records in tracks.items():
        groups = matrix.group_by_cluster(records)
        matched = [r for r in records if r["matched"]]
        means = {metric:{arm:float(np.mean([np.mean([r[metric][arm] for r in group]) for group in groups]))
                          for arm in ARMS} for metric in ("brier","nll")}
        comparisons = {}
        for width in WIDTHS:
            for label,a,b,strict in PRIMARY:
                if strict and not matched:
                    raise ValueError("strict region matches absent")
                left,right = f"{width}/{a}", width if b=="target" else f"{width}/{b}"
                comparisons[f"{width}/{label}"] = comparison(cfg,matched if strict else records,left,right)
        for label,a,b in (("state_vs_H3","state","short"),("full_vs_H3","full","short"),
                          ("fast_vs_state","fast","state"),("manual_state_vs_equal_store_time","state/manual/dynamic","fast"),
                          ("learned_state_vs_equal_store_time","state/learned/dynamic","fast")):
            comparisons[label] = comparison(cfg,records,a,b)
        result[track] = dict(clusters=len(groups),windows=len(records),events=sum(r["onset"]<=cfg["leads"] for r in records),
                             matched=len(matched),mean=means,comparisons=comparisons)
    scored = [dict(cluster=r["cluster"],brier={name:float(matrix.metrics.scored_cdf([cdf],r["onset"])[0])
                 for name,cdf in r["cdf"].items()},nll={name:float(features.onset_nll([cdf],[r["onset"]])[0])
                 for name,cdf in r["cdf"].items()}) for r in controls]
    control = {name:comparison(cfg,scored,"driver",name) for name in ("target","shuffled")}
    minimum = cfg["positive_control"]["minimum_brier_gain"]
    status = all(r["brier"]["ci95"][1] < -minimum for r in control.values())
    return result,dict(contrasts=control,passes=status,windows=len(controls))


def checked():
    cfg = registered()
    committed(CONFIG,FIT,MODEL,PRED)
    p = readz(PRED)
    if (p["config_sha256"],p["fit_sha256"])!=(digest(CONFIG),digest(FIT)):
        raise ValueError("representation forecast seal changed")
    return cfg,p


def score():
    cfg,prediction = checked()
    tick = perf_counter()
    rows = score_rows(cfg,prediction["rows"])
    tracks,check = summarize(cfg,rows,prediction["controls"])
    seal(RAW,rows)
    write(SUMMARY,dict(tracks=tracks,synthetic=check,prediction_sha256=digest(PRED),raw_sha256=digest(RAW),
                       wall_s=perf_counter()-tick))
    print("synthetic sensitivity passes",check["passes"],flush=True)
    for track,t in tracks.items():
        print(track,t["windows"],{a:round(t["mean"]["brier"][a],6) for a in (
            "short","state","fast","full","state/manual/dynamic","full/manual/dynamic","full/learned/dynamic")},flush=True)


def verify():
    cfg,prediction = checked()
    rows,controls = predicted(cfg)
    if prediction["rows"]!=rows or prediction["controls"]!=controls:
        raise ValueError("T03 representation probability replay changed")
    scored = score_rows(cfg,rows)
    tracks,synthetic = summarize(cfg,scored,controls)
    saved = read(SUMMARY)
    if readz(RAW)!=scored or tracks!=saved["tracks"] or synthetic!=saved["synthetic"]:
        raise ValueError("T03 representation score and interval replay changed")
    write(AUDIT,dict(windows=len(rows),forecasts=len(rows)*len(ARMS),synthetic_windows=len(controls),
                    prediction_sha256=digest(PRED),raw_sha256=digest(RAW)))
    print("exact probability, score and interval replay", len(rows), "native windows",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    if args.stage=="fit":
        fit(args.workers)
    else:
        {"freeze":freeze,"forecast":forecast,"score":score,"verify":verify}[args.stage]()
