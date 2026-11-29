"""Fit integer transition laws in the frozen T07 folds and replay original outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from prism.v3.t07_additive import event_probability
from prism.v3.t07_discrete import DiscreteCounts, fit_counts
from scripts import v3_rollout_t07_additive_memory as origin
from scripts.v3_audit_t07_additive_calibration import event_curve


read, readz, write, seal, digest, committed = origin.read, origin.readz, origin.write, origin.seal, origin.digest, origin.committed
DEST = origin.DEST.with_name("mdcath_v3_t07_discrete_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("target_age", "target_no_age", "end_age", "interior_age", "end_ignore")
PARENT = ("target_variance", "target_ema", "end_qg32", "historical_direct_h3")
PAIRS = (("target_age", "target_variance"), ("target_age", "target_ema"), ("target_age", "target_no_age"),
         ("target_age", "historical_direct_h3"), ("end_age", "target_age"), ("end_age", "interior_age"),
         ("end_age", "end_qg32"), ("end_age", "end_ignore"), ("interior_age", "target_age"))


def freeze():
    cfg, _, _ = origin.registered()
    addons = (Path(__file__), Path("prism/v3/t07_discrete.py"), Path(origin.__file__),
              Path("scripts/v3_audit_t07_additive_calibration.py"), Path("prism/v3/t07_additive.py"),
              origin.CONFIG, origin.PREFIX, origin.RAW, origin.SUMMARY,
              *(origin.training_file(i) for i in range(5)))
    important = ("sequence_folds", "temperatures", "seed", "seeds", "draws", "bootstrap_draws", "width", "horizon",
                 "dt", "threshold", "dwell", "primary_interval", "brier_minimum", "recursions")
    write(CONFIG, dict(**{k: cfg[k] for k in important}, commit=origin.origin.prior.git("rev-parse", "HEAD"),
        source={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in addons},
        half=[7., 3.], stay_pool=32., destination_pool=16., arms=ARMS, references=PARENT, stats=PAIRS,
        state="All new arms store four float64 values. Current count, capped exact-count age and slow EMA are shared. "
              "The last slot is fast total EMA or current integer subgroup count. With no-age, a refitted control "
              "does not condition on its age slot. The payload records no future events or task thresholds.",
        transition="Fit leave probability and count-delta distribution conditional on departure, with fixed smoothing "
                   "and native lattice support. To sample subgroup, draw a separate conditional count delta given "
                   "the new total and previous partition. End and interior train under the same hyperparameters. "
                   "End-ignore uses the original fitted end table but drops its fine subgroup context.",
        protocol="Only original mdCATH train folds with both replicas and all three temperatures. Fit the other four "
                 "folds separately for H/E and temperature. Forecast the held fold from the same 3-frame prefixes, "
                 "using the original Gaussian seed stream mapped elementwise to uniforms. Seal before original scoring.",
        acceptance="Original 16 ns Brier, paired cluster intervals adjusted over temperatures, .01 spatial gain "
                   "minimum, agreement across training replicas and evidence versus same-size interior. Event "
                   "calibration across 3/4/8/12/16 ns is diagnostic. This is a new kernel tested on previously "
                   "exposed R1 windows. No new independent or confirmation data are read."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["source"].items()):
        raise ValueError("T07 frozen count kernel sources changed")
    return cfg


def fit_models(cfg, rows):
    inputs = defaultdict(list)
    for row in rows:
        for q in row["traces"]:
            inputs[f'{q["temp"]}:{q["code"]}'].append(q)
    kw = {k: cfg[k] for k in ("width", "dt", "half", "recursions", "stay_pool", "destination_pool")}
    models = {}
    for cell, traces in inputs.items():
        target = [(r["total"], None, r["size"], 0) for r in traces]
        out = {"target_age": fit_counts(target, spatial=False, **kw),
               "target_no_age": fit_counts(target, spatial=False, retain_age=False, **kw)}
        for arm in ("end", "interior"):
            material = [(r["total"], r["counts"][arm], r["size"], r["capacity"]) for r in traces]
            out[f"{arm}_age"] = fit_counts(material, spatial=True, **kw)
        models[cell] = out
    return models


def compiled(models):
    return {key: {arm: DiscreteCounts(table) for arm,table in states.items()} for key, states in models.items()}


def simulate(cfg, states, row, packet):
    q = np.asarray(packet["total"], dtype=int)
    role = {a: np.asarray(p, dtype=int) for a,p in packet["counts"].items()}
    identity = (row["cluster"], packet["temp"], packet["replica"], packet["query"])
    size, capacity = packet["size"], packet["capacity"]
    probability, hashes, step, curves = (defaultdict(list) for _ in range(4))
    for seed in cfg["seeds"]:
        key = int.from_bytes(sha256(repr((*identity, seed)).encode()).digest()[:8], "big")
        noise = np.random.default_rng(key).standard_normal((len(q), cfg["draws"], cfg["horizon"], 2))
        uniforms = np.minimum(ndtr(noise), np.nextafter(1., 0.))
        for arm in ARMS:
            which = arm.split("_")[0]
            model = states["end_age" if arm == "end_ignore" else arm]
            physical, subgroup = model.generate(q, role.get(which), size, 0 if which == "target" else capacity,
                                                uniforms, ignore_group=arm == "end_ignore")
            probability[arm].append(event_probability(physical, size).tolist())
            step[arm].append((physical[:, :, 0] > q[:, -1, None]).mean(1).tolist())
            curves[arm].append(event_curve(physical, size).mean(1).tolist())
            parts = [physical.tobytes()]
            if subgroup is not None:
                complement = physical.astype(int)-subgroup
                if np.any(subgroup > capacity) or np.any((complement < 0) | (complement > size-capacity)):
                    raise ValueError("end/complement violate additive support")
                parts.append(subgroup.tobytes())
            hashes[arm].append([sha256(part).hexdigest() for part in parts])
    return dict(key=list(identity), origins=packet["origins"], probability=probability, hashes=hashes, up=step, curves=curves)


def forecast_fold(job):
    cfg, idx, prefixes = job
    tick = perf_counter()
    inputs = [readz(origin.training_file(i)) for i in range(5) if i != idx]
    raw = [r for batch in inputs for r in batch["rows"]]
    groups = {r["cluster"] for r in raw}
    if len(groups)+len(prefixes) != 96 or groups & {r["cluster"] for r in prefixes}:
        raise ValueError("integer kernel saw its held cluster")
    models = fit_models(cfg, raw)
    path = DEST/f"fit_{idx}.json.gz"
    seal(path, dict(config=digest(CONFIG), models=models, groups=sorted(groups)))
    fit_wall = perf_counter()-tick
    kernels = compiled(models)
    predictions = [simulate(cfg, kernels[f'{q["temp"]}:{q["code"]}'], row, q)
                   for row in prefixes for q in row["traces"] if q["origins"]]
    return dict(index=idx, fit=str(path), hash=digest(path), records=predictions, fit_wall_s=fit_wall, wall_s=perf_counter()-tick)


def split_prefix(cfg):
    prefix = readz(origin.PREFIX)["rows"]
    return [[row for row in prefix if cfg["sequence_folds"][row["cluster"]] == idx] for idx in range(5)]


def forecast(workers):
    cfg = registered()
    committed(CONFIG, origin.PREFIX, *(origin.training_file(i) for i in range(5)))
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = list(pool.map(forecast_fold, ((cfg, i, fold) for i,fold in enumerate(split_prefix(cfg)))))
    seal(PRED, dict(config=digest(CONFIG), prefix=digest(origin.PREFIX), folds=blocks, walls=perf_counter()-tick))


def checked():
    manifest = readz(PRED)
    committed(PRED, *(Path(r["fit"]) for r in manifest["folds"]))
    if (manifest["config"], manifest["prefix"]) != (digest(CONFIG), digest(origin.PREFIX)):
        raise ValueError("integer T07 forecast lineage changed")
    if any(digest(Path(r["fit"])) != r["hash"] for r in manifest["folds"]):
        raise ValueError("sealed count kernel changed")
    return manifest


def assemble(cfg, manifest):
    archive = {tuple(r["key"]): r for r in readz(origin.RAW)}
    rows = []
    prefix = split_prefix(cfg)
    for fold in manifest["folds"]:
        idx = fold["index"]
        reference = {(r["cluster"], q["temp"], q["replica"], q["query"]): q
                     for r in readz(origin.training_file(idx))["rows"] for q in r["traces"]}
        admitted = {(r["cluster"], q["temp"], q["replica"], q["query"]): q
                    for r in prefix[idx] for q in r["traces"] if q["origins"]}
        for record in fold["records"]:
            key = tuple(record["key"])
            old = admitted.pop(key)
            future = np.asarray(reference[key]["total"])[np.asarray(record["origins"])[:, None]+np.arange(1, 1+cfg["horizon"])]
            true = event_curve(future, old["size"])
            probs = {a: np.asarray(record["probability"][a]) for a in ARMS}
            curves = {a: np.asarray(record["curves"][a]).mean(0) for a in ARMS}
            rise = {a: np.asarray(record["up"][a]).mean(0) for a in ARMS}
            for i,t in enumerate(record["origins"]):
                key_ = (*key, t)
                scored = archive.pop(key_)
                y = float(scored["onset"] is not None)
                if y != float(true[i, -1]):
                    raise ValueError("independent native integer scoring changed T07 event semantics")
                current = old["total"][i][-1]
                loss = {a: float(np.mean((v[:, i]-y)**2)) for a,v in probs.items()}
                loss.update({a: scored["loss"][a] for a in PARENT})
                rows.append(dict(key=list(key_), onset=scored["onset"], initial_zero=current == 0, loss=loss,
                    curve=dict(native=true[i].astype(float).tolist(), **{a: v[i].tolist() for a,v in curves.items()}),
                    up=dict(native=float(future[i,0] > current), **{a: float(v[i]) for a,v in rise.items()})))
        if admitted:
            raise ValueError("integer count forecast missed original cohorts or permissions")
    if archive or len(rows) != 21596:
        raise ValueError("integer T07 risk set differs from original")
    return rows


def summarize(cfg, rows):
    stats = {}
    methods = (*ARMS, *PARENT)
    equal = origin.origin.prior.equal_clusters
    for temp in cfg["temperatures"]:
        group = [r for r in rows if r["key"][1] == temp]
        measures = {}
        for rep in ("all", 0, 1):
            active = [r for r in group if rep == "all" or r["key"][2] == rep]
            array = equal((r["key"][0], [r["loss"][a] for a in methods]) for r in active)
            draws = np.random.default_rng(cfg["seed"]).integers(len(array), size=(cfg["bootstrap_draws"], len(array)))
            ci = [(1-cfg["primary_interval"])/2, (1+cfg["primary_interval"])/2]
            means = array.mean(0)
            effects = {}
            for a,b in PAIRS:
                diff = array[:, methods.index(a)] - array[:, methods.index(b)]
                effects[f"{a}-{b}"] = dict(delta=float(diff.mean()), range=np.quantile(diff[draws].mean(1), ci).tolist())
            measures[str(rep)] = dict(windows=len(active), clusters=len(array), mean=dict(zip(methods, means, strict=True)), effects=effects)
        analysis = {}
        for subset in ("all", "zero", "nonzero"):
            active = [r for r in group if subset == "all" or r["initial_zero"] == (subset == "zero")]
            analysis[subset] = dict(windows=len(active),
                curve={a: equal((r["key"][0], r["curve"][a]) for r in active).mean(0).tolist() for a in ("native", *ARMS)},
                up={a: float(equal((r["key"][0], r["up"][a]) for r in active).mean()) for a in ("native", *ARMS)})
        stats[str(temp)] = dict(paired=measures, calibration=analysis)
    return stats


def score():
    cfg = registered()
    forecasted = checked()
    tick = perf_counter()
    rows = assemble(cfg, forecasted)
    seal(RAW, rows)
    write(SUMMARY, dict(tracks=summarize(cfg, rows), prediction=digest(PRED), raw=digest(RAW), wall_s=perf_counter()-tick))


def verify_fold(job):
    cfg, f, rows = job
    models = compiled(readz(Path(f["fit"]))["models"])
    count = 0
    take = iter(f["records"])
    for r in rows:
        for q in r["traces"]:
            if not q["origins"]:
                continue
            actual = simulate(cfg, models[f'{q["temp"]}:{q["code"]}'], r,q)
            if actual != next(take):
                raise ValueError("original causal integer trajectories did not replay")
            count += sum(map(len, actual["hashes"].values()))
    if next(take,None) is not None:
        raise ValueError("integer replay missed a trajectory")
    return count


def verify(workers):
    cfg = registered()
    committed(RAW, SUMMARY)
    f = checked()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = sum(pool.map(verify_fold, ((cfg, block, prefix) for block,prefix in zip(f["folds"], split_prefix(cfg), strict=True))))
    actual = assemble(cfg, f)
    if actual != readz(RAW) or summarize(cfg, actual) != read(SUMMARY)["tracks"]:
        raise ValueError("exact native T07 scoring did not replay")
    write(AUDIT, dict(exact=True, region_seed_arm_path_records=count, windows=len(actual), folds=5))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.stage in ("forecast", "verify"):
        {"forecast": forecast, "verify": verify}[a.stage](a.workers)
    else:
        {"freeze": freeze, "score": score}[a.stage]()
