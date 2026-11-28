"""Allocate one of the two contact memory slots to a physical subgroup."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_partition_memory import fit_partition_memory, rollout
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_calibrate_q3_partition_relaxation as correction
from scripts import v3_rollout_q3_contact_partition as prior


q3, READZ, WRITE, DIGEST = prior.q3, prior.READZ, prior.WRITE, prior.DIGEST
DEST = prior.DEST.with_name("atlas_v3_q3_partition_memory_v1")
CONFIG, PREFIX, FORECAST, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "prefixes.json.gz", "forecasts.json", "scores.json.gz", "summary.json", "audit.json"))
NATIVE, SWAP = correction.NATIVE, correction.SWAP
REFERENCE = ("memory3", "time", "subgroup", "innovation")
TRIAL = ("split_memory", "swap_refit", "forget_group")
ARMS = (*REFERENCE, *TRIAL)
CONTRASTS = tuple(("split_memory", baseline) for baseline in ARMS if baseline != "split_memory")


def freeze():
    cfg = prior.registered()
    pack = prior.load_seal()
    correction.registered()
    files = (Path(__file__), Path("prism/v3/q3_partition_memory.py"), Path("prism/v3/q3_contact_partition.py"),
             Path("prism/v3/q3_partition_relaxation.py"), Path(correction.__file__), Path(prior.__file__),
             prior.CONFIG, prior.PRED, prior.TRACES, prior.PREFIX, q3.LABELS, correction.CONFIG, correction.RAW,
             correction.SUMMARY, *(prior.data_path(i) for i in range(5)),
             *(Path(row["model"]) for row in pack["folds"]))
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "ridge", "pooling",
            "recursions", "bootstrap_draws")
    WRITE(CONFIG, dict(**{k: cfg[k] for k in keys}, commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        arms=ARMS, budget={a: 24 if a == "memory3" else 32 for a in ARMS}, half_ns=(.3, .7), noise_scale=(.5, 1.),
        fit="Keep the same four persistent scalars by replacing one Q EMA with a causal concentration EMA. "
            "Use the same regularized paired drift design size and shared covariance family. The activity cell uses "
            "the remaining Q EMA only. Query-specific concentration is derived from the fixed additive membership.",
        prefix="Use at most the original 21 frames for total and subgroup histories of each allowed binding. Seal the "
               "prefix projection separately before fitting. No held suffix is opened during fitting or forecasting.",
        calibration="Fit .3 or .7 ns for each coordinate on three original R1 folds. On the original separate "
                    "calibration fold choose among them and independent innovation scales .5 and 1. by the existing task "
                    "path metric. Optimize original and disjoint membership under equal search. For the fixed-model "
                    "memory intervention, replace EMA(g) by the current g before every transition.",
        acceptance="Keep the original Q3 primary statistic and 5% gate. Compare against both strong temporal controls "
                   "and original and reduced-noise subgroup controls. All arms use 3 x 8 draws at 0.1 ns for 5 ns. "
                   "Reused R1 held folds are mechanism evidence. No independent development or confirmation reads."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("partition-memory source changed after the experiment was frozen")
    return cfg


def collect_prefixes():
    cfg = config()
    q3.committed(CONFIG)
    old_prefix = READZ(prior.PREFIX)
    begin = perf_counter()
    projected = {}
    for idx in range(5):
        for cluster, queries in READZ(prior.data_path(idx)).items():
            if cfg["folds"][cluster] != idx or cluster in projected:
                raise ValueError("partition-memory prefixes changed frozen folds")
            projected[cluster] = {}
            for name, trace in queries.items():
                packet = old_prefix[cluster][name]
                frame = np.asarray(packet["origins"])[:, None] - np.arange(cfg["observed"]-1, -1, -1)
                if np.any(frame < 0) or trace["edges"] != packet["edges"] or trace["selected"] != packet["selected"]:
                    raise ValueError("partition-memory prefix changed capacity or observed history")
                total = np.asarray(trace["total"])[frame]
                if not np.array_equal(total / packet["edges"], packet["past"]):
                    raise ValueError("new memory prefixes changed target history")
                groups = {key: np.asarray(trace["groups"][key])[frame] for key in (NATIVE, SWAP)}
                if any(not np.array_equal(g[:, -1], packet["subgroup"][name_]) for name_, g in groups.items()):
                    raise ValueError("new memory prefixes changed final subgroup counts")
                projected[cluster][name] = dict(origins=packet["origins"], edges=packet["edges"],
                    selected=packet["selected"], total=total.tolist(), groups={k: g.tolist() for k, g in groups.items()})
    if len(projected) != 120 or sum(len(p["origins"]) for row in projected.values() for p in row.values()) != 3360:
        raise ValueError("original Q3 window support changed")
    q3.seal(PREFIX, dict(config=DIGEST(CONFIG), rows=projected, wall_s=perf_counter()-begin))


def models_for(cfg, fit, binding):
    material = [(q["total"], q["groups"][binding], q["edges"], q["selected"])
                for row in fit.values() for q in row.values()]
    options = {}
    for t_q, t_g in product(cfg["half_ns"], repeat=2):
        kernel = fit_partition_memory(material, width=cfg["observed"], dt=cfg["stride_ns"], half=(t_q, t_g),
                                      ridge=cfg["ridge"], pooling=cfg["pooling"], recursions=cfg["recursions"])
        for noise in cfg["noise_scale"]:
            options[t_q, t_g, noise] = adjust_partition(kernel, damping=1., noise=noise)
    return options


def generate(packet, binding, kernel, draws, forget=False):
    return rollout(kernel, packet["total"], packet["groups"][binding], packet["edges"], packet["selected"], draws,
                   forget_group=forget)


def select(cfg, candidates, cal, all_prefix, binding, scale):
    rows = []
    for cluster, queries in cal.items():
        for name, query in queries.items():
            packet = all_prefix[cluster][name]
            truth, _ = correction.native_window(cfg, packet, query, binding)
            for seed in cfg["seeds"]:
                innovations = prior.innovations(cfg, cluster, name, seed, len(truth))
                cells = []
                for model in candidates.values():
                    total, _, _ = generate(packet, binding, model, innovations)
                    score = prior.old.metrics(cfg, total, truth, packet["edges"], scale)["primary"]
                    if score is None:
                        raise ValueError("invalid original Q3 metric during memory placement calibration")
                    cells.append(score)
                rows.append((cluster, cells))
    scores = dict(zip(candidates, q3.support.equal_clusters(rows).mean(0), strict=True))
    choice = min(scores, key=scores.get)
    return candidates[choice], choice, [[list(k), x] for k, x in scores.items()]


def forecast_query(cfg, models, cluster, name, packet):
    totals, groups = [], []
    clips = Counter()
    for seed in cfg["seeds"]:
        noise = prior.innovations(cfg, cluster, name, seed, len(packet["origins"]))
        one, sub = [], []
        for arm in TRIAL:
            binding = SWAP if arm == "swap_refit" else NATIVE
            target, group, n_clip = generate(packet, binding, models[binding], noise, forget=arm == "forget_group")
            one.append(target)
            sub.append(group)
            clips[arm] += n_clip
        totals.append(np.stack(one))
        groups.append(np.stack(sub))
    return np.stack(totals), np.stack(groups), clips


def forecast_fold(job):
    cfg, fold, prefixes = job
    idx = fold["index"]
    tune = (idx+1) % 5
    train = {cluster: row for f in range(5) if f not in (idx, tune) for cluster, row in READZ(prior.data_path(f)).items()}
    cal = READZ(prior.data_path(tune))
    held = {c for c, _ in fold["refs"]}
    if (set(train) != set(fold["fit_groups"]) or set(cal) != set(fold["calibration_groups"])
            or (set(train) | set(cal)) & held or set(train) & set(cal)):
        raise ValueError("partition-memory fits changed group isolation")
    scale = READZ(Path(fold["model"]))["scale"]
    started = perf_counter()
    candidates = {binding: models_for(cfg, train, binding) for binding in (NATIVE, SWAP)}
    fit_s = perf_counter()-started
    models, choices, risks = {}, {}, {}
    for binding, group in candidates.items():
        models[binding], choices[binding], risks[binding] = select(cfg, group, cal, prefixes, binding, scale)
    calibration_s = perf_counter()-started-fit_s
    model_file = DEST / f"fit_{idx}.json.gz"
    q3.seal(model_file, dict(models=models, scale=scale, choices=choices, fit_groups=sorted(train)))
    target, subgroup, clips = [], [], Counter()
    tick = perf_counter()
    for cluster, name in fold["refs"]:
        a, b, c = forecast_query(cfg, models, cluster, name, prefixes[cluster][name])
        target.append(a)
        subgroup.append(b)
        clips.update(c)
    path = DEST / f"paths_{idx}.npz"
    with path.open("xb") as fp:
        np.savez_compressed(fp, total=np.stack(target), subgroup=np.stack(subgroup))
    return dict(index=idx, refs=fold["refs"], model=str(model_file), model_hash=DIGEST(model_file), path=str(path),
                path_hash=DIGEST(path), choices=choices, calibration_risks=risks, clips=clips, fit_s=fit_s,
                calibration_s=calibration_s, inference_s=perf_counter()-tick)


def forecast(workers):
    cfg = config()
    q3.committed(CONFIG, PREFIX)
    prefixes = READZ(PREFIX)
    if prefixes["config"] != DIGEST(CONFIG):
        raise ValueError("unregistered prefix data for the partition-memory fit")
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(forecast_fold, ((cfg, f, prefixes["rows"]) for f in prior.load_seal()["folds"])))
    WRITE(FORECAST, dict(config=DIGEST(CONFIG), prefix=DIGEST(PREFIX), folds=folds, workers=workers,
                        wall_s=perf_counter()-started))


def load_forecasts():
    manifest = q3.base.read(FORECAST)
    q3.committed(FORECAST, *(Path(f[key]) for f in manifest["folds"] for key in ("path", "model")))
    if manifest["config"] != DIGEST(CONFIG) or manifest["prefix"] != DIGEST(PREFIX):
        raise ValueError("partition-memory forecast used a different input contract")
    for fold in manifest["folds"]:
        if any(DIGEST(Path(fold[key])) != fold[f"{key}_hash"] for key in ("path", "model")):
            raise ValueError("sealed forecast or physical state model changed")
    return manifest


def summarize(cfg, records):
    by_query = {}
    for r in records:
        key = r["cluster"], r["query"], r["seed"]
        group = by_query.setdefault(key, {})
        if r["arm"] in group:
            raise ValueError("duplicated query/seed/arm in calibrated comparison")
        group[r["arm"]] = r
    valid = [r for r in by_query.values() if set(r) == set(ARMS) and all(r[a]["primary"] is not None for a in ARMS)]
    names = "primary", "w1_normalized", "acf_rmse"
    values = q3.support.equal_clusters((r["split_memory"]["cluster"], [[r[a][m] for m in names] for a in ARMS])
                                      for r in valid)
    means = values.mean(0)
    cells = np.random.default_rng(cfg["seed"]).integers(len(values), size=(cfg["bootstrap_draws"], len(values)))
    draws = values[cells].mean(1)
    paired = {}
    for new, old in CONTRASTS:
        i, j = ARMS.index(new), ARMS.index(old)
        paired[old] = dict(relative_improvement=float(1-means[i, 0]/means[j, 0]),
            differences={m: dict(delta=float(means[i, k]-means[j, k]),
                ci95=np.quantile(draws[:, i, k]-draws[:, j, k], [.025, .975]).tolist()) for k, m in enumerate(names)})
    diagnostics = "subgroup_fraction", "complement_fraction", "dispersion", "mean_abs_step", "co_movement", "boundary"
    physical = {a: {k: dict(zip(diagnostics, q3.support.equal_clusters((r[a]["cluster"], r[a][k])
                 for r in valid).mean(0), strict=True)) for k in ("native", "generated")} for a in TRIAL}
    return dict(metrics={a: dict(zip(names, means[i], strict=True)) for i, a in enumerate(ARMS)}, paired=paired,
                physical=physical, clusters=len(values), pairs=len(by_query), finite_pairs=len(valid),
                windows=sum(r["windows"] for r in records if r["arm"] == "split_memory" and r["seed"] == cfg["seeds"][0]))


def score():
    cfg = config()
    manifest = load_forecasts()
    prefix = READZ(PREFIX)["rows"]
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    records = [r for r in READZ(correction.RAW) if r["arm"] in REFERENCE]
    tick = perf_counter()
    for fold in manifest["folds"]:
        physical = READZ(prior.data_path(fold["index"]))
        model = READZ(Path(fold["model"]))
        with np.load(fold["path"]) as f:
            total, subgroup = f["total"], f["subgroup"]
            for i, (cluster, name) in enumerate(fold["refs"]):
                if cluster in model["fit_groups"] or cfg["folds"][cluster] != fold["index"]:
                    raise ValueError("partition-memory score entered one of its fitting groups")
                packet = prefix[cluster][name]
                native_total, native_group = correction.native_window(cfg, packet, physical[cluster][name], NATIVE)
                _, swap_group = correction.native_window(cfg, packet, physical[cluster][name], SWAP)
                registered_total = np.rint(np.asarray([labels[cluster, name][t] for t in packet["origins"]])*packet["edges"])
                if not np.array_equal(registered_total, native_total):
                    raise ValueError("partition-memory evaluator changed the original target")
                for p, seed in enumerate(cfg["seeds"]):
                    for j, arm in enumerate(TRIAL):
                        native = swap_group if arm == "swap_refit" else native_group
                        result = prior.old.metrics(cfg, total[i, p, j], native_total, packet["edges"], model["scale"])
                        records.append(dict(cluster=cluster, query=name, seed=seed, arm=arm, windows=len(native_total),
                            native=correction.path_statistics(packet, native_total, native).tolist(),
                            generated=correction.path_statistics(packet, total[i, p, j], subgroup[i, p, j]).tolist(), **result))
    result = summarize(cfg, records)
    if (result["pairs"], result["windows"], result["clusters"]) != (720, 3360, 120):
        raise ValueError("partition-memory score changed the registered denominator")
    q3.seal(RAW, records)
    WRITE(SUMMARY, dict(result=result, raw=DIGEST(RAW), predictions=DIGEST(FORECAST), wall_s=perf_counter()-tick))


def verify():
    cfg = config()
    q3.committed(RAW, SUMMARY)
    manifest = load_forecasts()
    prefix = READZ(PREFIX)["rows"]
    count = 0
    for fold in manifest["folds"]:
        models = READZ(Path(fold["model"]))["models"]
        clips = Counter()
        with np.load(fold["path"]) as f:
            total, subgroup = f["total"], f["subgroup"]
            for i, (cluster, name) in enumerate(fold["refs"]):
                packet = prefix[cluster][name]
                a, b, c = forecast_query(cfg, models, cluster, name, packet)
                if not np.array_equal(total[i], a) or not np.array_equal(subgroup[i], b):
                    raise ValueError("partition-memory path did not replay exactly")
                complement = a.astype(int)-b
                if np.any(b > packet["selected"]) or np.any((complement < 0) | (complement > packet["edges"]-packet["selected"])):
                    raise ValueError("partition-memory path violated physical capacity")
                count += a.size + b.size
                clips.update(c)
        if clips != Counter(fold["clips"]):
            raise ValueError("partition-memory support corrections did not replay")
    if summarize(cfg, READZ(RAW)) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("partition-memory score summary did not replay")
    WRITE(AUDIT, dict(exact=True, coordinate_components=count, folds=len(manifest["folds"])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "prefix", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "forecast":
        forecast(args.workers)
    else:
        {"freeze": freeze, "prefix": collect_prefixes, "score": score, "verify": verify}[args.stage]()
