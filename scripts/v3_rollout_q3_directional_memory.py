"""Screen equal-storage symmetric and directional Q3 history compression on R1."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_directional_memory import fit_directional, rollout_directional
from prism.v3.q3_partition_memory import validate_counts
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_rollout_q3_partition_memory as parent


q3, prior, correction = parent.q3, parent.prior, parent.correction
readz, write, digest = parent.READZ, parent.WRITE, parent.DIGEST
DEST = parent.DEST.with_name("atlas_v3_q3_directional_memory_v1")
CONFIG, FORECAST, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "forecasts.json", "scores.json.gz", "summary.json", "audit.json"))
NATIVE, SWAP = parent.NATIVE, parent.SWAP
CONTROLS = ("split_memory", "swap_refit", "time", "memory3")
ARMS = ("longer", "directional", "selected", "selected_swap")
PAIRS = (("longer", "split_memory"), ("directional", "split_memory"), ("selected", "split_memory"),
         ("selected", "selected_swap"), ("selected", "swap_refit"), ("selected", "time"), ("selected", "memory3"))
OFFERS = {
    "baseline": ((1, 1), (1, 1)),
    "long_q": ((2, 2), (1, 1)),
    "longer_q": ((4, 4), (1, 1)),
    "long_g": ((1, 1), (2, 2)),
    "longer_g": ((1, 1), (4, 4)),
    "long_both": ((2, 2), (2, 2)),
    "longer_both": ((4, 4), (4, 4)),
    "slow_q_rise": ((4, 1), (1, 1)),
    "slow_q_fall": ((1, 4), (1, 1)),
    "slow_g_rise": ((1, 1), (4, 1)),
    "slow_g_fall": ((1, 1), (1, 4)),
    "slow_both_rise": ((4, 1), (4, 1)),
    "slow_both_fall": ((1, 4), (1, 4)),
}


def freeze():
    old = parent.config()
    manifest = parent.load_forecasts()
    src = (Path(__file__), Path("prism/v3/q3_directional_memory.py"), Path("prism/v3/q3_partition_memory.py"),
           Path("prism/v3/q3_partition_relaxation.py"), Path(prior.__file__), Path(parent.__file__),
           parent.CONFIG, parent.PREFIX, parent.FORECAST, parent.RAW, q3.LABELS, prior.PRED,
           *(Path(r[k]) for r in manifest["folds"] for k in ("model", "path")),
           *(prior.data_path(i) for i in range(5)))
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "ridge", "pooling",
            "recursions", "bootstrap_draws")
    write(CONFIG, dict(**{k: old[k] for k in keys}, commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in src}, arms=ARMS, references=CONTROLS,
        pairs=PAIRS, parameter_order="rows q,g; columns response to values at or above, or below the current memory",
        rates=OFFERS, layout_budget_bytes=32, previous_24_byte_reference="memory3",
        scope="Original 120 R1 groups, five original fit/calibration/held splits, 3,360 held windows. "
              "Use original 21 prefix frames, 50 0.1-ns steps, three seeds and eight draws. "
              "The independent development and confirmation sets are excluded.",
        calibration="Use the previous split-memory per-fold baseline (one tuned choice for each fixed support). "
                    "Freeze its fitted independent-noise multiplier for all new candidates on that support. "
                    "Vary q/g half-lives only, refit same drift and covariance family. "
                    "Rank all candidates in the original independent R1 calibration fold by the unchanged Q3 path score. "
                    "Archive best longer, best directional, best including baseline, and best disjoint-support choices.",
        assessment="Primary screening requires at least 5% reduction and an upper paired 95% bound below zero "
                   "for selected vs existing split memory, time and memory3. Report selected vs its equal-search "
                   "disjoint support separately. Estimate current R1 headroom; no inference uses held raw future."))


def registered():
    c = q3.base.read(CONFIG)
    if any(digest(Path(p)) != expected for p, expected in c["sources"].items()):
        raise ValueError("directional Q3 inputs changed after registration")
    return c


def generate(packet, mapping, model, noise):
    return rollout_directional(model, packet["total"], packet["groups"][mapping], packet["edges"],
                               packet["selected"], noise)


def fit_candidates(cfg, training, mapping, baseline, choice):
    traces = [(q["total"], q["groups"][mapping], q["edges"], q["selected"]) for group in training.values()
              for q in group.values()]
    half_q, half_g, noise = choice
    base_half = np.array([half_q, half_g])[:, None]
    result = {"baseline": baseline}
    for name, rates in cfg["rates"].items():
        if name == "baseline":
            continue
        fit = fit_directional(traces, width=cfg["observed"], dt=cfg["stride_ns"], half=base_half*np.asarray(rates),
                              ridge=cfg["ridge"], pooling=cfg["pooling"], recursions=cfg["recursions"])
        if fit["count"] != baseline["count"]:
            raise ValueError("memory candidate changed the fitted transition denominator")
        result[name] = adjust_partition(fit, damping=1., noise=noise)
    return result


def calibrate(cfg, models, calibration, prefix, mapping, scale):
    records = []
    orders = tuple(models)
    for cluster, queries in calibration.items():
        for task, trace in queries.items():
            packet = prefix[cluster][task]
            truth, _ = correction.native_window(cfg, packet, trace, mapping)
            for seed in cfg["seeds"]:
                innovations = prior.innovations(cfg, cluster, task, seed, len(truth))
                scores = []
                for a in orders:
                    total, _, _ = generate(packet, mapping, models[a], innovations)
                    scored = prior.old.metrics(cfg, total, truth, packet["edges"], scale)
                    if scored["primary"] is None or scored["failed_paths"]:
                        raise ValueError("directional memory failed original calibration score")
                    scores.append(scored["primary"])
                records.append((cluster, scores))
    risks = dict(zip(orders, q3.support.equal_clusters(records).mean(0), strict=True))
    symmetric = [a for a, v in cfg["rates"].items() if a != "baseline" and all(x == y for x, y in v)]
    directional = [a for a in orders if a != "baseline" and a not in symmetric]
    chosen = dict(longer=min(symmetric, key=risks.get), directional=min(directional, key=risks.get),
                  selected=min(orders, key=risks.get))
    return chosen, risks


def query_paths(cfg, cluster, task, packet, models):
    totals, subsets, clips = [], [], Counter()
    for seed in cfg["seeds"]:
        noise = prior.innovations(cfg, cluster, task, seed, len(packet["origins"]))
        rows = []
        for arm in ARMS:
            mapping = SWAP if arm == "selected_swap" else NATIVE
            total, local, count = generate(packet, mapping, models[arm], noise)
            validate_counts(total, local, packet["edges"], packet["selected"])
            rows.append((total, local))
            clips[arm] += count
        totals.append(np.stack([r[0] for r in rows]))
        subsets.append(np.stack([r[1] for r in rows]))
    return np.stack(totals), np.stack(subsets), clips


def forecast_fold(job):
    cfg, frozen, partition, prefix = job
    idx, tune = frozen["index"], (frozen["index"]+1) % 5
    base = readz(Path(frozen["model"]))
    train = {g: row for i in range(5) if i not in (idx, tune) for g, row in readz(prior.data_path(i)).items()}
    cal = readz(prior.data_path(tune))
    hold = {g for g, _ in frozen["refs"]}
    if (set(train) != set(base["fit_groups"]) or set(train) != set(partition["fit_groups"])
            or set(cal) != set(partition["calibration_groups"]) or (set(train) | set(cal)) & hold
            or set(train) & set(cal)):
        raise ValueError("directional memory did not preserve the frozen fold isolation")
    models, scales, choices, risks = {}, base["scale"], {}, {}
    tick = perf_counter()
    fitted = {m: fit_candidates(cfg, train, m, base["models"][m], frozen["choices"][m]) for m in (NATIVE, SWAP)}
    fit_s = perf_counter()-tick
    tick = perf_counter()
    for mapping, entries in fitted.items():
        choices[mapping], risks[mapping] = calibrate(cfg, entries, cal, prefix, mapping, scales)
    calibration_s = perf_counter()-tick
    models = {a: fitted[NATIVE][choices[NATIVE][a]] for a in ARMS[:-1]}
    models["selected_swap"] = fitted[SWAP][choices[SWAP]["selected"]]
    destination = DEST/f"fit_{idx}.json.gz"
    q3.seal(destination, dict(config=digest(CONFIG), chosen=models, offers=fitted, scale=scales, fit_groups=sorted(train),
                              calibration_groups=sorted(cal), held_groups=sorted(hold)))
    totals, subsets, clips = [], [], Counter()
    tick = perf_counter()
    for cluster, task in frozen["refs"]:
        a, b, c = query_paths(cfg, cluster, task, prefix[cluster][task], models)
        totals.append(a)
        subsets.append(b)
        clips.update(c)
    path = DEST/f"paths_{idx}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, total=np.stack(totals), subgroup=np.stack(subsets))
    return dict(index=idx, refs=frozen["refs"], model=str(destination), sha_model=digest(destination), path=str(path),
                sha_path=digest(path), choices=choices, parent=frozen["choices"], calibration_risk=risks, clips=clips,
                fit_s=fit_s, calibration_s=calibration_s, inference_s=perf_counter()-tick)


def forecast(workers):
    cfg = registered()
    q3.committed(CONFIG, parent.PREFIX)
    original, partition = parent.load_forecasts(), prior.load_seal()
    prefix = readz(parent.PREFIX)["rows"]
    tick = perf_counter()
    jobs = ((cfg, a, b, prefix) for a, b in zip(original["folds"], partition["folds"], strict=True))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        output = list(pool.map(forecast_fold, jobs))
    write(FORECAST, dict(config=digest(CONFIG), folds=output, wall_s=perf_counter()-tick, workers=workers))


def checked():
    f = q3.base.read(FORECAST)
    q3.committed(FORECAST, *(Path(r[k]) for r in f["folds"] for k in ("model", "path")))
    if f["config"] != digest(CONFIG) or any(digest(Path(r[k])) != r["sha_"+k]
                                           for r in f["folds"] for k in ("model", "path")):
        raise ValueError("sealed directional fit or path changed")
    return f


def score_rows(cfg, forecast):
    prefix = readz(parent.PREFIX)["rows"]
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in readz(q3.LABELS)["rows"] for q in r["queries"]}
    records = [r for r in readz(parent.RAW) if r["arm"] in CONTROLS]
    for row in forecast["folds"]:
        physical = readz(prior.data_path(row["index"]))
        fit = readz(Path(row["model"]))
        with np.load(row["path"]) as saved:
            for (cluster, task), total, local in zip(row["refs"], saved["total"], saved["subgroup"], strict=True):
                if (cluster not in fit["held_groups"] or cluster in fit["fit_groups"]
                        or cluster in fit["calibration_groups"]):
                    raise ValueError("a held cluster was used in fit or calibration")
                packet = prefix[cluster][task]
                truth, group = correction.native_window(cfg, packet, physical[cluster][task], NATIVE)
                _, swap = correction.native_window(cfg, packet, physical[cluster][task], SWAP)
                archived = np.rint(np.asarray([labels[cluster, task][t] for t in packet["origins"]])*packet["edges"])
                if not np.array_equal(truth, archived):
                    raise ValueError("directional memory scoring changed original task labels")
                primary = {a: correction.path_statistics(packet, truth, p).tolist()
                           for a, p in ((NATIVE, group), (SWAP, swap))}
                for seed, totals, subsets in zip(cfg["seeds"], total, local, strict=True):
                    for a, q, g in zip(ARMS, totals, subsets, strict=True):
                        metrics = prior.old.metrics(cfg, q, truth, packet["edges"], fit["scale"])
                        native = primary[SWAP if a == "selected_swap" else NATIVE]
                        records.append(dict(arm=a, cluster=cluster, query=task, seed=seed, windows=len(truth),
                                           native=native, generated=correction.path_statistics(packet, q, g).tolist(),
                                           **metrics))
    if len(records) != 720*(len(ARMS)+len(CONTROLS)):
        raise ValueError("directional score changed its original query/seed denominator")
    return records


def summarize(cfg, rows):
    names = (*CONTROLS, *ARMS)
    score_names = ("primary", "w1_normalized", "acf_rmse")
    by_pair = defaultdict(dict)
    for row in rows:
        key = (row["cluster"], row["query"], row["seed"])
        if row["arm"] in by_pair[key]:
            raise ValueError("duplicate directional Q3 score")
        by_pair[key][row["arm"]] = row
    valid = [(k, block) for k, block in by_pair.items() if set(block) == set(names)
             and all(row["primary"] is not None for row in block.values())]
    scores = q3.support.equal_clusters((key[0], [[block[a][m] for m in score_names] for a in names])
                                       for key, block in valid)
    means = scores.mean(0)
    random = np.random.default_rng(cfg["seed"])
    boot = random.integers(len(scores), size=(cfg["bootstrap_draws"], len(scores)))
    draws = scores[boot].mean(1)
    paired = {}
    for a, b in PAIRS:
        i, j = names.index(a), names.index(b)
        paired[f"{a}-{b}"] = dict(delta=float(means[i, 0]-means[j, 0]),
            ci95=np.quantile(draws[:, i, 0]-draws[:, j, 0], [.025, .975]).tolist(),
            relative_improvement=float(1-means[i, 0]/means[j, 0]))
    diag = ("subgroup_fraction", "complement_fraction", "dispersion", "mean_abs_step", "co_movement", "boundary")
    diagnostics = {a: {k: dict(zip(diag, q3.support.equal_clusters((t[0], record[a][k])
                   for t, record in valid).mean(0), strict=True)) for k in ("native", "generated")} for a in ARMS}
    needed = (paired[f"selected-{ref}"] for ref in ("split_memory", "time", "memory3"))
    gate = all(r["relative_improvement"] >= .05 and r["ci95"][1] < 0 for r in needed)
    failed_paths = {a: sum(t[a]["failed_paths"] for _, t in valid) for a in names}
    return dict(metrics={a: dict(zip(score_names, row, strict=True)) for a, row in zip(names, means, strict=True)},
                paired=paired, physical=diagnostics, passed=gate and len(valid)==len(by_pair) and not any(failed_paths.values()),
                pairs=len(by_pair), valid=len(valid), clusters=len(scores), failed_paths=failed_paths,
                windows=sum(x["windows"] for x in rows if x["arm"] == "selected" and x["seed"] == cfg["seeds"][0]))


def score():
    cfg, pred = registered(), checked()
    begin = perf_counter()
    records = score_rows(cfg, pred)
    result = summarize(cfg, records)
    if (result["pairs"], result["clusters"], result["windows"]) != (720, 120, 3360):
        raise ValueError("directional R1 samples differ from the original roster")
    q3.seal(RAW, records)
    write(SUMMARY, dict(result=result, raw=digest(RAW), forecast=digest(FORECAST), wall_s=perf_counter()-begin))


def verify_fold(job):
    cfg, f, prefix, archived = job
    models = readz(Path(f["model"]))
    original = readz(Path(archived["model"]))
    count, control, clips = 0, 0, Counter()
    with np.load(f["path"]) as saved, np.load(archived["path"]) as prior_paths:
        target, subgroup = saved["total"], saved["subgroup"]
        old_target, old_subgroup = prior_paths["total"], prior_paths["subgroup"]
        for i, (cluster, task) in enumerate(f["refs"]):
            packet = prefix[cluster][task]
            a, b, c = query_paths(cfg, cluster, task, packet, models["chosen"])
            if not np.array_equal(target[i], a) or not np.array_equal(subgroup[i], b):
                raise ValueError("directional Q3 forecasts did not replay")
            count += a.size + b.size
            clips.update(c)
            for seed_i, seed in enumerate(cfg["seeds"]):
                noise = prior.innovations(cfg, cluster, task, seed, len(packet["origins"]))
                for j, mapping in enumerate((NATIVE, SWAP)):
                    baseline = models["offers"][mapping]["baseline"]
                    if baseline != original["models"][mapping]:
                        raise ValueError("old split-memory model weights changed")
                    total, group, _ = generate(packet, mapping, baseline, noise)
                    if (not np.array_equal(total, old_target[i, seed_i, j])
                            or not np.array_equal(group, old_subgroup[i, seed_i, j])):
                        raise ValueError("old split-memory path did not reproduce in the new budget screen")
                    control += total.size+group.size
    if clips != Counter(f["clips"]):
        raise ValueError("directional clipping audit did not replay")
    return count, control


def verify(workers):
    cfg, pred = registered(), checked()
    q3.committed(RAW, SUMMARY)
    prefix = readz(parent.PREFIX)["rows"]
    old = parent.load_forecasts()
    if any(f["refs"] != g["refs"] for f, g in zip(pred["folds"], old["folds"], strict=True)):
        raise ValueError("forecast identity differs from original held fold")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = list(pool.map(verify_fold, ((cfg, f, prefix, g)
                    for f, g in zip(pred["folds"], old["folds"], strict=True))))
    records = score_rows(cfg, pred)
    if records != readz(RAW) or summarize(cfg, records) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("directional Q3 raw or summarized scores did not replay")
    write(AUDIT, dict(exact=True, windows=3360, forecasts=sum(x[0] for x in count),
                      archived_control=sum(x[1] for x in count), folds=len(count)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage in ("forecast", "verify"):
        {"forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
