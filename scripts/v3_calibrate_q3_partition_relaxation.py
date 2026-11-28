"""Select a subgroup relaxation correction and score it on the original Q3 windows."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_contact_partition import generate_partition
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_audit_q3_partition_paths as physical
from scripts import v3_rollout_q3_contact_partition as prior


q3, READZ, WRITE, DIGEST = prior.q3, prior.READZ, prior.WRITE, prior.DIGEST
DEST = prior.DEST.with_name("atlas_v3_q3_partition_relaxation_v1")
CONFIG, FORECAST, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "forecasts.json", "scores.json.gz", "summary.json", "audit.json"))
NATIVE, SWAP = "boundary/native", "boundary/swap"
ORIGINAL = ("subgroup", "swap_refit", "memory3", "time")
NEW = ("restoring", "innovation", "joint", "swap_joint")
ARMS = (*ORIGINAL, *NEW)
COMPARISONS = (("joint", "subgroup"), ("joint", "swap_joint"), ("joint", "memory3"), ("joint", "time"),
               ("restoring", "subgroup"), ("innovation", "subgroup"), ("joint", "restoring"),
               ("joint", "innovation"), ("swap_joint", "swap_refit"))


def freeze():
    cfg = prior.registered()
    forecast = prior.load_seal()
    traces = q3.base.read(prior.TRACES)
    files = (Path(__file__), Path("prism/v3/q3_partition_relaxation.py"), Path(physical.__file__),
             prior.CONFIG, prior.TRACES, prior.PRED, prior.RAW, prior.SUMMARY, q3.LABELS,
             *(Path(path) for path in traces["files"]),
             *(Path(f[key]) for f in forecast["folds"] for key in ("model", "forecasts")))
    keys = "folds", "seeds", "seed", "draws", "lags", "horizon", "observed", "stride_ns", "bootstrap_draws"
    WRITE(CONFIG, dict(**{k: cfg[k] for k in keys}, commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        damping=(1., 1.5, 2., 2.75), independent_noise=(1., .75, .5, .25),
        arms=ARMS, dynamic_bytes={name: 24 if name == "memory3" else 32 for name in ARMS},
        split="Reuse the original three-fit, one-calibration, one-score groups for each R1 fold. The Q3 task and "
              "holdout windows are reused from the partition discovery experiment. No development or confirmation reads.",
        objective="Mean of relative absolute errors in RMS within-path subgroup dispersion and mean absolute subgroup "
                  "step size. Relative denominators are the native summary plus one whole-network count unit. Cluster-" 
                  "equal over calibration queries. Scope is preserved at each fold and uses the same 16 combinations "
                  "for the original and the refitted disjoint support. Ties favor the original coefficients.",
        intervention="Scale only the subgroup drift (leave the Q-conditioned fixed point intact) and/or reduce only its "
                     "independent Cholesky term. The aggregate conditional mean, aggregate noise, shared covariation and "
                     "lattice projection stay fixed. No additional persistent state.",
        scoring="Hold the primary Q3 normalized-W1 + ACF / 2 unchanged and report physical path diagnostics separately. "
                "The original 5% screen against both temporal baselines and paired disjoint-support comparison still apply."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("Q3 relaxation inputs changed")
    return cfg


def policy_grid(cfg):
    return tuple(product(cfg["damping"], cfg["independent_noise"]))


def proposals(snapshot, binding, grid):
    model = snapshot["partition"][binding]
    return {choice: adjust_partition(model, damping=choice[0], noise=choice[1]) for choice in grid}


def one_seed(packet, binding, model, noise):
    return generate_partition(model, np.asarray(packet["past"]), packet["edges"], packet["selected"],
                              packet["subgroup"][binding], noise)


def native_window(cfg, packet, trace, binding):
    indices = np.asarray(packet["origins"])[:, None] + np.arange(1, cfg["horizon"] + 1)
    return np.asarray(trace["total"])[indices], np.asarray(trace["groups"][binding])[indices]


def path_statistics(packet, total, group):
    return physical.statistics(total, group, packet["edges"], packet["selected"])


def calibrate(cfg, snapshot, cal, prefixes):
    grid = policy_grid(cfg)
    selections = {}
    scores = {}
    for binding in (NATIVE, SWAP):
        candidates = proposals(snapshot, binding, grid)
        rows = []
        for cluster, queries in cal.items():
            for name, entry in queries.items():
                packet = prefixes[cluster][name]
                args = cfg, cluster, name
                draws = [prior.innovations(*args, seed, len(packet["origins"])) for seed in cfg["seeds"]]
                truth = path_statistics(packet, *native_window(cfg, packet, entry, binding))[[2, 3]]
                losses = []
                for model in candidates.values():
                    stats = np.array([path_statistics(packet, *one_seed(packet, binding, model, noise)[:2])
                                      [[2, 3]] for noise in draws])
                    errors = abs(stats.mean(0) - truth) / (truth + 1. / packet["edges"])
                    losses.append(float(errors.mean()))
                rows.append((cluster, losses))
        risk = dict(zip(grid, q3.support.equal_clusters(rows).mean(0), strict=True))
        scores[binding] = [[list(choice), risk[choice]] for choice in grid]
        selections[binding] = dict(joint=min(grid, key=risk.get),
            restoring=min((c for c in grid if c[1] == 1.), key=risk.get),
            innovation=min((c for c in grid if c[0] == 1.), key=risk.get))
    return selections, scores


def chosen_models(snapshot, selection):
    chosen = {}
    for arm in NEW:
        binding, action = (SWAP, "joint") if arm == "swap_joint" else (NATIVE, arm)
        damping, noise = selection[binding][action]
        chosen[arm] = adjust_partition(snapshot["partition"][binding], damping=damping, noise=noise)
    return chosen


def generate_query(cfg, models, cluster, name, packet):
    totals, subgroup = [], []
    clips = Counter()
    for seed in cfg["seeds"]:
        noise = prior.innovations(cfg, cluster, name, seed, len(packet["origins"]))
        one_total, one_group = [], []
        for arm in NEW:
            binding = SWAP if arm == "swap_joint" else NATIVE
            target, group, clipped = one_seed(packet, binding, models[arm], noise)
            one_total.append(target)
            one_group.append(group)
            clips[arm] += clipped
        totals.append(np.stack(one_total))
        subgroup.append(np.stack(one_group))
    return np.stack(totals), np.stack(subgroup), clips


def forecast_fold(job):
    cfg, fold, prefixes = job
    idx = fold["index"]
    tune = (idx + 1) % 5
    case_ids = {r[0] for r in fold["refs"]}
    if case_ids != {k for k, v in cfg["folds"].items() if v == idx}:
        raise ValueError("held Q3 cohort changed")
    cal = READZ(prior.data_path(tune))
    if set(cal) != set(fold["calibration_groups"]) or set(cal) & case_ids:
        raise ValueError("calibration overlaps held groups or changed denominator")
    snapshot = READZ(Path(fold["model"]))
    if snapshot["selected"] != "boundary":
        raise ValueError("relaxation applies to the originally selected fixed boundary subgroup")
    tick = perf_counter()
    selection, losses = calibrate(cfg, snapshot, cal, prefixes)
    models = chosen_models(snapshot, selection)
    fit_s = perf_counter() - tick
    total, subgroup = [], []
    clips = Counter()
    start = perf_counter()
    for cluster, name in fold["refs"]:
        a, b, counts = generate_query(cfg, models, cluster, name, prefixes[cluster][name])
        total.append(a)
        subgroup.append(b)
        clips.update(counts)
    path = DEST / f"paths_{idx}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, total=np.stack(total), subgroup=np.stack(subgroup))
    return dict(index=idx, refs=fold["refs"], path=str(path), path_sha=DIGEST(path), calibration=selection,
                loss=losses, clips=clips, calibration_s=fit_s, forecast_s=perf_counter() - start)


def forecast(workers):
    cfg = registered()
    q3.committed(CONFIG)
    archive = prior.load_seal()
    prefixes = READZ(prior.PREFIX)
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(forecast_fold, ((cfg, f, prefixes) for f in archive["folds"])))
    WRITE(FORECAST, dict(config=DIGEST(CONFIG), original=DIGEST(prior.PRED), folds=folds,
                        workers=workers, wall_s=perf_counter() - tick))


def checked_forecast():
    forecast = q3.base.read(FORECAST)
    q3.committed(FORECAST, *(Path(f["path"]) for f in forecast["folds"]))
    if (forecast["config"] != DIGEST(CONFIG) or forecast["original"] != DIGEST(prior.PRED)
            or any(DIGEST(Path(f["path"])) != f["path_sha"] for f in forecast["folds"])):
        raise ValueError("sealed relaxation forecast changed")
    return forecast


def summarize(cfg, records):
    by_key = {}
    for row in records:
        by_key.setdefault((row["cluster"], row["query"], row["seed"]), {})[row["arm"]] = row
    metrics = ("primary", "w1_normalized", "acf_rmse")
    valid = [r for r in by_key.values() if set(r) == set(ARMS) and all(r[a]["primary"] is not None for a in ARMS)]
    cube = q3.support.equal_clusters((r["joint"]["cluster"], [[r[a][m] for m in metrics] for a in ARMS]) for r in valid)
    means = cube.mean(0)
    picks = np.random.default_rng(cfg["seed"]).integers(len(cube), size=(cfg["bootstrap_draws"], len(cube)))
    boot = cube[picks].mean(1)
    contrasts = {}
    for l, r in COMPARISONS:
        i, j = ARMS.index(l), ARMS.index(r)
        diffs = [dict(delta=float(means[i, k] - means[j, k]),
                      ci95=np.quantile(boot[:, i, k] - boot[:, j, k], [.025, .975]).tolist())
                 for k in range(len(metrics))]
        contrasts[f"{l}-{r}"] = dict(zip(metrics, diffs, strict=True)) | {"primary_rel_gain": float(1 - means[i, 0] / means[j, 0])}
    physical_keys = "subgroup_fraction", "complement_fraction", "dispersion", "mean_abs_step", "step_comovement", "boundary"
    physical_ = {}
    for arm in NEW:
        physical_[arm] = {name: dict(zip(physical_keys, q3.support.equal_clusters(
            (r[arm]["cluster"], r[arm][name]) for r in valid).mean(0), strict=True))
            for name in ("native", "generated")}
    return dict(metrics={a: dict(zip(metrics, means[i], strict=True)) for i, a in enumerate(ARMS)},
                contrasts=contrasts, physical=physical_, clusters=len(cube), common_finite=len(valid),
                pairs=len(by_key), windows=sum(r["windows"] for r in records if r["arm"] == "joint" and r["seed"] == cfg["seeds"][0]))


def score():
    cfg = registered()
    packed = checked_forecast()
    tick = perf_counter()
    original = {f["index"]: f for f in prior.load_seal()["folds"]}
    prefixes = READZ(prior.PREFIX)
    rows = [r for r in READZ(prior.RAW) if r["arm"] in ORIGINAL]
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    for fold in packed["folds"]:
        idx = fold["index"]
        old = original[idx]
        if fold["refs"] != old["refs"]:
            raise ValueError("held Q3 row identity changed")
        scale = READZ(Path(old["model"]))["scale"]
        native = READZ(prior.data_path(idx))
        with np.load(fold["path"]) as pred:
            total, subgroup = pred["total"], pred["subgroup"]
            for k, (cluster, name) in enumerate(fold["refs"]):
                packet = prefixes[cluster][name]
                trace = native[cluster][name]
                ref_q, ref_g = native_window(cfg, packet, trace, NATIVE)
                _, swap_g = native_window(cfg, packet, trace, SWAP)
                sealed = np.rint(np.asarray([labels[cluster, name][i] for i in packet["origins"]]) * packet["edges"])
                if not np.array_equal(sealed, ref_q):
                    raise ValueError("held trajectory does not reproduce the independent Q3 target")
                for p, seed in enumerate(cfg["seeds"]):
                    for j, arm in enumerate(NEW):
                        target, group = total[k, p, j], subgroup[k, p, j]
                        binding = swap_g if arm == "swap_joint" else ref_g
                        rows.append(dict(cluster=cluster, query=name, seed=seed, arm=arm, windows=len(ref_q),
                            native=path_statistics(packet, ref_q, binding).tolist(),
                            generated=path_statistics(packet, target.astype(float), group.astype(float)).tolist(),
                            **prior.old.metrics(cfg, target, ref_q, packet["edges"], scale)))
    stats = summarize(cfg, rows)
    if stats["pairs"] != 720 or stats["windows"] != 3360:
        raise ValueError("original Q3 scoring denominator changed")
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(result=stats, forecasts=DIGEST(FORECAST), raw=DIGEST(RAW), score_s=perf_counter() - tick))


def verify():
    cfg = registered()
    q3.committed(RAW, SUMMARY)
    manifest = checked_forecast()
    originals = {f["index"]: f for f in prior.load_seal()["folds"]}
    prefixes = READZ(prior.PREFIX)
    values, clip_checks = 0, 0
    for fold in manifest["folds"]:
        old = originals[fold["index"]]
        models = chosen_models(READZ(Path(old["model"])), fold["calibration"])
        clips = Counter()
        with np.load(fold["path"]) as f:
            stored_total, stored_group = f["total"], f["subgroup"]
            for i, (cluster, name) in enumerate(fold["refs"]):
                packet = prefixes[cluster][name]
                total, subgroup, query_clips = generate_query(cfg, models, cluster, name, packet)
                if not np.array_equal(total, stored_total[i]) or not np.array_equal(subgroup, stored_group[i]):
                    raise ValueError("held path did not replay")
                complement = total.astype(int) - subgroup
                if (subgroup > packet["selected"]).any() or ((complement < 0) | (complement > packet["edges"] - packet["selected"])).any():
                    raise ValueError("subgroup or complement lacks physical support")
                values += total.size + subgroup.size
                clips.update(query_clips)
        if clips != Counter(fold["clips"]):
            raise ValueError("physical support checks did not replay")
        clip_checks += len(clips)
    if q3.base.read(SUMMARY)["result"] != summarize(cfg, READZ(RAW)):
        raise ValueError("relaxation score summary changed")
    WRITE(AUDIT, dict(exact=True, values=values, fold_arms_with_clipping_audited=clip_checks))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "forecast":
        forecast(args.workers)
    else:
        {"freeze": freeze, "score": score, "verify": verify}[args.stage]()
