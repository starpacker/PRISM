"""Compare equal-byte residual extensions of the frozen Q3 specialist."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_anchored_bundle as anchor
from prism.v3 import q3_packed_bundle as checked_counts
from scripts import v3_screen_q3_packed_bundle as prior


q3, memory, local = prior.q3, prior.memory, prior.previous
READZ, WRITE, DIGEST = prior.READZ, prior.WRITE, prior.DIGEST
DEST = prior.DEST.with_name("atlas_v3_q3_anchored_bundle_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in ("config.json", "predictions.json", "scores.json.gz",
                                                      "summary.json", "audit.json"))
ROLES = {"space": ("second", .3), "swap": ("swap", .3), "time": (None, 1.4)}
PATHS = (*ROLES, "zero")
REFERENCE = ("packed_space", "toggle_specialist", "packed_time")
POLICIES = ("protected", "space_or_zero")


def freeze():
    old = prior.config()
    old_forecast = local.checked()
    files = (Path(__file__), Path(anchor.__file__), prior.CONFIG, prior.PREFIX, prior.RAW, local.CONFIG,
             local.PRED, local.RAW, q3.LABELS, *(prior.traces_file(i) for i in range(5)),
             *(Path(f[k]) for f in old_forecast["folds"] for k in ("model", "paths")))
    keys = ("folds", "stride_ns", "horizon", "observed", "seeds", "seed", "draws", "lags", "ridge", "recursions",
            "bootstrap_draws", "minimum_relative_gain")
    WRITE(CONFIG, dict(**{k: old[k] for k in keys}, base_commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        support=ROLES, strengths=[.25, .5, 1.], paths=PATHS, bytes=30, base_bytes=20,
        physical_contract="Keep the frozen boundary specialist's normalized drift, innovation and integer "
                          "projection. Add two features derived from the existing 20-byte state plus either "
                          "a second named subgroup and its .3 ns EMA, or the previous total and a 1.4 ns EMA. "
                          "Residualize the additional features on the base covariates. Learn only the correction "
                          "to base drift and the new subgroup's own causal conditional transition. At zero strength "
                          "the second subgroup still evolves without changing old states or outcomes.",
        promotion="Freeze each extension's feedback strength from the original separate calibration fold. "
                  "Report mandatory nonzero arms and acceptance policies that may retain the 20-byte anchor. "
                  "Require original 5 percent relative gain with upper paired CI below zero against equal-byte "
                  "time and both compact specialist controls for advancement. Held R1 only. No external read."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(path)) != sha for path, sha in cfg["sources"].items()):
        raise ValueError("anchored Q3 freeze was modified")
    return cfg


def inputs(row, support):
    auxiliary = row["groups"][support] if support is not None else None
    return row["total"], row["groups"]["boundary"], auxiliary, row["edges"], row["selected"]


def forward(base, model, packet, support, noise, strength):
    return anchor.rollout(base, model, *inputs(packet, support), noise, strength=strength)


def run_fold(job):
    cfg, descriptor, frozen, prefix, traces, save = job
    index = descriptor["index"]
    calibration_index = (index + 1) % 5
    training = {c: r for i, fold in enumerate(traces) if i not in (index, calibration_index)
                for c, r in fold.items()}
    calibration, held = traces[calibration_index], traces[index]
    if (set(training) != set(descriptor["fit_groups"]) or set(calibration) != set(descriptor["calibration_groups"])
            or set(held) != {c for c, _ in descriptor["refs"]}):
        raise ValueError("anchored residual fit crossed original R1 group split")
    reference = READZ(Path(frozen["model"]))
    base = reference["specialist"]["boundary"]
    scale = frozen["scale"]
    start = perf_counter()
    models = {}
    for role, (support, half) in ROLES.items():
        data = [inputs(packet, support) for group in training.values() for packet in group.values()]
        models[role] = anchor.fit(base, data, mode="time" if support is None else "space", half=half,
            recursions=cfg["recursions"], ridge=cfg["ridge"], noise_scale=frozen["setup"][2])
    fit_s = perf_counter()-start
    start = perf_counter()
    choices = [*[(a, s) for a in ROLES for s in cfg["strengths"]], ("zero", 0.)]
    cases = []
    for cluster, pairs in calibration.items():
        for name, trace in pairs.items():
            packet, native = prefix[cluster][name], prior.truth(cfg, trace)
            for seed in cfg["seeds"]:
                noise = prior.innovations(cfg, cluster, name, seed, len(native))
                risks = [prior.loss(cfg, forward(base, models[a if a != "zero" else "space"], packet,
                    ROLES[a if a != "zero" else "space"][0], noise, s)[0], native, packet["edges"], scale)
                    for a, s in choices]
                cases.append((cluster, risks))
    risk = dict(zip(choices, q3.support.equal_clusters(cases).mean(axis=0), strict=True))
    selected = {a: min(cfg["strengths"], key=lambda s: risk[a, s]) for a in ROLES} | {"zero": 0.}
    protected = min(("zero", "space", "time"), key=lambda a: risk[a, selected[a]])
    spatial = min(("zero", "space"), key=lambda a: risk[a, selected[a]])
    policies = dict(protected=protected, space_or_zero=spatial)
    cal_s = perf_counter()-start
    start = perf_counter()
    counts = []
    for cluster, name in descriptor["refs"]:
        packet = prefix[cluster][name]
        by_seed = []
        for seed in cfg["seeds"]:
            noise = prior.innovations(cfg, cluster, name, seed, len(packet["origins"]))
            arms = []
            for a, s in selected.items():
                active = a if a != "zero" else "space"
                q, g, extra = forward(base, models[active], packet, ROLES[active][0], noise, s)
                arms.append(np.stack((q, g, extra if extra is not None else np.zeros_like(q)), axis=-1))
            by_seed.append(np.stack(arms))
        counts.append(np.stack(by_seed))
    trajectories = np.stack(counts)
    meta = dict(index=index, refs=descriptor["refs"], selected=selected, policies=policies, scale=scale,
                calibration=[[a, s, float(v)] for (a, s), v in risk.items()], baseline=frozen["paths"])
    if not save:
        return meta, models, trajectories
    file = DEST / f"paths_{index}.npz"
    model = DEST / f"fit_{index}.json.gz"
    q3.seal(model, models)
    with file.open("xb") as stream:
        np.savez_compressed(stream, paths=trajectories)
    return meta | dict(paths=str(file), paths_sha=DIGEST(file), model=str(model), model_sha=DIGEST(model),
                       fit_s=fit_s, calibration_s=cal_s, generation_s=perf_counter()-start)


def folds(cfg, workers, persist):
    q3.committed(CONFIG, prior.PREFIX, *(prior.traces_file(i) for i in range(5)))
    prefix = READZ(prior.PREFIX)["rows"]
    traces = [READZ(prior.traces_file(i)) for i in range(5)]
    original = memory.prior.load_seal()["folds"]
    recorded = local.checked()["folds"]
    jobs = ((cfg, a, b, prefix, traces, persist) for a, b in zip(original, recorded, strict=True))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(run_fold, jobs)


def forecast(workers):
    cfg = config()
    start = perf_counter()
    snapshots = list(folds(cfg, workers, True))
    WRITE(PRED, dict(config=DIGEST(CONFIG), folds=snapshots, wall_s=perf_counter()-start))


def checked():
    p = q3.base.read(PRED)
    q3.committed(PRED, *(Path(f[key]) for f in p["folds"] for key in ("paths", "model")))
    if p["config"] != DIGEST(CONFIG) or any(DIGEST(Path(f[k])) != f[k+"_sha"] for f in p["folds"]
                                            for k in ("paths", "model")):
        raise ValueError("anchored Q3 forecasts changed after sealing")
    return p


def scored(cfg, prediction):
    original = {(r["cluster"], r["task"], r["seed"]): r["risk"] for r in READZ(prior.RAW)}
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    records = []
    for fold in prediction["folds"]:
        traces = READZ(prior.traces_file(fold["index"]))
        with np.load(fold["paths"]) as new, np.load(fold["baseline"]) as old:
            paths = new["paths"]
            if not np.array_equal(paths[:, :, PATHS.index("zero"), ..., 0], old["total"][:, :, 0, 0]) or not np.array_equal(
                    paths[:, :, PATHS.index("zero"), ..., 1], old["group"][:, :, 0, 0]):
                raise ValueError("zero feedback failed to replay the strong compact specialist")
        for (c, name), windows in zip(fold["refs"], paths, strict=True):
            row = traces[c][name]
            native = prior.truth(cfg, row)
            exact = np.rint(np.asarray([labels[c, name][i] for i in row["origins"]]) * row["edges"])
            if not np.array_equal(native, exact):
                raise ValueError("anchored rollout lost original Q3 task labels")
            for seed, forecasts in zip(cfg["seeds"], windows, strict=True):
                risk = {}
                for a, paths_by_arm in zip(PATHS, forecasts, strict=True):
                    n_groups = 1 if a == "time" else 2
                    checked_counts.validate(paths_by_arm[..., 0], paths_by_arm[..., 1:1+n_groups],
                                            row["edges"], np.full(n_groups, row["selected"]))
                    risk[a] = prior.loss(cfg, paths_by_arm[..., 0], native, row["edges"], fold["scale"])
                ref = original.pop((c, name, seed))
                if risk["zero"] != ref["fixed_specialist"]:
                    raise ValueError("zero feedback changed the specialist's main score")
                risk.update(packed_space=ref["bundle"], toggle_specialist=ref["toggle_specialist"], packed_time=ref["time"])
                risk.update({a: risk[b] for a, b in fold["policies"].items()})
                records.append(dict(cluster=c, task=name, seed=seed, risk=risk, windows=len(native)))
    if original or len(records) != 720:
        raise ValueError("anchored Q3 lost original task windows")
    return records


def summarize(cfg, rows):
    keys = (*PATHS, *REFERENCE, *POLICIES)
    matrix = q3.support.equal_clusters((r["cluster"], [r["risk"][a] for a in keys]) for r in rows)
    sample = np.random.default_rng(cfg["seed"]).integers(len(matrix), size=(cfg["bootstrap_draws"], len(matrix)))
    boot = matrix[sample].mean(axis=1)
    means = dict(zip(keys, matrix.mean(0), strict=True))
    refs = ("time", "zero", "toggle_specialist", "swap", "packed_space")
    contrasts = {}
    for i, arm in enumerate(keys):
        contrasts[arm] = {b: dict(gain=float(1-means[arm]/means[b]), difference=float(means[arm]-means[b]),
            ci95=np.quantile(boot[:, i]-boot[:, keys.index(b)], [.025, .975]).tolist()) for b in refs if b != arm}
    accepted = [a for a in ("space", *POLICIES) if all(contrasts[a][b]["gain"] >= cfg["minimum_relative_gain"]
            and contrasts[a][b]["ci95"][1] < 0. for b in refs[:3])]
    return dict(means=means, contrasts=contrasts, promote=accepted, clusters=len(matrix), pairs=len(rows),
                windows=sum(r["windows"] for r in rows if r["seed"] == cfg["seeds"][0]))


def score():
    cfg, p = config(), checked()
    start = perf_counter()
    rows = scored(cfg, p)
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(result=summarize(cfg, rows), forecasts=DIGEST(PRED), scores=DIGEST(RAW),
                        wall_s=perf_counter()-start))


def verify(workers):
    cfg, p = config(), checked()
    q3.committed(RAW, SUMMARY)
    components = 0
    for old, rebuilt in zip(p["folds"], folds(cfg, workers, False), strict=True):
        meta, models, paths = rebuilt
        if any(old[k] != v for k, v in meta.items()) or READZ(Path(old["model"])) != models:
            raise ValueError("anchored residual calibration or fit did not replay")
        with np.load(old["paths"]) as forecasted:
            if not np.array_equal(paths, forecasted["paths"]):
                raise ValueError("anchored residual physical paths did not replay")
        components += paths.size
    rows = scored(cfg, p)
    if rows != READZ(RAW) or summarize(cfg, rows) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("anchored Q3 original risks did not replay")
    WRITE(AUDIT, dict(exact=True, components=components, forecast_folds=len(p["folds"]), risk_pairs=len(rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage in ("forecast", "verify"):
        {"forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
