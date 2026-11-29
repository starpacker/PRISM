"""Compare rolling activity and causal fixed mobility in the matched T03 critic."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prism.v3 import angular_mobility as mobility
from scripts import v3_calibrate_t03_physical_paths as prior


artifact, base, parent = prior.artifact, prior.base, prior.parent
digest, readz, write = prior.digest, prior.readz, prior.write
old, layouts = prior.old, prior.LAYOUTS
joblib = old.previous.joblib
DEST = prior.DEST.with_name("atlas_v3_t03_angular_mobility_v1")
CONFIG, FIT, MODEL, CAL, SELECTION, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "fit.json", "mobility.joblib", "calibration.json.gz", "selection.json", "forecasts.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
MODES = {"base": "rolling", "hold_ema": "ema", "refit_ema": "ema", "refit_dispersion": "dispersion"}
REFIT = ("refit_ema", "refit_dispersion")


def freeze():
    cfg = prior.registered()
    files = [Path(__file__), Path(mobility.__file__), prior.CONFIG, prior.FIT, prior.MODEL, prior.PRED]
    write(CONFIG, dict(
        git_base=artifact.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        **{k: cfg[k] for k in ("fit_groups", "calibration_groups", "rollout", "truth_sha", "equilibrium_leads",
                               "jump_thresholds", "calibration_seeds", "layout_roles", "state_bytes")},
        modes=MODES, refit=REFIT, selection_order=list(MODES),
        fit_protocol="Match the 96-group fitted base and emission table. Refit both classifiers with fixed "
                     "EMA or circular dispersion of the initial 21 observations. Hold-EMA is an inference-only "
                     "intervention using base weights. The first two state scalars remain angle and signed age.",
        selection_protocol="On the disjoint 24 R1 calibration groups, select the lowest cluster-equal average "
                           "of the archived multilead occupancy and jump-count Brier scores. Use original "
                           "physical horizons, thresholds, and calibration innovations. No task labels.",
        evaluation_protocol="Replay all arms for attribution using the same original 21-frame initialization, "
                            "24-byte persistent state, readout, risk windows and innovations. Report the R1 "
                            "selected arm as the candidate; other arms are diagnostic. Retain the old 0.01 "
                            "material Brier threshold and 10% rank reversal limit, in separately reported "
                            "unseen protein, R2 and R3 development tracks. No confirmation data."))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("a frozen mobility input changed")
    inherited = prior.registered()
    for key in ("fit_groups", "calibration_groups", "rollout", "truth_sha", "state_bytes"):
        if cfg[key] != inherited[key]:
            raise ValueError(f"mobility changed the inherited {key} contract")
    return cfg


def fit():
    cfg = registered()
    artifact.committed(CONFIG, prior.MODEL, old.previous.TRAIN)
    tick = perf_counter()
    mapped = [site for k, row in prior.archive(cfg).items() if k in cfg["fit_groups"] for site in row["mapped"]]
    blocks, static, family = prior.tensors(mapped)
    rc = cfg["rollout"]
    history, future = np.split(blocks, [rc["history"]], axis=1)
    following = old.phase.physical_states(future.T.ravel())
    current = old.phase.physical_states(blocks[:, rc["history"] - 1:-1].T.ravel())
    changed = current != following
    if (len(mapped), len(history), len(changed)) != (576, 8064, 403200):
        raise ValueError("the mobility refit must have exact physical training support")
    frozen = joblib.load(prior.MODEL)
    models, seconds = {}, {}
    for arm in cfg["refit"]:
        start = perf_counter()
        settings = dict(mode=cfg["modes"][arm], age_cap=frozen["age_cap"], decay=frozen["decay"])
        state = mobility.initialize(history, **settings)
        design, classic = [], []
        for angle, departed in zip(future.T, changed.reshape(future.T.shape), strict=True):
            x, legacy = old.memory.history_features(state, static, family, legacy_cap=frozen["legacy_cap"])
            design.append(x)
            classic.append(legacy[departed])
            state = mobility.advance(state, angle, **settings)
        with threadpool_limits(limits=4):
            hazard = HistGradientBoostingClassifier(**frozen["hazard"].get_params()).fit(
                np.concatenate(design), changed)
            destination = HistGradientBoostingClassifier(**frozen["destination"].get_params()).fit(
                np.concatenate(classic), following[changed])
        if not np.array_equal(destination.classes_, frozen["destination"].classes_):
            raise ValueError("mobility refit changed the four-state destination support")
        models[arm] = dict(hazard=hazard, destination=destination)
        seconds[arm] = perf_counter() - start
    with MODEL.open("xb") as stream:
        joblib.dump(models, stream, compress=3)
    write(FIT, dict(config=digest(CONFIG), model=digest(MODEL), sites=len(mapped), blocks=len(history),
                    transitions=len(changed), departures=int(changed.sum()), fit_s=seconds, wall_s=perf_counter() - tick))


def kernels():
    artifact.committed(FIT, MODEL)
    saved = base.read(FIT)
    if (saved["config"], saved["model"]) != (digest(CONFIG), digest(MODEL)):
        raise ValueError("mobility fit checkpoint changed")
    shared = joblib.load(prior.MODEL)
    return {"base": shared, "hold_ema": shared} | {a: shared | m for a, m in joblib.load(MODEL).items()}


def calibration_group(job):
    cfg, models, row = job
    tick = perf_counter()
    rc = cfg["rollout"]
    blocks, static, family = prior.tensors(row["mapped"])
    history, future = np.split(blocks, [rc["history"]], axis=1)
    target = prior.measures(cfg, future[:, None], history[:, -1])
    records = {}
    for seed in cfg["calibration_seeds"]:
        random = old.previous.earlier.phase_draws((row["cluster"], "physical-calibration"), seed,
                                                  len(history) * rc["draws"], rc["horizon"])[0]
        draws = random.reshape(len(history), rc["draws"], rc["horizon"], 3)
        records[str(seed)] = {}
        for arm, model in models.items():
            paths = mobility.sample_paths(model, history, static, family, draws, mode=cfg["modes"][arm])
            metrics = prior.physics_brier(prior.measures(cfg, paths, history[:, -1]), target)
            records[str(seed)][arm] = dict(scores=[float(z.mean()) for z in metrics],
                                          path_sha=sha256(paths.tobytes()).hexdigest())
    return dict(cluster=row["cluster"], blocks=len(history), records=records), perf_counter() - tick


def evaluate(function, jobs, workers):
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(function, jobs))
    return [r for r, _ in pairs], perf_counter() - tick, sum(s for _, s in pairs)


def calibration(cfg, workers):
    models, archive = kernels(), prior.archive(cfg)
    return evaluate(calibration_group, ((cfg, models, archive[k]) for k in cfg["calibration_groups"]), workers)


def choose(cfg, rows):
    means = {a: np.asarray([v[a]["scores"] for r in rows for v in r["records"].values()]).mean(axis=0)
             for a in cfg["selection_order"]}
    return dict(selected=min(means, key=lambda a: means[a].mean()),
                physical_scores={a: [*v.tolist(), float(v.mean())] for a, v in means.items()})


def calibrate(workers):
    cfg = registered()
    rows, wall, worker = calibration(cfg, workers)
    artifact.seal(CAL, dict(config=digest(CONFIG), model=digest(MODEL), rows=rows, wall_s=wall, worker_s=worker))
    write(SELECTION, dict(config=digest(CONFIG), calibration=digest(CAL), **choose(cfg, rows)))


def selection():
    artifact.committed(CAL, SELECTION)
    saved = base.read(SELECTION)
    if (saved["config"], saved["calibration"]) != (digest(CONFIG), digest(CAL)):
        raise ValueError("mobility selection checkpoint changed")
    return saved


def forecast_group(job):
    cfg, models, rows, bridge = job
    rc = cfg["rollout"]
    tick = perf_counter()
    pending = [(r, l, r["layouts"][l]) for r in rows for l in layouts]
    history, static, family = (np.asarray([m[k] for _, _, m in pending]) for k in ("history", "static", "family"))
    built = {parent.key(r): dict(**{k: r[k] for k in prior.matrix.IDENTITY}, initial_basin=r["initial_basin"],
             layouts={l: {a: [] for a in models} for l in layouts}, native_metrics={a: [] for a in models})
             for r in rows}
    for seed in rc["seeds"]:
        draws = np.stack([old.previous.earlier.phase_draws((r["system"], r["replica"], r["origin"]), seed,
                          rc["draws"], rc["horizon"])[0] for r, _, _ in pending])
        for arm, model in models.items():
            paths = mobility.sample_paths(model, history, static, family, draws, mode=cfg["modes"][arm])
            metrics = prior.measures(cfg, paths, history[:, -1])
            for i, (row, layout, spec) in enumerate(pending):
                entry = built[parent.key(row)]
                angles = paths[i]
                physical_hash = sha256(angles.tobytes()).hexdigest()
                if spec["direct"]:
                    entry["native_metrics"][arm].append([v[i].tolist() for v in metrics])
                else:
                    residuals = (np.asarray(row["bridge_u"][str(seed)]) * len(bridge["residual"])).astype(int)
                    angles = prior.bridge_angles("torsion", angles, spec["reference"], row["target_reference"],
                                                 bridge, residuals)
                entry["layouts"][layout][arm].append(dict(
                    cdf=old.previous.physical.forecast_cdf(angles, row["initial_basin"]).tolist(),
                    physical=old.previous.physical.path_summary(angles), physical_sha=physical_hash,
                    readout_sha=sha256(angles.tobytes()).hexdigest()))
    return list(built.values()), perf_counter() - tick


def forecast_data(cfg, workers):
    selection()
    artifact.committed(old.previous.PREFIX)
    models, bridge = kernels(), base.read(parent.DEST / "fit.json")["readouts"]["torsion"]
    groups = defaultdict(list)
    for row in readz(old.previous.PREFIX)["rows"]:
        groups[row["system"], row["replica"]].append(row)
    batches, wall, worker = evaluate(forecast_group, ((cfg, models, r, bridge) for r in groups.values()), workers)
    rows = [r for batch in batches for r in batch]
    if len(rows) != 2961 or len({parent.key(r) for r in rows}) != 2961:
        raise ValueError("mobility replay lost original risk windows")
    return rows, wall, worker


def forecast(workers):
    rows, wall, worker = forecast_data(registered(), workers)
    artifact.seal(PRED, dict(config=digest(CONFIG), fit=digest(FIT), selection=digest(SELECTION), rows=rows,
                             wall_s=wall, worker_s=worker))


def checked_forecast():
    artifact.committed(PRED)
    saved = readz(PRED)
    if (saved["config"], saved["fit"], saved["selection"]) != tuple(digest(p) for p in (CONFIG, FIT, SELECTION)):
        raise ValueError("mobility forecast checkpoint changed")
    return saved


def scored(cfg, predictions):
    rows = prior.score_rows(cfg, predictions)
    old_paths = {parent.key(r): r for r in prior.checked()["rows"]}
    prefixes = {parent.key(r): r for r in readz(old.previous.PREFIX)["rows"]}
    for row, pred in zip(rows, predictions["rows"], strict=True):
        key = parent.key(row)
        old_row, prefix = old_paths.pop(key), prefixes.pop(key)
        for layout in layouts:
            if pred["layouts"][layout]["base"] != old_row["layouts"][layout]["base"]:
                raise ValueError("the rolling control failed exact replay")
        if pred["native_metrics"]["base"] != old_row["native_metrics"]["base"]:
            raise ValueError("the rolling control's physical readout failed exact replay")
        sector = old.phase.physical_states(prefix["layouts"][layouts[0]]["history"])
        row["lower_bound_core"] = bool(sector[-1] != old.phase.GAP and np.all(sector == sector[-1]))
    if old_paths or prefixes:
        raise ValueError("mobility scores did not account for all prior risk windows")
    return rows


def summarize(cfg, rows):
    selected = selection()["selected"]
    rc, result = cfg["rollout"], {}
    criteria = rc["criteria"]
    direct, swap = layouts
    for track, n in rc["tracks"].items():
        here = [r for r in rows if r["track"] == track]
        boot = np.random.default_rng(criteria["bootstrap_seed"]).integers(n, size=(criteria["bootstrap_draws"], n))

        def grouped(get, subset=here):
            return prior.artifact.support.equal_clusters((r["cluster"], get(r)) for r in subset)

        def risk(row, layout, arm, band="all"):
            return float(np.mean(row["scores"][layout][arm][band]))

        def contrast(values):
            return dict(delta=float(values.mean()), ci95=np.quantile(values[boot].mean(1), [.025, .975]).tolist())

        ranks = {"ar_var": grouped(lambda r: risk(r, direct, "ar_var") - risk(r, swap, "ar_var")),
                 "legacy_representation": grouped(lambda r: r["legacy_representation"])}
        ranks.update({h: grouped(lambda r: r["matched_representation"][h]) for h in prior.representation.HEADS})
        physical_base = grouped(lambda r: np.mean(r["physics"]["base"]))
        task_base = grouped(lambda r: risk(r, direct, "base"))
        data = {}
        for arm in cfg["modes"]:
            score = grouped(lambda r: risk(r, direct, arm))
            swapped = grouped(lambda r: risk(r, swap, arm))
            physics = grouped(lambda r: np.mean(r["physics"][arm]))
            edge, cut = score - swapped, criteria["material_brier"]
            alignment = {}
            for name, ref in ranks.items():
                material = abs(ref) >= cut
                resolved = material & (abs(edge) >= cut)
                alignment[name] = dict(reversed=int((resolved & (ref * edge < 0.)).sum()),
                                       resolved=int(resolved.sum()), material=int(material.sum()))
            data[arm] = dict(task=float(score.mean()), swapped=float(swapped.mean()), physical=float(physics.mean()),
                             task_vs_base=contrast(score - task_base), physical_vs_base=contrast(physics - physical_base),
                             rank=alignment, terminal=float(grouped(lambda r: risk(r, direct, arm, "prob49")).mean()),
                             physical_step_error=float(grouped(lambda r: risk(r, direct, arm, "step")
                                                               - r["native"]["step"]).mean()))
        stratum = [r for r in here if r["lower_bound_core"]]
        result[track] = dict(windows=len(here), clusters=n, arms=data, lower_bound_windows=len(stratum),
                             native_terminal=float(grouped(lambda r: r["native"]["prob49"]).mean()),
                             lower_bound_terminal=dict(
                                 native=float(grouped(lambda r: r["native"]["prob49"], stratum).mean()),
                                 **{a: float(grouped(lambda r: risk(r, direct, a, "prob49"), stratum).mean())
                                    for a in cfg["modes"]}))
    return dict(selected=selected, tracks=result)


def score():
    tick = perf_counter()
    cfg = registered()
    rows = scored(cfg, checked_forecast())
    artifact.seal(RAW, rows)
    write(SUMMARY, dict(forecast=digest(PRED), scores=digest(RAW), wall_s=perf_counter() - tick, **summarize(cfg, rows)))


def verify(workers):
    artifact.committed(SUMMARY, RAW)
    cfg, saved = registered(), checked_forecast()
    calibration_rows, *_ = calibration(cfg, workers)
    selected = selection()
    if calibration_rows != readz(CAL)["rows"] or any(selected[k] != v for k, v in choose(cfg, calibration_rows).items()):
        raise ValueError("physical calibration no longer replays")
    forecast_rows, *_ = forecast_data(cfg, workers)
    if forecast_rows != saved["rows"]:
        raise ValueError("development paths no longer replay")
    scores = scored(cfg, saved)
    reported = base.read(SUMMARY)
    if scores != readz(RAW) or any(reported[k] != v for k, v in summarize(cfg, scores).items()):
        raise ValueError("mobility scores no longer replay")
    write(AUDIT, dict(exact=True, calibration_clusters=len(calibration_rows), development_windows=len(forecast_rows),
                     development_path_groups=len(forecast_rows) * len(layouts) * len(cfg["modes"])
                     * len(cfg["rollout"]["seeds"])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "calibrate", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("calibrate", "forecast", "verify"):
        {"calibrate": calibrate, "forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "score": score}[args.stage]()
