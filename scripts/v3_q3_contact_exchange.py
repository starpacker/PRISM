"""Test incremental Q3 information from balanced contact exchange in legal prefixes."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.special import ndtri

from prism.v3 import t15_broad_closure as probe
from prism.v3.q3_closure import disjoint_donors
from prism.v3.q3_contact_exchange import balanced_exchange
from prism.v3.q3_contact_partition import bind_partitions
from scripts import v3_mdcath_t15_broad_closure as control
from scripts import v3_q3_multiscale_closure as prior


q3, fixed = prior.q3, prior.fixed
readz, write, digest = prior.readz, prior.write, prior.digest
DEST = prior.DEST.with_name("atlas_v3_q3_contact_exchange_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (
    DEST / name for name in ("config.json", "prefixes.json.gz", "forecasts.json.gz",
                             "scores.json.gz", "summary.json", "audit.json"))
LEADS, LAYOUTS = prior.LEADS, prior.LAYOUTS
CAPACITIES = (13, 27)
ARMS = ("target", "hard", "global", "local", "sham")
CONTRASTS = (("target", "hard"), ("hard", "global"), ("global", "local"), ("sham", "local"))
SEED = 49037


def freeze():
    old, _, _ = prior.registered()
    paths = (Path(__file__), Path("prism/v3/q3_contact_exchange.py"), Path(probe.__file__),
             Path(control.__file__), Path(prior.__file__), prior.CONFIG, prior.PREFIX,
             prior.TRAIN, prior.AUDIT, fixed.CATALOG)
    write(CONFIG, dict(commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        scoring_label_blob=q3.support.git("rev-parse", f"HEAD:{prior.LABELS}"),
        leads=LEADS, layouts=LAYOUTS, capacities=CAPACITIES, arms=ARMS,
        width=old["width"], stride_ns=old["dt"], folds=old["folds"],
        calibration_fold=old["calibration_fold"], windows=old["windows"], contrasts=CONTRASTS,
        minimum_nll_gain=.05, primary_capacity=13, bootstrap_seed=SEED, bootstrap_draws=6000,
        control_seed=SEED, positive_history_columns=72, positive_side_columns=23,
        positive_sizes=[2688, 672, 672], positive_gain=.10, sham_tolerance=.10,
        scope="Original Q3 target plus balanced simultaneous edge formations and breakages under its exact hard "
              "contact definition. A 21-frame prefix and both physical hard bindings are verified against the "
              "prior registration. Include common static distances, all target counts, the 21 hard subgroup "
              "counts, global exchange, subgroup exchange, and only subgroup exchange shuffled across sequence "
              "clusters in the same source track, task and physical origin. Use identical model factories.",
        acceptance="Use rounded clipped Gaussian integer mass. Compare differences in NLL on each original "
                   "development track with Bonferroni-adjusted cluster intervals for each capacity. Require "
                   "the primary 13-leaf native local-information gain above 0.05 nats at 5 ns in unseen "
                   "proteins and at least one independent replica plus a positive original-site advantage "
                   "over the swap and a detectable difference from sham. This representation screen does "
                   "not replace the original W1/ACF free-path evaluation or establish closure."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(digest(Path(p)) != d for p, d in cfg["sources"].items()):
        raise ValueError("frozen Q3 exchange provenance changed")
    return cfg


def project_one(job):
    cfg, root, case, catalog, archived = job
    start = perf_counter()
    static, mass, residues, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    origins = next(iter(archived.values()))["origins"]
    grid = np.asarray(origins)[:, None] + np.arange(1-cfg["width"], 1)
    centers = []
    with fixed.md.open(str(replica.path)) as trajectory:
        for times in grid:
            trajectory.seek(int(times[0]) * stride)
            coords, physical_times, _, _ = trajectory.read(n_frames=cfg["width"], stride=stride)
            expected = replica.time_origin_ns + times * stride * replica.dt_ns
            if len(coords) != cfg["width"] or not np.allclose(physical_times.astype(float)/1000,
                                                              expected, atol=1e-5, rtol=0):
                raise ValueError("Q3 exchange requires original legal timestamps")
            centers.append(fixed.residue_centers(coords, mass, residues))
    centers = np.asarray(centers)
    output = {}
    for binding in catalog["query"]:
        task = binding["task"]
        name, cutoff, edges = task["name"], task["threshold_nm"], np.asarray(task["pairs"])
        original = archived[name]
        if (original["origins"] != origins
                or [[addresses[i], addresses[j]] for i, j in edges] != binding["names"]):
            raise ValueError("Q3 exchange changed original atomic addresses or grid")
        i, j = edges.T
        present = np.linalg.norm(centers[..., i, :] - centers[..., j, :], axis=-1) < cutoff
        capacity = len(edges)
        counts = present.sum(-1)
        distances = np.linalg.norm(static[i] - static[j], axis=-1)
        supports = bind_partitions(static, edges, cutoff)["boundary"]
        first, second = (np.asarray(supports[b]) for b in ("native", "swap"))
        static_info = (np.log(capacity), len(first)/capacity, distances.mean(), distances.std(),
                       distances[first].mean(), distances[second].mean(),
                       np.abs(np.sort(distances[first])-np.sort(distances[second])).mean())
        if np.any(np.intersect1d(first, second)):
            raise ValueError("Q3 exchange swap overlaps its original binding")
        roles = {}
        for layout, selected in zip(LAYOUTS, (first, second), strict=True):
            group = present[..., selected].sum(-1)
            hard = np.asarray(original["layouts"][layout]["history"]).reshape(*counts.shape, 2)
            q, g = hard[..., 0], hard[..., 1]
            if not np.array_equal(counts, np.rint(q * capacity)) or not np.array_equal(
                    group, np.rint(g * capacity + q * len(selected))):
                raise ValueError("Q3 exchange changed an archived target or subgroup count")
            roles[layout] = dict(members=[binding["names"][k] for k in selected],
                                 counts=group.tolist(), exchange=balanced_exchange(present, selected).tolist())
        output[name] = dict(origins=origins, capacity=capacity, static=list(static_info), counts=counts.tolist(),
                            exchange=balanced_exchange(present).tolist(), layouts=roles)
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("Q3 exchange source trajectory changed")
    return dict(identity=fixed.identify(case), cluster=case["cluster"], queries=output), perf_counter()-start


def projections(cfg, workers):
    _, train, dev = prior.registered()
    catalog = {r["system"]: r for r in readz(fixed.CATALOG)["rows"]}
    archives = {tuple(r["identity"]): r["queries"] for path in (prior.TRAIN, prior.PREFIX)
                for r in readz(path)["rows"]}
    root = q3.base.deploy.source_root()
    jobs = ((cfg, root, case, catalog[case["system"]], archives[tuple(fixed.identify(case))]) for case in (*train, *dev))
    values = list(q3.support.parallel(project_one, jobs, workers))
    training = [r for r, _ in values if r["identity"][0] == "train"]
    development = [r for r, _ in values if r["identity"][0] != "train"]
    for partition, records in (("train", training), ("development", development)):
        if sum(len(q["origins"]) for r in records for q in r["queries"].values()) != cfg["windows"][partition]:
            raise ValueError(f"Q3 exchange dropped {partition} windows")
    return dict(train=training, development=development), sum(t for _, t in values)


def project(workers):
    cfg = registered()
    q3.committed(CONFIG)
    start = perf_counter()
    rows, worker_s = projections(cfg, workers)
    q3.seal(PREFIX, dict(config=digest(CONFIG), rows=rows, wall_s=perf_counter()-start, worker_s=worker_s))


def flux_features(exchange):
    return np.column_stack((exchange[:, ::-1], *(exchange[:, -n:].mean(1) for n in (3, 10, 20))))


def blocks(cfg, rows, layout):
    fields = defaultdict(list)
    keys, strata, capacities = [], [], []
    for row in rows:
        track, _, _ = row["identity"]
        for name, query in sorted(row["queries"].items()):
            n = query["capacity"]
            m = len(query["layouts"][layout]["members"])
            count = len(query["origins"])
            total = np.asarray(query["counts"], dtype=float)
            local = query["layouts"][layout]
            group = np.asarray(local["counts"], dtype=float)
            fields["target"].extend(np.column_stack((total[:, ::-1]/n, np.tile(query["static"], (count, 1)))))
            fields["group"].extend((group[:, ::-1]-total[:, ::-1]*(m/n))/n)
            fields["global"].extend(flux_features(np.asarray(query["exchange"])/n))
            fields["local"].extend(flux_features(np.asarray(local["exchange"])/n))
            keys.extend((*row["identity"], name, i) for i in query["origins"])
            strata.extend([row["cluster"]]*count)
            capacities.extend([n]*count)
    if len(keys) != len(set(keys)):
        raise ValueError("Q3 exchange has duplicate window addresses")
    groups = np.asarray(strata)
    donors = np.empty(len(keys), dtype=int)
    matched = defaultdict(list)
    for n, key in enumerate(keys):
        matched[(key[0], key[-2], key[-1])].append(n)
    for indices in matched.values():
        ix = np.asarray(indices)
        donors[ix] = ix[disjoint_donors(groups[ix], cfg["control_seed"])]
    target = np.asarray(fields["target"])
    hard = np.column_stack((target, fields["group"]))
    global_exchange = np.column_stack((hard, fields["global"]))
    local_exchange = np.asarray(fields["local"])
    if (global_exchange.shape[-1], local_exchange.shape[-1]) != (
            cfg["positive_history_columns"], cfg["positive_side_columns"]):
        raise ValueError("native Q3 exchange differs from synthetic preflight widths")
    metrics = {"target": target, "hard": hard, "global": global_exchange,
               "local": np.column_stack((global_exchange, local_exchange)),
               "sham": np.column_stack((global_exchange, local_exchange[donors]))}
    return keys, groups, np.asarray(capacities), metrics


def targets(path):
    out = {}
    for row in readz(path)["rows"]:
        for name, query in row["queries"].items():
            a, b = (np.asarray(query["layouts"][layout]["y"])[..., 0] for layout in LAYOUTS)
            if not np.array_equal(a, b):
                raise ValueError("archived Q3 targets disagree across bindings")
            for origin, values in zip(query["origins"], a, strict=True):
                key = (*row["identity"], name, origin)
                if key in out:
                    raise ValueError("duplicate Q3 target addresses")
                out[key] = values
    return out


def experiment(job):
    cfg, layout, leaves, lead_idx, fitting, calibration, held, persist = job
    start = perf_counter()
    train_features, training_targets = fitting
    cal_features, cal_targets = calibration
    models = {arm: probe.fit_probe(train_features[arm], training_targets[:, lead_idx],
                                   cal_features[arm], cal_targets[:, lead_idx],
                                   leaves=leaves, seed=cfg["control_seed"]) for arm in ARMS}
    fit_s = perf_counter()-start
    predictions = {}
    for arm in ARMS:
        mean, sd = probe.apply(models[arm], held[arm])
        predictions[arm] = dict(mean=mean.tolist(), sd=sd.tolist())
    path = DEST / f"model_{layout.replace('/', '_')}_{leaves}_{LEADS[lead_idx]}.joblib"
    if persist:
        with path.open("xb") as stream:
            joblib.dump(models, stream, compress=3)
    return dict(layout=layout, leaves=leaves, lead=LEADS[lead_idx], predictions=predictions,
                file=str(path), sha=digest(path), fit_s=fit_s, wall_s=perf_counter()-start)


def positive(cfg):
    return control.positive(cfg)


def runs(cfg, rows, workers, persist):
    labels = targets(prior.TRAIN)
    fit, cal = [], []
    for r in rows["train"]:
        (cal if cfg["folds"][r["cluster"]] == cfg["calibration_fold"] else fit).append(r)
    if (len(fit), len(cal)) != (96, 24) or {r["cluster"] for r in fit} & {r["cluster"] for r in cal}:
        raise ValueError("original sequence splits changed")
    jobs = []
    for layout in LAYOUTS:
        first, _, _, fx = blocks(cfg, fit, layout)
        second, _, _, cx = blocks(cfg, cal, layout)
        keys, groups, capacity, hx = blocks(cfg, rows["development"], layout)
        fitting = fx, np.stack([labels[k] for k in first])
        calibration = cx, np.stack([labels[k] for k in second])
        jobs.extend((cfg, layout, leaves, i, fitting, calibration, hx, persist)
                    for i in range(len(LEADS)) for leaves in CAPACITIES)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(experiment, jobs))
    return dict(keys=keys, clusters=groups.tolist(), capacity=capacity.tolist(), models=results)


def forecast(workers):
    cfg = registered()
    q3.committed(CONFIG, PREFIX)
    projected = readz(PREFIX)
    if projected["config"] != digest(CONFIG):
        raise ValueError("Q3 prefix and forecast registrations diverged")
    start = perf_counter()
    controls = positive(cfg)
    if not all(c["passed"] for c in controls.values()):
        raise ValueError(f"Q3 matched-width synthetic sensitivity check failed: {controls}")
    results = runs(cfg, projected["rows"], workers, True)
    q3.seal(PRED, dict(config=digest(CONFIG), inputs=digest(PREFIX), known_driver=controls,
                       result=results, wall_s=perf_counter()-start))


def read_predictions():
    p = readz(PRED)
    q3.committed(CONFIG, PREFIX, PRED, *(Path(m["file"]) for m in p["result"]["models"]))
    if ((p["config"], p["inputs"]) != (digest(CONFIG), digest(PREFIX))
            or any(digest(Path(m["file"])) != m["sha"] for m in p["result"]["models"])):
        raise ValueError("sealed Q3 exchange model or forecasts changed")
    return p


def score_arrays(cfg, prediction):
    if q3.support.git("rev-parse", f"HEAD:{prior.LABELS}") != cfg["scoring_label_blob"]:
        raise ValueError("Q3 scoring label commit changed")
    q3.committed(prior.LABELS)
    labels = targets(prior.LABELS)
    p = prediction["result"]
    keys = [tuple(k) for k in p["keys"]]
    n = np.asarray(p["capacity"])
    if set(keys) != set(labels):
        raise ValueError("Q3 exchange forecasts and labels have different denominators")
    counts = np.rint(np.asarray([labels[k] for k in keys])*n[:, None]).astype(int)
    rows = {}
    for m in p["models"]:
        k = counts[:, LEADS.index(m["lead"])]
        arm_scores = {}
        for arm, values in m["predictions"].items():
            loc, sd = np.asarray(values["mean"]), np.asarray(values["sd"])
            loss = -probe.log_mass(k, n, loc, sd)
            if not np.isfinite(loss).all():
                raise ValueError("nonfinite count likelihood")
            bound = ndtri(.95)*sd
            lo = np.rint(np.clip(loc-bound, 0, 1)*n)
            hi = np.rint(np.clip(loc+bound, 0, 1)*n)
            arm_scores[arm] = dict(nll=loss.tolist(), rms=np.square(k/n-loc).tolist(),
                                   coverage=((lo <= k) & (k <= hi)).tolist())
        key = f'{m["layout"]}:{m["leaves"]}:{m["lead"]}'
        rows[key] = arm_scores
    return dict(keys=keys, clusters=p["clusters"], counts=counts.tolist(), scores=rows)


def summarize(cfg, raw):
    keys, groups = raw["keys"], np.asarray(raw["clusters"])
    tracks = np.asarray([r[0] for r in keys])
    all_results = {}
    alpha = .05/(len(set(tracks))*len(LAYOUTS)*len(LEADS)*(len(CONTRASTS)+1))
    for track in sorted(set(tracks)):
        use = tracks == track
        masks = [use & (groups == c) for c in sorted(set(groups[use]))]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        samples = rng.integers(len(masks), size=(cfg["bootstrap_draws"], len(masks)))

        def cluster_mean(values):
            arr = np.asarray(values)
            return np.array([arr[mask].mean() for mask in masks])

        def interval(delta):
            return dict(gain=float(delta.mean()),
                        ci=np.quantile(delta[samples].mean(1), [alpha/2, 1-alpha/2]).tolist())

        result, deltas = {}, {}
        for design, arms in raw["scores"].items():
            nll = {name: cluster_mean(row["nll"]) for name, row in arms.items()}
            gains = {f"{a}-{b}": interval(nll[a]-nll[b]) for a, b in CONTRASTS}
            result[design] = dict(arms={name: dict(nll=float(nll[name].mean()),
                 rmse=float(np.sqrt(cluster_mean(row["rms"]).mean())),
                 coverage=float(cluster_mean(row["coverage"]).mean())) for name, row in arms.items()},
                                  paired=gains)
            deltas[design] = nll["global"]-nll["local"]
        specificity = {f"{leaves}:{lead}": interval(
            deltas[f"{LAYOUTS[0]}:{leaves}:{lead}"]-deltas[f"{LAYOUTS[1]}:{leaves}:{lead}"])
            for leaves in CAPACITIES for lead in LEADS}
        all_results[track] = dict(windows=int(use.sum()), clusters=len(masks), results=result, specificity=specificity)
    lead = LEADS[-1]
    leaves = cfg["primary_capacity"]
    track_passes = {}
    for track, row in all_results.items():
        paired = row["results"][f"{LAYOUTS[0]}:{leaves}:{lead}"]["paired"]
        track_passes[track] = (paired["global-local"]["ci"][0] >= cfg["minimum_nll_gain"]
                               and paired["sham-local"]["ci"][0] > 0
                               and row["specificity"][f"{leaves}:{lead}"]["ci"][0] > 0)
    advance = track_passes["validation_protein"] and any(
        passed for track, passed in track_passes.items() if track.startswith("validation_replica"))
    return dict(tracks=all_results, corrected_alpha=alpha, track_passes=track_passes, advance_to_rollout=advance)


def score():
    cfg, prediction = registered(), read_predictions()
    start = perf_counter()
    raw = score_arrays(cfg, prediction)
    q3.seal(RAW, raw)
    write(SUMMARY, summarize(cfg, raw) | dict(known_driver=prediction["known_driver"], wall_s=perf_counter()-start,
                                               prediction=digest(PRED), scores=digest(RAW)))


def verify(workers):
    cfg, prediction = registered(), read_predictions()
    start = perf_counter()
    rows, _ = projections(cfg, workers)
    if rows != readz(PREFIX)["rows"]:
        raise ValueError("Q3 exchange hard projections failed replay")
    rebuilt = runs(cfg, rows, workers, False)
    before = prediction["result"]
    for key in ("keys", "clusters", "capacity"):
        if json.loads(json.dumps(rebuilt[key])) != before[key]:
            raise ValueError("Q3 exchange forecast address replay failed")
    for previous, fresh in zip(before["models"], rebuilt["models"], strict=True):
        if previous["predictions"] != fresh["predictions"]:
            raise ValueError("Q3 exchange probabilities failed replay")
    if positive(cfg) != prediction["known_driver"]:
        raise ValueError("Q3 exchange synthetic controls failed replay")
    raw = score_arrays(cfg, prediction)
    if json.loads(json.dumps(raw)) != readz(RAW):
        raise ValueError("Q3 exchange scores failed replay")
    count = len(before["keys"])
    write(AUDIT, dict(exact=True, windows=count, models=len(before["models"])*len(ARMS),
                     predictions=count*len(before["models"])*len(ARMS), wall_s=perf_counter()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "preflight", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "preflight":
        print(positive(registered()))
    elif args.stage in {"project", "forecast", "verify"}:
        globals()[args.stage](args.workers)
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
