"""Score joint multiscale closure for the fixed additive Q3 memory layouts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.special import expit

from prism.v3.q3_closure import density_scores, disjoint_donors, fit_probe, observed_features, predict_probe
from prism.v3.q3_contact_partition import bind_partitions, concentration
from prism.v3.q3_partition_memory import joint_values, validate_counts
from scripts import v3_transfer_q3_partition_memory as transfer


fixed, q3 = transfer.fixed, transfer.q3
readz, write, digest = transfer.READZ, transfer.WRITE, transfer.DIGEST
DEST = transfer.DEST.with_name("atlas_v3_q3_multiscale_closure_v1")
CONFIG, TRAIN, PREFIX, PRED, LABELS, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "train.json.gz", "prefixes.json.gz", "predictions.json.gz", "labels.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
LAYOUTS = (transfer.NATIVE, transfer.SWAP)
ARMS = ("base", "history", "geometry", "shuffled")
CAPACITIES = (15, 31)
LEADS = (1, 10, 50)
CONTRASTS = (("base", "history"), ("base", "geometry"), ("history", "geometry"), ("base", "shuffled"))


def freeze():
    old, memory = transfer.registered(), transfer.memory.config()
    original, train, development = fixed.registered()
    if (old["observed"], old["stride_ns"], old["horizon"]) != (21, .1, 50):
        raise ValueError("closure requires the original Q3 physical time protocol")
    if set(memory["folds"]) != {row["cluster"] for row in train}:
        raise ValueError("closure fold assignment differs from the original training groups")
    sources = (Path(__file__), Path("prism/v3/q3_closure.py"), Path("prism/v3/q3_partition_memory.py"),
               Path("prism/v3/q3_contact_partition.py"), Path(fixed.__file__), Path(transfer.__file__),
               fixed.CONFIG, fixed.CATALOG, fixed.OUTCOMES, transfer.CONFIG, transfer.PREFIX, transfer.SUMMARY,
               transfer.memory.CONFIG, transfer.memory.PREFIX, *(transfer.memory.prior.data_path(i) for i in range(5)))
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    write(CONFIG, dict(commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
        width=old["observed"], dt=old["stride_ns"], horizon=old["horizon"], half=old["choice"][:2],
        seeds=[20261129, 20261130, 20261201], leads=LEADS, layouts=LAYOUTS, arms=ARMS, capacities=CAPACITIES,
        calibration_fold=0, folds=memory["folds"], windows={"train": 3360, "development": 3108},
        tracks=original["dev"], train_roster=[fixed.identify(c) for c in train],
        bootstrap_draws=5000, simultaneous_comparisons=18, soft_width_nm=.05,
        scope="Same v3 Q3 original boundary and distance-matched disjoint swap; 2 ns prefix, 0.1/1/5 ns leads. "
              "R1 folds 1–4 fit and fold 0 estimates predictive covariance. Score unseen proteins and two held replicas separately.",
        criteria="Positive NLL gap means side information helps. Bootstrap sequence clusters with 18 simultaneous primary "
                 "bounds per arm contrast across layout, horizon and development track. Capacity 31 is a sensitivity check. "
                 "Report Gaussian joint NLL in q,g units, absolute RMSE, marginal central 90% coverage and PIT bins. "
                 "This is a diagnosis of selected discarded information, with no closure certificate threshold. "
                 "The original 5 ns free-rollout task statistic is unchanged.",
        controls="Restore full hard-prefix histories of q,g, then add same-edge soft contact histories using a fixed 0.05 nm "
                 "sigmoid length. Shuffle both discarded blocks across sequence clusters within a query and data partition "
                 "without labels. A synthetic held-score check must recover the registered hidden driver with >=0.10 nat gain; "
                 "the shuffled check must be within 0.10 nat of its base. No development labels enter fitting or covariance estimation."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(digest(Path(p)) != expected for p, expected in cfg["sources"].items()):
        raise ValueError("a frozen Q3 closure source changed")
    _, train, dev = fixed.registered()
    if ([fixed.identify(c) for c in train] != cfg["train_roster"]
            or [{k: r[k] for k in frozen} for r, frozen in zip(dev, cfg["tracks"], strict=True)] != cfg["tracks"]):
        raise ValueError("a frozen Q3 closure cohort changed")
    return cfg, train, dev


def project(job):
    cfg, root, case, catalog, archive, native_train, phase = job
    stamp = perf_counter()
    static, masses, residues, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    origins = next(iter(archive.values()))["origins"]
    future = phase == "labels"
    width = cfg["horizon"] if future else cfg["width"]
    offset = 1 if future else 1-width
    by_window = []
    with fixed.md.open(str(replica.path)) as trajectory:
        for origin in origins:
            first = origin+offset
            trajectory.seek(first*stride)
            xyz, times, _, _ = trajectory.read(n_frames=width, stride=stride)
            expected = replica.time_origin_ns+(first+np.arange(width))*stride*replica.dt_ns
            if len(xyz) != width or not np.allclose(times.astype(float)/1000, expected, rtol=0, atol=1e-5):
                raise ValueError("closure projection changed the native physical time grid")
            by_window.append(fixed.residue_centers(xyz, masses, residues))
    centers = np.stack(by_window)
    queries = {}
    for orientation in catalog["query"]:
        task = orientation["task"]
        name, cutoff = task["name"], task["threshold_nm"]
        pairs = np.asarray(task["pairs"])
        entry = archive[name]
        if (len(pairs) != entry["edges"] or entry["origins"] != origins
                or [[addresses[i], addresses[j]] for i, j in pairs] != orientation["names"]):
            raise ValueError("closure projection changed registered edge addresses or windows")
        distance = np.linalg.norm(centers[..., pairs[:, 0], :] - centers[..., pairs[:, 1], :], axis=-1)
        contacts = distance < cutoff
        total = contacts.sum(-1)
        if not np.array_equal(total, entry["total"]):
            raise ValueError("closure projection changed archived target counts")
        supports = bind_partitions(static, pairs, cutoff)["boundary"]
        lead_idx = np.asarray(cfg["leads"])-1
        labels = np.asarray(origins)[:, None]+np.asarray(cfg["leads"])
        soft = None if future else expit((cutoff-distance)/cfg["soft_width_nm"])
        out = {}
        edges, selected = len(pairs), entry["selected"]
        for layout, members in zip(LAYOUTS, (supports["native"], supports["swap"]), strict=True):
            subgroup = contacts[..., members].sum(-1)
            validate_counts(total, subgroup, edges, selected)
            if future:
                out[layout] = dict(y=joint_values(total[:, lead_idx], subgroup[:, lead_idx], edges, selected).tolist())
                continue
            if not np.array_equal(subgroup, entry["groups"][layout]):
                raise ValueError("closure projection changed archived subgroup counts")
            g_soft = concentration(soft.sum(-1), soft[..., members].sum(-1), edges, selected)
            base, history, geometry = observed_features(total, subgroup, np.stack((soft.mean(-1), g_soft), axis=-1),
                                                        edges, selected, cfg["dt"], cfg["half"])
            out[layout] = dict(base=base.tolist(), history=history.tolist(), geometry=geometry.tolist())
            if phase == "train":
                trace = native_train[name]
                actual, local = np.asarray(trace["total"])[labels], np.asarray(trace["groups"][layout])[labels]
                validate_counts(actual, local, edges, selected)
                out[layout]["y"] = joint_values(actual, local, edges, selected).tolist()
        queries[name] = dict(origins=origins, layouts=out)
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("Q3 closure source trajectory changed during projection")
    return dict(identity=fixed.identify(case), cluster=case["cluster"], queries=queries, wall_s=perf_counter()-stamp)


def collect(phase, workers):
    cfg, train, dev = registered()
    q3.committed(CONFIG)
    path = {"train": TRAIN, "prefix": PREFIX, "labels": LABELS}[phase]
    tick = perf_counter()
    catalogs = {r["system"]: r for r in readz(fixed.CATALOG)["rows"]}
    references = {}
    cases = train if phase == "train" else dev
    if phase == "train":
        archives = readz(transfer.memory.PREFIX)["rows"]
        for index in range(5):
            block = readz(transfer.memory.prior.data_path(index))
            if any(cfg["folds"][group] != index or group in references for group in block):
                raise ValueError("training projections overlap sequence folds")
            references.update(block)
        lookup = [(archives[c["cluster"]], references[c["cluster"]]) for c in cases]
    elif phase == "prefix":
        archives = {tuple(r["identity"]): r["queries"] for r in readz(transfer.PREFIX)["rows"]}
        lookup = [(archives[tuple(fixed.identify(c))], None) for c in cases]
    else:
        checked_predictions()
        archives = {tuple(r["identity"]): r for r in readz(fixed.OUTCOMES)["rows"]}
        lookup = []
        for c in cases:
            r = archives[tuple(fixed.identify(c))]
            lookup.append(({s["task"]: dict(edges=s["edges"], selected=s["edges"]//4, origins=r["origins"],
                                            total=s["counts"]) for s in r["queries"]}, None))
    root = q3.base.deploy.source_root()
    jobs = ((cfg, root, c, catalogs[c["system"]], p, t, phase) for c, (p, t) in zip(cases, lookup, strict=True))
    rows = q3.support.parallel(project, jobs, workers)
    expected = cfg["windows"]["train" if phase == "train" else "development"]
    if sum(len(q["origins"]) for r in rows for q in r["queries"].values()) != expected:
        raise ValueError("closure projection dropped original Q3 windows")
    q3.seal(path, dict(config=digest(CONFIG), rows=rows, wall_s=perf_counter()-tick,
                      worker_s=sum(r["wall_s"] for r in rows), workers=workers))


def table(layout, records, *, labels=False):
    keys, groups, fields = [], [], defaultdict(list)
    for r in records:
        for name, packet in sorted(r["queries"].items()):
            key = (*r["identity"], name)
            keys.extend((*key, t) for t in packet["origins"])
            groups.extend([r["cluster"]]*len(packet["origins"]))
            for field, value in packet["layouts"][layout].items():
                if field != "y" or labels:
                    fields[field].extend(value)
    if len(set(keys)) != len(keys) or any(len(value) != len(keys) for value in fields.values()):
        raise ValueError("duplicate or incomplete Q3 closure records")
    return keys, np.asarray(groups), {k: np.asarray(v) for k, v in fields.items()}


def design(keys, groups, fields, seed):
    by_query = defaultdict(list)
    for i, key in enumerate(keys):
        by_query[(key[0], key[3])].append(i)
    free = np.column_stack((fields["history"], fields["geometry"]))
    shuffled = np.empty_like(free)
    for row in by_query.values():
        subset = np.asarray(row)
        shuffled[subset] = free[subset[disjoint_donors(groups[subset], seed)]]
    base = fields["base"]
    return dict(base=base, history=np.column_stack((base, fields["history"])),
                geometry=np.column_stack((base, free)), shuffled=np.column_stack((base, shuffled)))


def experiment(job):
    cfg, layout, lead, leaves, train, cal, held = job
    start = perf_counter()
    index = cfg["leads"].index(lead)
    trained, predicted = {}, {}
    for arm in ARMS:
        trained[arm] = fit_probe(train[0][arm], train[1][:, index], cal[0][arm], cal[1][:, index],
                                 leaves=leaves, seed=cfg["seeds"][0])
    fit_s = perf_counter()-start
    tick = perf_counter()
    for arm in ARMS:
        mean, spread = predict_probe(trained[arm], held[arm])
        predicted[arm] = dict(mean=mean.tolist(), spread=spread.tolist())
    predict_s = perf_counter()-tick
    path = DEST / f"{layout.replace('/', '_')}_{lead}_{leaves}.joblib"
    with path.open("xb") as f:
        joblib.dump(trained, f, compress=3)
    return dict(layout=layout, lead=lead, leaves=leaves, model=str(path), sha=digest(path), predictions=predicted,
                fit_s=fit_s, predict_s=predict_s, wall_s=perf_counter()-start)


def synthetic(cfg):
    """Verify that both estimator capacities can recover an independently held hidden driver."""
    rng = np.random.default_rng(cfg["seeds"][1])
    x = rng.normal(size=(3600, 5))
    hidden = rng.normal(size=(len(x), 1))
    y = x[:, 2:4] + rng.normal(scale=.35, size=(len(x), 2)) + hidden*np.array([.7, -.5])
    partitions = (np.arange(2400), np.arange(2400, 3000), np.arange(3000, 3600))
    features = {"base": x, "driver": np.column_stack((x, hidden)), "shuffled": np.column_stack((x, hidden))}
    for ix in partitions:
        features["shuffled"][ix, -1] = hidden[rng.permutation(ix), 0]
    fit, cal, held = partitions
    result = {}
    for leaves in CAPACITIES:
        row = {}
        for arm, z in features.items():
            probe = fit_probe(z[fit], y[fit], z[cal], y[cal], leaves=leaves, seed=cfg["seeds"][0])
            row[arm] = float(density_scores(y[held], *predict_probe(probe, z[held]))["nll"].mean())
        row["passed"] = row["base"]-row["driver"] >= .10 and abs(row["base"]-row["shuffled"]) <= .10
        result[str(leaves)] = row
    return result


def inputs(cfg, layout, training, prefix):
    def prepared(records, *, train=False):
        keys, groups, fields = table(layout, records, labels=train)
        x = design(keys, groups, fields, cfg["seeds"][1])
        return (x, fields["y"]) if train else (keys, x)
    cal, fit = [], []
    for r in training:
        (cal if cfg["folds"][r["cluster"]] == cfg["calibration_fold"] else fit).append(r)
    if {r["cluster"] for r in cal} & {r["cluster"] for r in fit}:
        raise ValueError("closure fit and covariance calibration overlap")
    keys, held = prepared(prefix)
    return keys, prepared(fit, train=True), prepared(cal, train=True), held


def forecast(workers):
    cfg, _, _ = registered()
    q3.committed(TRAIN, PREFIX)
    started = perf_counter()
    datasets = [readz(p) for p in (TRAIN, PREFIX)]
    if any(d["config"] != digest(CONFIG) for d in datasets):
        raise ValueError("Q3 closure projections do not match their configuration")
    jobs, identities = [], {}
    for layout in LAYOUTS:
        keys, fit, cal, held = inputs(cfg, layout, *(d["rows"] for d in datasets))
        identities[layout] = keys
        jobs.extend((cfg, layout, lead, leaves, fit, cal, held) for lead in LEADS for leaves in CAPACITIES)
    controls = synthetic(cfg)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(experiment, jobs))
    q3.seal(PRED, dict(config=digest(CONFIG), train=digest(TRAIN), prefix=digest(PREFIX), keys=identities, models=results,
                     known_driver=controls, wall_s=perf_counter()-started))


def checked_predictions():
    p = readz(PRED)
    q3.committed(TRAIN, PREFIX, PRED, *(Path(m["model"]) for m in p["models"]))
    if (p["config"], p["train"], p["prefix"]) != tuple(digest(x) for x in (CONFIG, TRAIN, PREFIX)):
        raise ValueError("sealed Q3 closure predictions changed input provenance")
    if any(digest(Path(m["model"])) != m["sha"] for m in p["models"]):
        raise ValueError("sealed Q3 closure weights changed")
    return p


def losses(cfg, p, labels):
    if labels["config"] != digest(CONFIG):
        raise ValueError("labels disagree with the registered Q3 closure configuration")
    records = {}
    for layout in LAYOUTS:
        keys, groups, y = table(layout, labels["rows"], labels=True)
        if [list(k) for k in keys] != p["keys"][layout]:
            raise ValueError("Q3 closure predictions and labels use different windows")
        records[layout] = dict(keys=keys, groups=groups.tolist(), probes={})
        for m in (r for r in p["models"] if r["layout"] == layout):
            target = y["y"][:, cfg["leads"].index(m["lead"])]
            rs = {a: density_scores(target, row["mean"], row["spread"]) for a, row in m["predictions"].items()}
            records[layout]["probes"][f'{m["lead"]}:{m["leaves"]}'] = {
                a: {k: v.tolist() for k, v in row.items()} for a, row in rs.items()}
    return records


def summary(cfg, scored):
    out = {}
    alpha = .05/cfg["simultaneous_comparisons"]
    for layout, bundle in scored.items():
        tracks = np.asarray([k[0] for k in bundle["keys"]])
        groups = np.asarray(bundle["groups"])
        out[layout] = {}
        for track in sorted(set(tracks)):
            mask = tracks == track
            clusters = sorted(set(groups[mask]))
            cluster_masks = [mask & (groups == c) for c in clusters]
            rng = np.random.default_rng(cfg["seeds"][2])
            boot = rng.integers(len(clusters), size=(cfg["bootstrap_draws"], len(clusters)))

            def average(values):
                return np.mean([values[m].mean(axis=0) for m in cluster_masks], axis=0)

            table = {}
            for cell, scores in bundle["probes"].items():
                nll, diagnostics = {}, {}
                for arm, values in scores.items():
                    arrays = {k: np.asarray(v) for k, v in values.items()}
                    nll[arm] = np.asarray([arrays["nll"][m].mean() for m in cluster_masks])
                    pit = np.minimum(np.floor(arrays["pit"]*10).astype(int), 9)
                    diagnostics[arm] = dict(nll=float(nll[arm].mean()), rmse=np.sqrt(average(arrays["squared"])).tolist(),
                                            covered90=average(arrays["covered90"]).tolist(),
                                            pit=average(np.eye(10)[pit]).tolist())
                contrast = {}
                for a, b in CONTRASTS:
                    delta = nll[a]-nll[b]
                    contrast[f"{a}-{b}"] = dict(nll_gain=float(delta.mean()),
                        ci=np.quantile(delta[boot].mean(1), [alpha/2, 1-alpha/2]).tolist())
                table[cell] = dict(arms=diagnostics, paired=contrast)
            out[layout][track] = dict(windows=int(mask.sum()), clusters=len(clusters), cells=table)
    return out


def score():
    started = perf_counter()
    cfg, _, _ = registered()
    p = checked_predictions()
    q3.committed(LABELS)
    raw = losses(cfg, p, readz(LABELS))
    q3.seal(RAW, raw)
    write(SUMMARY, dict(result=summary(cfg, raw), known_driver=p["known_driver"], raw=digest(RAW), labels=digest(LABELS),
                        predictions=digest(PRED), original_rollout=digest(transfer.SUMMARY), wall_s=perf_counter()-started))


def verify():
    cfg, _, _ = registered()
    p = checked_predictions()
    q3.committed(LABELS, RAW, SUMMARY)
    training, prefix = [readz(x)["rows"] for x in (TRAIN, PREFIX)]
    replayed = 0
    for layout in LAYOUTS:
        _, _, _, held = inputs(cfg, layout, training, prefix)
        for row in (m for m in p["models"] if m["layout"] == layout):
            fitted = joblib.load(row["model"])
            for arm, saved in row["predictions"].items():
                mean, spread = predict_probe(fitted[arm], held[arm])
                if not np.array_equal(mean, saved["mean"]) or not np.array_equal(spread, saved["spread"]):
                    raise ValueError("a Q3 closure forecast failed exact replay")
                replayed += len(mean)
    raw = losses(cfg, p, readz(LABELS))
    if readz(RAW) != raw or q3.base.read(SUMMARY)["result"] != summary(cfg, raw):
        raise ValueError("Q3 closure scores did not replay")
    if p["known_driver"] != synthetic(cfg):
        raise ValueError("Q3 closure positive controls did not replay")
    write(AUDIT, dict(exact=True, joint_forecasts=replayed, models=len(p["models"]), dev_windows=cfg["windows"]["development"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "prefix", "forecast", "labels", "score", "verify"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage in ("train", "prefix", "labels"):
        collect(args.stage, args.workers)
    elif args.stage == "forecast":
        forecast(args.workers)
    else:
        {"freeze": freeze, "score": score, "verify": verify}[args.stage]()
