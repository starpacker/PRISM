"""Score conditional global shape information on the frozen T11 risk set."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import mdtraj as md
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v3 import t11_shape_partition as shape
from prism.v3.t03_dwell_reference import discrete_at_risk, hazard_cdf
from scripts import v3_audit_atlas_q3_contact as io
from scripts import v3_audit_auxiliary_opportunity as parent


native = parent.native
WRITE, READZ, DIGEST = io.WRITE, io.READZ, io.DIGEST
DEST = parent.DEST.with_name("atlas_v3_t11_shape_partition_v1")
CONFIG, TRAIN, HELD, FORECAST, LABELS, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "fit_input.json.gz", "prefixes.json.gz", "forecasts.json.gz", "labels.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
PARTITIONS = ("geometry", "sequence", "shift")
BASELINES = ("h3", "h4", "moments", "full")
ARMS = (*BASELINES, *PARTITIONS)
POLICIES = ("target", "shape")


def freeze():
    existing, roster = parent.registered()
    if any(c["replica"] != 1 or c["track"] != "train" for c in roster):
        raise ValueError("T11 shape screen can only use canonical R1")
    sources = (Path(__file__), Path(shape.__file__), parent.CONFIG, parent.DECISIONS, parent.SCORES,
               Path("prism/v3/t03_dwell_reference.py"), Path("prism/v2/operators.py"), Path("prism/v2/labels.py"))
    keys = ("folds", "train", "blocks", "horizon_frames", "observed_frames", "stride_ns", "seed", "bootstrap_draws",
            "brier_effect", "minimum_event_clusters", "minimum_disjoint_event_windows", "minimum_family_clusters")
    WRITE(CONFIG, dict(
        **{k: existing[k] for k in keys}, base=parent.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in sources},
        arms=ARMS, policies=POLICIES, leads=49,
        state_bytes=dict(h3=24, h4=32, moments=32, full=168, geometry=32, sequence=32, shift=32),
        parameters=dict(max_iter=65, max_leaf_nodes=15, learning_rate=.1, min_samples_leaf=80,
                        l2_regularization=5., early_stopping=False, random_state=existing["seed"]),
        tasks="The exact native T11 mass-weighted Rg task, threshold and dwell; always score 49-lead cumulative "
              "incidence Brier. Use the originally registered A and C origins; score all eligible C windows "
              "including groups omitted by earlier local fit-size rules, plus the prior matched subset.",
        source_protocol="Project A inputs and labels on frozen R1. Held C feature collection reads only the "
                        "authorized histories from the archived eligibility lists. Fit 72 groups on A, select "
                        "on different 24 A groups, freeze models and predict remaining 24 groups on C. Derive "
                        "held outcomes after predictions have been sealed.",
        physical_contrast="Compare Rg H3 plus one current between-group gyration term at the same 32 bytes "
                          "as H4 and four target-only moments. Provide common static reference geometry to "
                          "all arms, plus a same-operator shifted partition of matching residue count. "
                          "Full H21 is a larger-storage reference. Require the existing T11 0.01 Brier and "
                          "independent positive-event coverage for advancement. This is a representation probe."))


def registered():
    cfg = native.read(CONFIG)
    if any(DIGEST(Path(p)) != sha for p, sha in cfg["sources"].items()):
        raise ValueError("T11 shape screen dependency changed after freeze")
    old, roster = parent.registered()
    if cfg["train"] != old["train"] or cfg["folds"] != old["folds"]:
        raise ValueError("T11 shape screen crossed the frozen parent group split")
    return cfg, roster


def original_cases(path):
    return {r["cluster"]: next(t for t in r["rows"] if t["family"] == "T11") for r in READZ(path)["records"]}


def shard(case, cfg, opens, *, template=False):
    root = native.deploy.source_root()
    replica, stride = native.kernel.geometry(root, case)
    structure = atlas.build_structure(replica, opens * stride)
    reference = replace(structure, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float)) if template else None
    task = native.task_for(native.protocols()[1], 0, int(np.count_nonzero(structure.atom_name == "CA")), 300)
    if (task.protocol.history_frames, task.horizon_frames, task.protocol.stride_ns) != (
            cfg["observed_frames"], cfg["horizon_frames"], cfg["stride_ns"]):
        raise ValueError("T11 shape changed the physical clock")
    if native.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("T11 R1 coordinate source changed")
    return structure, reference, task


def grid(origins, width):
    return origins[:, None] + np.arange(1-width, 1)


def outcome(task, trace, origins, leads):
    heads, label = parent.responses("T11", task, trace, origins)
    if not np.array_equal(heads, origins) or label.shape != (len(origins), leads):
        raise ValueError("T11 archived risk set or identifiable first-passage grid changed")
    return np.where(label.any(axis=1), label.argmax(axis=1) + 1, leads + 1)


def features(target, shapes, static, dt):
    columns = shape.time_layouts(target, dt)
    x = columns | {k: np.column_stack((columns["h3"], v)) for k, v in zip(PARTITIONS, shapes.T, strict=True)}
    common = np.broadcast_to(static, (len(target), len(static)))
    return {k: np.column_stack((v, common)) for k, v in x.items()}


def project_case(job):
    cfg, case, early, late = job
    tick = perf_counter()
    a, c = np.asarray(early["fit"], dtype=int), np.asarray(late["held"], dtype=int)
    ha, hc = (grid(o, cfg["observed_frames"]) for o in (a, c))
    train_future = a[:, None] + np.arange(1, cfg["horizon_frames"]+1)
    early_frames, late_frames = np.unique(np.r_[ha.ravel(), train_future.ravel()]), np.unique(hc)
    if np.intersect1d(early_frames, late_frames).size:
        raise ValueError("T11 training labels overlap held permitted observations")
    keep = np.union1d(early_frames, late_frames)
    if not len(keep):
        return dict(cluster=case["cluster"], train=None, held=None, closure=0., worker_s=perf_counter()-tick)
    structure, reference, task = shard(case, cfg, keep, template=True)
    if (task.hash != early["task_hash"] or task.hash != late["task_hash"]
            or task.observable.op != "gyration" or not task.observable.args[0]):
        raise ValueError("T11 shape screen changed original task or mass weighting")
    target = execute(task.observable, structure)
    threshold = task.prediction.threshold
    xyz = structure.xyz_nm[np.searchsorted(keep, np.r_[a, c])]
    original = target[np.searchsorted(keep, np.r_[a, c])]
    tags = np.asarray([f"{chain}\t{int(res):07d}" for chain, res in zip(reference.chain_id, reference.residue_index)])
    regions = shape.bind(reference.xyz_nm[0], reference.mass, tags)
    statics = [float(execute(task.observable, reference)[0] / threshold), np.log(len(np.unique(tags))), threshold]
    components, closure, bindings = [], [], {}
    for role in PARTITIONS:
        mask = regions[role]
        internal, between = shape.components(xyz, reference.mass, mask)
        _, reference_between = shape.components(reference.xyz_nm, reference.mass, mask)
        closure.append(float(np.max(abs(internal + between - original**2))))
        components.append(between / threshold**2)
        statics.extend([float(reference.mass[mask].sum()/reference.mass.sum()), float(reference_between[0]/threshold**2)])
        bindings[role] = [parent.named(reference, np.flatnonzero(which)) for which in (mask, ~mask)]
    if max(closure) > 1e-10:
        raise ValueError("physical T11 partition does not recover the original gyration radius")
    trace = np.full(keep[-1]+1, np.nan)
    trace[keep] = target
    observed = np.column_stack(components)

    def record(origins, history, value):
        retained = np.log(trace[history] / threshold)
        return dict(cluster=case["cluster"], task=task.id, task_hash=task.hash,
                    origins=origins.tolist(), target=retained.tolist(), auxiliary=value.tolist(), static=statics)

    train = record(a, ha, observed[:len(a)]) | {"onset": outcome(task, trace, a, cfg["leads"]).tolist()}
    held = record(c, hc, observed[len(a):]) | {"bindings": bindings, "legacy_scored": "scores" in late}
    return dict(cluster=case["cluster"], train=train, held=held, closure=max(closure), worker_s=perf_counter()-tick)


def collect(workers):
    cfg, roster = registered()
    io.committed(CONFIG)
    early, late = original_cases(parent.DECISIONS), original_cases(parent.SCORES)
    tick = perf_counter()
    cases = parent.parallel(project_case, ((cfg, case, early[case["cluster"]], late[case["cluster"]]) for case in roster), workers)
    io.seal(TRAIN, dict(config=DIGEST(CONFIG), rows=[r["train"] for r in cases if r["train"] is not None]))
    io.seal(HELD, dict(config=DIGEST(CONFIG), rows=[r["held"] for r in cases if r["held"] is not None],
                      closure=max(r["closure"] for r in cases), wall_s=perf_counter()-tick,
                      worker_s=sum(r["worker_s"] for r in cases)))


def table(rows, dt):
    inputs = [features(r["target"], np.asarray(r["auxiliary"]), r["static"], dt)
              for r in rows if r["origins"]]
    return {a: np.concatenate([row[a] for row in inputs]) for a in ARMS}


def cumulative(onset, leads):
    return np.asarray(onset)[:, None] <= np.arange(1, leads+1)


def fit_fold(job):
    cfg, index, training, held = job
    tick = perf_counter()
    cal_index = (index + 1) % 5
    groups = cfg["folds"]
    fit = [r for r in training if groups[r["cluster"]] not in (index, cal_index)]
    cal = [r for r in training if groups[r["cluster"]] == cal_index]
    active = [r for r in held if groups[r["cluster"]] == index and r["origins"]]
    target = np.concatenate([r["onset"] for r in fit])
    truth = cumulative(np.concatenate([r["onset"] for r in cal]), cfg["leads"])
    membership = [r["cluster"] for r in cal for _ in r["origins"]]
    train, tune, evaluation = [table(r, cfg["stride_ns"]) for r in (fit, cal, active)]
    measured, scores, models = {}, {}, {}
    for arm in ARMS:
        x, y = discrete_at_risk(train[arm], target, last_identifiable=cfg["leads"])
        model = HistGradientBoostingClassifier(**cfg["parameters"]).fit(x, y)
        if list(model.classes_) != [False, True]:
            raise ValueError("T11 fit had no independent onset support")
        curve = hazard_cdf(model, tune[arm], last_identifiable=cfg["leads"])
        brier = np.square(curve - truth).mean(1)
        scores[arm] = float(parent.equal_clusters(zip(membership, brier, strict=True)).mean())
        measured[arm] = hazard_cdf(model, evaluation[arm], last_identifiable=cfg["leads"])
        models[arm] = model
    if set(r["cluster"] for r in fit) & set(r["cluster"] for r in active):
        raise ValueError("T11 evaluation group was used for fitting")
    choice = dict(target=min(BASELINES[:-1], key=scores.get), shape=min(PARTITIONS[:2], key=scores.get))
    model_path = DEST/f"fit_{index}.joblib"
    with model_path.open("xb") as stream:
        joblib.dump(models, stream, compress=3)
    predictions = []
    cursor = 0
    for row in active:
        endpoint = cursor + len(row["origins"])
        predictions.append(dict(cluster=row["cluster"], origins=row["origins"],
            arms={a: v[cursor:endpoint].tolist() for a, v in measured.items()}))
        cursor = endpoint
    return dict(fold=index, fit_groups=sorted(r["cluster"] for r in fit), cal_groups=sorted(r["cluster"] for r in cal),
                fit_windows=len(target), fit_events=int(np.count_nonzero(target <= cfg["leads"])),
                calibration=scores, choice=choice, model=str(model_path), model_sha=DIGEST(model_path),
                rows=predictions, worker_s=perf_counter()-tick)


def forecast(workers):
    cfg, _ = registered()
    io.committed(TRAIN, HELD)
    a, c = READZ(TRAIN), READZ(HELD)
    if any(r["config"] != DIGEST(CONFIG) for r in (a, c)):
        raise ValueError("T11 shape projection input changed")
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(fit_fold, ((cfg, i, a["rows"], c["rows"]) for i in range(5))))
    io.seal(FORECAST, dict(config=DIGEST(CONFIG), prefix=DIGEST(HELD), train=DIGEST(TRAIN), folds=records,
                          wall_s=perf_counter()-tick))


def sealed():
    p = READZ(FORECAST)
    io.committed(FORECAST, *(Path(f["model"]) for f in p["folds"]))
    if (p["config"], p["prefix"], p["train"]) != tuple(DIGEST(v) for v in (CONFIG, HELD, TRAIN)) or any(
            DIGEST(Path(f["model"])) != f["model_sha"] for f in p["folds"]):
        raise ValueError("sealed T11 forecasts changed")
    return p


def labels_case(job):
    cfg, case, metadata = job
    tick = perf_counter()
    origins = np.asarray(metadata["held"], dtype=int)
    if not len(origins):
        return dict(cluster=case["cluster"], origins=[], onset=[], disjoint=0, worker_s=perf_counter()-tick)
    indices = np.unique(origins[:, None] + np.arange(cfg["horizon_frames"]+1))
    structure, _, task = shard(case, cfg, indices)
    if task.hash != metadata["task_hash"]:
        raise ValueError("held T11 label task changed")
    trace = np.full(indices[-1]+1, np.nan)
    trace[indices] = execute(task.observable, structure)
    event = outcome(task, trace, origins, cfg["leads"])
    disjoint = []
    for start in origins[event <= cfg["leads"]]:
        if not disjoint or start - disjoint[-1] >= cfg["observed_frames"] + cfg["horizon_frames"]:
            disjoint.append(start)
    if np.count_nonzero(event <= cfg["leads"]) != metadata["events"] or len(disjoint) != metadata["disjoint_events"]:
        raise ValueError("sealed label derivation disagrees with original T11 event counts")
    if "truth_sha256" in metadata and sha256(cumulative(event, cfg["leads"]).astype(float).tobytes()).hexdigest() != metadata["truth_sha256"]:
        raise ValueError("T11 exact label hash failed on prior scored subset")
    return dict(cluster=case["cluster"], origins=origins.tolist(), onset=event.tolist(),
                disjoint=len(disjoint), worker_s=perf_counter()-tick)


def labels(workers):
    sealed()
    cfg, cases = registered()
    existing = original_cases(parent.SCORES)
    tick = perf_counter()
    rows = parent.parallel(labels_case, ((cfg, c, existing[c["cluster"]]) for c in cases), workers)
    io.seal(LABELS, dict(forecast=DIGEST(FORECAST), rows=rows, wall_s=perf_counter()-tick))


def scoring(cfg, p):
    io.committed(LABELS)
    labels = READZ(LABELS)
    if labels["forecast"] != DIGEST(FORECAST):
        raise ValueError("T11 labels belong to another prediction archive")
    truth = {r["cluster"]: r for r in labels["rows"] if r["origins"]}
    prefix = {r["cluster"]: r for r in READZ(HELD)["rows"] if r["origins"]}
    rows = []
    for fold in p["folds"]:
        for r in fold["rows"]:
            c = r["cluster"]
            row, inputs = truth.pop(c), prefix.pop(c)
            if r["origins"] != row["origins"] or r["origins"] != inputs["origins"]:
                raise ValueError("T11 sealed risk windows did not align")
            y = cumulative(row["onset"], cfg["leads"])
            risk = {}
            for a, curve in r["arms"].items():
                x = np.asarray(curve)
                if x.shape != y.shape or np.any(np.diff(x,axis=1) < 0.) or np.any((x < 0.) | (x > 1.)):
                    raise ValueError("invalid sealed 49-point T11 CDF")
                risk[a] = np.square(x-y).mean(1).tolist()
            risk.update({a: risk[b] for a,b in fold["choice"].items()})
            rows.append(dict(cluster=c, origins=r["origins"], event=int(y[:, -1].sum()), disjoint=row["disjoint"],
                             legacy=inputs["legacy_scored"], risk=risk))
    if truth or prefix:
        raise ValueError("T11 scoring omitted eligible windows")
    return rows


def summarize(cfg, rows):
    keys = (*ARMS, *POLICIES)
    results = {}
    for subset, cohort in (("all", rows), ("legacy", [r for r in rows if r["legacy"]])):
        values = np.asarray([[np.mean(r["risk"][a]) for a in keys] for r in cohort])
        resampled = np.random.default_rng(cfg["seed"]).integers(len(cohort), size=(cfg["bootstrap_draws"],len(cohort)))
        boot = values[resampled].mean(1)
        mean = dict(zip(keys, values.mean(0), strict=True))
        coverage = dict(clusters=len(cohort), windows=sum(len(r["origins"]) for r in cohort),
                        events=sum(r["event"] for r in cohort), disjoint=sum(r["disjoint"] for r in cohort),
                        event_clusters=sum(r["event"] > 0 for r in cohort))
        paired = {}
        for a in ("geometry", "sequence", "shift", "shape", "target"):
            paired[a] = {}
            for b in ("h3", "h4", "moments", "full", "shift", "target"):
                if a != b:
                    ci = [.005,.995] if (a,b) == ("shape","target") else [.025,.975]
                    paired[a][b] = dict(delta=float(mean[a]-mean[b]), interval=np.quantile(
                        boot[:, keys.index(a)]-boot[:, keys.index(b)], ci).tolist())
        promote = (paired["shape"]["target"]["interval"][1] <= -cfg["brier_effect"]
                   and coverage["disjoint"] >= cfg["minimum_disjoint_event_windows"]
                   and coverage["event_clusters"] >= cfg["minimum_event_clusters"]
                   and coverage["clusters"] >= cfg["minimum_family_clusters"])
        results[subset] = dict(means=mean, paired=paired, coverage=coverage, promotes=promote)
    return results


def score():
    cfg, _ = registered()
    tick = perf_counter()
    rows = scoring(cfg, sealed())
    io.seal(RAW, rows)
    WRITE(SUMMARY, dict(result=summarize(cfg, rows), scores=DIGEST(RAW), forecasts=DIGEST(FORECAST),
                        wall_s=perf_counter()-tick))


def verify():
    cfg, _ = registered()
    p = sealed()
    io.committed(RAW, SUMMARY)
    held = {r["cluster"]: r for r in READZ(HELD)["rows"]}
    curves = 0
    for fold in p["folds"]:
        estimators = joblib.load(fold["model"])
        for row in fold["rows"]:
            x = table([held[row["cluster"]]], cfg["stride_ns"])
            for a, model in estimators.items():
                rebuilt = hazard_cdf(model, x[a], last_identifiable=cfg["leads"])
                if not np.array_equal(rebuilt, row["arms"][a]):
                    raise ValueError("T11 held prediction did not replay")
                curves += len(rebuilt)
    rows = scoring(cfg, p)
    if rows != READZ(RAW) or summarize(cfg, rows) != native.read(SUMMARY)["result"]:
        raise ValueError("T11 scores did not replay")
    WRITE(AUDIT, dict(exact=True, held_curves=curves, clusters=len(rows), folds=len(p["folds"]),
                      max_additive_error=READZ(HELD)["closure"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "collect", "forecast", "labels", "score", "verify"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    if args.stage in ("collect", "forecast", "labels"):
        {"collect": collect, "forecast": forecast, "labels": labels}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score, "verify": verify}[args.stage]()
