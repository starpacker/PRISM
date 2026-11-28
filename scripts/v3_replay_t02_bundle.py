"""Cross R1-frozen T02 physical layouts with two independent-replica rollout kernels."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.relational_dynamics import generate_paths, load_model
from prism.v2.sidechain_proposer import expanded_bank
from prism.v2.taskspec import parse_task
from prism.v3.mixed_history_var import MixedHistoryVAR
from scripts import v3_audit_auxiliary_opportunity as opportunity

native = opportunity.native
digest = native.file_hash
write = native.coverage._write
ARCHIVE = Path("results/benchmark/atlas_t02_physical_v2.raw.json.gz")
NATIVE_CONFIG = ARCHIVE.with_name("atlas_t02_physical_v2.config.json")
SHARED = ARCHIVE.parent / "atlas_relational_dynamics_v1"
WEIGHTS = [SHARED / f"seed_{seed}.json" for seed in (20261231, 20270101, 20270102)]
DEST = ARCHIVE.parent / "atlas_v3_t02_bundle_replica_v1"
RAW = Path("workdir") / DEST.name
CONFIG, FIT, SEAL, SCORES, SUMMARY = (DEST / name for name in
    ("config.json", "fit.json.gz", "forecast_seal.json", "scores.json.gz", "summary.json"))
TRACKS = {"validation_replica": 2, "validation_replica_3": 3}
METHODS = ("shared", "mixed_var")
ARMS = ("H3", "H5", "H21", "BUNDLE", "REPLACE", "FINITE")


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    cohort = roster()
    keys = ("system", "cluster", "track", "replica", "pdb_sha256", "xtc", "xtc_stat")
    dependencies = [Path(__file__), opportunity.CONFIG, opportunity.DECISIONS, native.CONFIG,
                    NATIVE_CONFIG, SHARED / "config.json", *WEIGHTS, Path("prism/v3/mixed_history_var.py"),
                    Path("prism/v2/relational_dynamics.py"), Path("prism/v2/sidechain_proposer.py"),
                    Path("prism/v2/operators.py"), Path("prism/v2/atlas.py"), Path("prism/data.py")]
    write(CONFIG, dict(
        commit=opportunity.git("rev-parse", "HEAD"), sources={str(p): digest(p) for p in dependencies},
        label_git_blob=opportunity.git("rev-parse", f"HEAD:{ARCHIVE}"),
        cases={k: [{key: case[key] for key in keys} for case in v] for k, v in cohort.items()},
        arms=ARMS, methods=METHODS, retained_bytes=dict(H3=24, H5=40, H21=168, BUNDLE=40, REPLACE=40, FINITE=40),
        stride_ns=.1, forecast_frames=50, observed_frames=21, origin_stride_frames=71, draws=32,
        seeds=native.read(NATIVE_CONFIG)["rollout"]["seeds"], ridge=.001, bootstrap_seed=20261208,
        bootstrap_draws=5000, meaningful_relative_difference=.05,
        scope="Known protein: 30 registered R1 systems calibrate fixed R1-selected hard T02 layouts. "
              "Registered R2 and R3 score separately. There is no unseen-protein model or confirmation access.",
        mix="Mixed VAR uses one R1-only fit per query and each physical layout, with chart/angle encoding, "
            "one-step ridge and joint residual innovations. Shared uses three already frozen, task-independent "
            "relational fits on all 30 R1s, trained on generic mappings. Both update all physical coordinates from generated state.",
        match="At inference the target sample index and target standardized innovations are common across arms "
              "within each method. Seed noise arrays use the same leading entries for both methods. "
              "Both BUNDLE and REPLACE retain three target samples and two auxiliary values; H5 retains five target samples. "
              "H21 and archived VAR21 use a larger budget and are reported separately. Persistence is zero-memory apart from the current value.",
        evaluation="Native physical T02 circular energy, 50 forecast leads, 32 paths and three seeds. "
                   "Pending forecast score uses only sealed generated target paths, stored in float32 radians; "
                   "full float64 multivariate path hashes, native initial values and runtime stored in the manifest. "
                   "Forecast code reads only native initialization prefixes. Truth comes from the independent MDTraj archive after seal.",
    ))


def roster():
    parent = native.frozen()
    result = {track: sorted((c for c in parent["development"] if c["track"] == track), key=lambda c: c["cluster"])
              for track in TRACKS}
    result["train"] = sorted((c for c in parent["train"] if c["cluster"] in parent["levels"]["30"]),
                             key=lambda c: c["cluster"])
    keys = tuple(c["cluster"] for c in result["train"])
    if (len(keys) != 30 or any(tuple(c["cluster"] for c in members) != keys for members in result.values())
            or any(c["replica"] != TRACKS[track] for track in TRACKS for c in result[track])
            or len({c["xtc"] for members in result.values() for c in members}) != 90):
        raise ValueError("native same-protein replica cohort differs")
    return result


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(path)) != expected for path, expected in cfg["sources"].items()):
        raise ValueError("registered T02 replay inputs changed")
    return cfg, roster()


def geometry(case, cfg, *, fitting):
    root = native.deploy.source_root()
    rep, stride = native.kernel.geometry(root, case)
    length = (rep.n_frames + stride - 1) // stride
    origins = np.arange(cfg["observed_frames"] - 1, length - cfg["forecast_frames"], cfg["origin_stride_frames"])
    prefix = origins[:, None] - np.arange(cfg["observed_frames"] - 1, -1, -1)
    frames = np.arange(length) if fitting else prefix.ravel()
    observed = atlas.build_structure(rep, frames * stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = [parse_task(q["task"]) for q in case["queries"] if q["family"] == "T02"]
    if len(origins) != 14 or len(tasks) != 4 or any((task.protocol.history_frames, task.horizon_frames) != (21, 50)
                                                   for task in tasks):
        raise ValueError("registered cadence, query count or window count changed")
    return origins, observed, reference, tasks


def layout_tracks(selected, tasks, bank):
    if [repr(c.node) for c in bank] != [row["program"] for row in selected["bank"]]:
        raise ValueError("physical mapping no longer binds R1 atoms")
    rows = [q for q in selected["rows"] if q["family"] == "T02"]
    for task, row in zip(tasks, rows, strict=True):
        if row["status"] != "selected" or row["task_hash"] != task.hash:
            raise ValueError("expected same frozen T02 variable definitions")
        actions = dict(row["layouts"], H21=((0, 21),))
        for name in ARMS:
            mapping = actions[name]
            nodes = tuple(task.observable if i == 0 else bank[i-1].node for i, _ in mapping)
            yield task, name, nodes, tuple(h for _, h in mapping)


def fit_case(job):
    case, cfg, choice = job
    started = perf_counter()
    _, observed, reference, tasks = geometry(case, cfg, fitting=True)
    bank = expanded_bank(reference)
    cached, weights = {}, {}
    for task, name, nodes, lengths in layout_tracks(choice, tasks, bank):
        for node in nodes:
            if node not in cached:
                cached[node] = execute(node, observed)
        model = MixedHistoryVAR.fit(tuple(n.op for n in nodes), lengths, [cached[n] for n in nodes], ridge=cfg["ridge"])
        weights[f"{task.hash}/{name}"] = dict(kinds=model.kinds, lengths=model.lengths, transitions=observed.n_frames-max(lengths),
            **{key: getattr(model, key).tolist() for key in ("center", "scale", "offset", "coefficients", "factor")})
    return dict(cluster=case["cluster"], weights=weights, seconds=perf_counter()-started)


def choices():
    return {row["cluster"]: row for row in native.read_gzip(opportunity.DECISIONS)["records"]}


def fit(workers):
    cfg, cases = registered()
    selected = choices()
    began = perf_counter()
    rows = opportunity.parallel(fit_case, ((case, cfg, selected[case["cluster"]]) for case in cases["train"]), workers)
    native.writez(FIT, dict(config_sha256=digest(CONFIG), wall_s=perf_counter()-began, workers=workers, records=rows))


def forecast_case(job):
    case, cfg, choice, weights, shared = job
    began = perf_counter()
    origins, observed, reference, tasks = geometry(case, cfg, fitting=False)
    bank = expanded_bank(reference)
    predictors, trace, descriptors = {}, {}, {}
    cluster_seed = int.from_bytes(sha256(case["cluster"].encode()).digest()[:4], "big")
    noise_shape = (len(origins), cfg["draws"], cfg["forecast_frames"], 6)
    innovations = [np.random.default_rng(np.random.SeedSequence([seed, case["replica"], cluster_seed]))
                   .standard_normal(noise_shape) for seed in cfg["seeds"]]
    for task, name, nodes, lengths in layout_tracks(choice, tasks, bank):
        for node in nodes:
            if node not in trace:
                trace[node] = execute(node, observed).reshape(len(origins), cfg["observed_frames"])
        current = tuple(trace[n][:, -h:] for n, h in zip(nodes, lengths, strict=True))
        static = tuple(float(execute(n, reference)[0]) for n in nodes)
        kinds = tuple(n.op for n in nodes)
        saved = weights[f"{task.hash}/{name}"]
        if (kinds, lengths) != (tuple(saved["kinds"]), tuple(saved["lengths"])) or 8*sum(lengths) != cfg["retained_bytes"][name]:
            raise ValueError("R1 fit and initialized physical histories differ")
        var = MixedHistoryVAR(kinds, lengths, *(np.asarray(saved[key]) for key in
                                                ("center", "scale", "offset", "coefficients", "factor")))
        label = f"{task.id}/{name}"
        descriptor = dict(task=task.id, task_hash=task.hash, arm=name, nodes=[repr(n) for n in nodes],
                          lengths=lengths, final_target=current[0][:, -1].tolist(), physical_hashes={})
        for key in METHODS:
            targets, hashes = [], []
            for s, noise in enumerate(innovations):
                if key == "shared":
                    result = generate_paths(shared[s], kinds, current, static, innovations=noise[..., :len(nodes)])
                else:
                    result = var.generate(current, noise[..., :len(var.offset)])
                if not np.isfinite(result).all():
                    raise ValueError("nonfinite free path")
                hashes.append(sha256(result.tobytes()).hexdigest())
                targets.append(result[..., 0].astype(np.float32))
            predictors[f"{label}/{key}"] = np.stack(targets)
            descriptor["physical_hashes"][key] = hashes
        descriptors[label] = descriptor
    file = RAW / f"{case['system']}_R{case['replica']}.npz"
    np.savez_compressed(file, **predictors)
    return dict(system=case["system"], cluster=case["cluster"], replica=case["replica"], track=case["track"],
                origins=origins.tolist(), layouts=descriptors, path_file=str(file), file_sha256=digest(file),
                forecast_bytes=file.stat().st_size, seconds=perf_counter()-began)


def forecast(workers):
    cfg, cases = registered()
    saved = native.read_gzip(FIT)
    if (saved["config_sha256"] != digest(CONFIG) or opportunity.git("rev-parse", f"HEAD:{FIT}")
            != opportunity.git("hash-object", str(FIT))):
        raise ValueError("seal R1-only weights before forecasting")
    RAW.mkdir(parents=True, exist_ok=True)
    selected, begins = choices(), perf_counter()
    weights = {c["cluster"]: c["weights"] for c in saved["records"]}
    shared = [load_model(path) for path in WEIGHTS]
    jobs = ((case, cfg, selected[case["cluster"]], weights[case["cluster"]], shared)
            for key in TRACKS for case in cases[key])
    records = opportunity.parallel(forecast_case, jobs, workers)
    write(SEAL, dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT), records=records,
                     wall_s=perf_counter()-begins, workers=workers))


def risk(paths, truth):
    samples = np.asarray(paths, dtype=float)
    error = 2 * np.abs(np.sin((samples - truth[None, :, None]) / 2)).mean(axis=(2, 3))
    spread = np.abs(np.sin((samples[:, :, None] - samples[:, :, :, None]) / 2)).mean(axis=(2, 3, 4))
    return error - spread


def scores_case(job):
    record, case, labels, archived = job
    start = perf_counter()
    file = Path(record["path_file"])
    if digest(file) != record["file_sha256"]:
        raise ValueError("forecast bytes changed after seal")
    origins = np.array(record["origins"])
    rows = []
    with np.load(file, allow_pickle=False) as data:
        for label, descriptor in record["layouts"].items():
            q, arm = descriptor["task"], descriptor["arm"]
            target = labels[q]
            if (target["task_sha256"] != descriptor["task_hash"] or target["starts"] != record["origins"]
                    or (target["ordered_atoms"] != case[q]["atom_indices"])):
                raise ValueError("released truth does not match original physical task and time grid")
            series = np.asarray(target["trace_rad"])
            end = np.asarray(descriptor["final_target"])
            if np.max(np.abs(np.angle(np.exp(1j*(series[origins]-end))))) > 1e-12:
                raise ValueError("native prefix last coordinate mismatch")
            truth = series[origins[:, None] + np.arange(1, 51)]
            if arm == "H3":
                base = np.asarray([archived[q, o]["persistence"] for o in origins])
                observed = risk(end[None, :, None, None], truth)[0]
                np.testing.assert_allclose(base, observed, atol=1e-12, rtol=0.)
                target_var = [archived[q, o]["target_history_var"] for o in origins]
                rows.append(dict(task=q, arm="archived", persistence=base.tolist(), target_history_var=target_var))
            rows.append(dict(task=q, arm=arm, **{key: risk(data[f"{label}/{key}"], truth).tolist() for key in METHODS}))
    return dict(cluster=record["cluster"], track=record["track"], origins=record["origins"], scores=rows,
                seconds=perf_counter()-start)


def score(workers):
    cfg, cases = registered()
    if opportunity.git("rev-parse", f"HEAD:{SEAL}") != opportunity.git("hash-object", str(SEAL)):
        raise ValueError("seal physical paths before loading independent truth")
    forecast = native.read(SEAL)
    if (forecast["config_sha256"], forecast["fit_sha256"]) != (digest(CONFIG), digest(FIT)):
        raise ValueError("wrong forecast lineage")
    if cfg["label_git_blob"] != opportunity.git("hash-object", str(ARCHIVE)):
        raise ValueError("native angle archive changed")
    began = perf_counter()
    truth = native.read_gzip(ARCHIVE)
    records = {(c["system"], c["replica"]): c for track in TRACKS for c in cases[track]}
    angles = {(r["identity"]["system"], r["identity"]["replica"]): {q["query"]: q for q in r["queries"]}
              for r in truth["traces"] if r["identity"]["track"] in TRACKS}
    baseline = defaultdict(dict)
    for r in truth["rows"]:
        if r["track"] in TRACKS:
            baseline[r["system"], r["replica"]][r["query"], r["origin"]] = r["scores"]
    jobs = []
    for row in forecast["records"]:
        key = (row["system"], row["replica"])
        queries = {q["task"]["id"]: q for q in records[key]["queries"] if q["family"] == "T02"}
        jobs.append((row, queries, angles[key], baseline[key]))
    measurements = opportunity.parallel(scores_case, jobs, workers)
    native.writez(SCORES, dict(seal_sha256=digest(SEAL), records=measurements))
    result = {}
    for track in TRACKS:
        arms = defaultdict(list)
        individual = [row for row in measurements if row["track"] == track]
        for row in individual:
            for item in row["scores"]:
                for key in METHODS if item["arm"] != "archived" else ("persistence", "target_history_var"):
                    arms[key, item["arm"]].append((row["cluster"], float(np.mean(item[key]))))
        values = {f"{method}/{arm}": opportunity.equal_clusters(items) for (method, arm), items in arms.items()}
        bootstrap = np.random.default_rng(cfg["bootstrap_seed"]).integers(30, size=(cfg["bootstrap_draws"], 30))
        contrasts = {}
        for method in METHODS:
            bundle = values[f"{method}/BUNDLE"]
            for arm in ("H3", "H5", "H21", "FINITE", "REPLACE"):
                other = values[f"{method}/{arm}"]
                paired = bundle - other
                draw = paired[bootstrap].mean(axis=1)
                relative = draw + cfg["meaningful_relative_difference"] * other[bootstrap].mean(axis=1)
                contrasts[f"{method}/BUNDLE-{arm}"] = dict(delta=float(paired.mean()), ci95=np.quantile(draw, [.025,.975]).tolist(),
                                                           clears_effect=bool(np.quantile(relative, .975) < 0))
        result[track] = dict(clusters=len(individual), task_windows=sum(len(r["origins"])*4 for r in individual),
                             scores={key: float(v.mean()) for key, v in values.items()}, contrasts=contrasts)
    write(SUMMARY, dict(seal_sha256=digest(SEAL), score_sha256=digest(SCORES), tracks=result,
                        score_wall_s=perf_counter()-began, forecast_wall_s=forecast["wall_s"],
                        forecast_worker_s=sum(r["seconds"] for r in forecast["records"]),
                        stored_forecast_bytes=sum(r["forecast_bytes"] for r in forecast["records"]), workers=workers))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"fit": fit, "forecast": forecast, "score": score}[args.stage](args.workers)
