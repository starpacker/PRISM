"""Test paired angular dynamics on the existing ATLAS T03 AND task."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from prism.v2 import atlas
from prism.v2.deployment import readout_paths
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from prism.v3.paired_angular import paired_uniforms, shuffled_partner
from scripts import v2_benchmark_atlas_rotamer as angular
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as prior
from scripts import v2_train_region_proposer as base
from scripts import v3_audit_atlas_joint_ast as audit
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = audit.DEST.with_name("atlas_v3_joint_angular_v1")
CONFIG = DEST / "config.json"
PREFIXES = prior.DEST / "forecasts.json.gz"
SITE_REGISTRY = prior.REFERENCE / "config.json"
CHILD_LABELS = prior.REFERENCE / "raw.json.gz"
ARMS = ("coupled", "independent", "shuffled", "marginal_product")
SEEDS = (20261127, 20261128, 20261129)
FOLDS = 4


def freeze():
    base.frozen()
    sources = (base.CONFIG, SITE_REGISTRY, PREFIXES, audit.CONFIG, Path(__file__).resolve().relative_to(Path.cwd()),
               Path("prism/v3/paired_angular.py"), Path("prism/v2/deployment.py"), Path("prism/v2/taskspec.py"),
               Path("scripts/v2_benchmark_atlas_rotamer.py"), Path("scripts/v3_audit_atlas_joint_ast.py"))
    coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_hashes={str(path): base.file_hash(path) for path in sources},
        label_hashes={str(audit.LEGACY): base.read(audit.LEGACY.with_name("summary.json"))["rows_sha256"],
                      str(CHILD_LABELS): base.read(audit.LEGACY_CONFIG)["existing_label_sha256"]},
        arms=ARMS, random_seeds=SEEDS, bootstrap_seed=20261130, folds=FOLDS, draws=64,
        retained_frames_per_site=3, observed_frames=21, stride_ns=.1, horizon_ns=5,
        task="Fixed registered two-site T03 AND. Primary is Brier across the 49 original onset leads.",
        fit="120 training R1 only. Fit each site's duration-aware angle kernel separately. Estimate one "
            "innovation correlation from cluster-cross-fitted randomized probability integral transforms.",
        inference="Forecasts access only static registry and sealed R1/R2/R3 development prefixes. "
                  "The two dynamics locations are the same registered χ1 physical coordinates in all arms.",
        comparisons="Coupled and independent use the same two marginal kernels and random seed budget. "
                    "Shuffled permutes whole B paths within draw ensembles. Marginal product uses coupled marginals.",
        scope="Exploratory fixed-layout free rollout on existing development tracks; no confirmation or Proposer claim.",
    ))


def registered():
    config = base.read(CONFIG)
    if any(base.file_hash(Path(name)) != hashed for name, hashed in config["source_hashes"].items()):
        raise ValueError("fixed paired-angular inputs changed")
    return config


def training_trace(case):
    root = deploy.source_root()
    replica, stride = base.kernel.geometry(root, case)
    structure = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    tasks = [parse_task(base.rotamer_dsl(query)) for query in base.rotamer.native_queries(root, case)]
    values = np.stack([execute(task.observable, structure) for task in tasks])
    if len(values) != 2 or coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("expected two unchanged registered R1 angle series")
    bins = angular.angle_bins(values)
    ages = angular.bucket(angular.dwell_ages(angular.core(values)))
    indices = (ages[:, :-1], bins[:, :-1], bins[:, 1:])
    counts = np.stack([np.zeros((4, angular.BINS, angular.BINS), dtype=np.int64) for _ in range(2)])
    for site in range(2):
        np.add.at(counts[site], tuple(column[site] for column in indices), 1)
    return case["cluster"], counts, indices


def transition_cdf(counts):
    marginal = counts.sum(axis=1) + np.eye(angular.BINS)
    marginal /= marginal.sum(axis=-1, keepdims=True)
    conditional = counts + 16 * marginal[:, None, :, :]
    conditional /= conditional.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(conditional, axis=-1)
    cdf[..., -1] = 1.
    return cdf


def seed_for(*identity):
    payload = ":".join(map(str, identity)).encode()
    return int.from_bytes(sha256(payload).digest()[:8], "big")


def fit(workers):
    cfg = registered()
    started = perf_counter()
    train = base.frozen()["train"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(training_trace, train))
    counts = np.sum([counts for _, counts, _ in rows], axis=0)
    groups = [seed_for(cluster) % cfg["folds"] for cluster, _, _ in rows]
    folds = {i: transition_cdf(counts - np.sum([item[1] for item, group in zip(rows, groups, strict=True)
                                               if group == i], axis=0))
             for i in range(cfg["folds"])}
    standardized = []
    for (cluster, _, (age, current, future)), group in zip(rows, groups, strict=True):
        lookup = folds[group][np.arange(2)[:, None], age, current]
        hi = np.take_along_axis(lookup, future[..., None], axis=-1)[..., 0]
        lo = np.take_along_axis(lookup, np.maximum(future - 1, 0)[..., None], axis=-1)[..., 0]
        lo = np.where(future == 0, 0., lo)
        scale = np.random.default_rng(seed_for(cluster, *cfg["random_seeds"])).random(lo.shape)
        standardized.append(ndtri(np.clip(lo + scale * (hi - lo), 1e-9, 1 - 1e-9)))
    pit = np.concatenate(standardized, axis=1)
    correlation = float(np.clip(np.corrcoef(pit)[0, 1], -.95, .95))
    path = DEST / "fit.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path, dict(config_sha256=base.file_hash(CONFIG), transitions_by_site=counts.sum((1, 2, 3)).tolist(),
                     fold_clusters=[groups.count(i) for i in range(cfg["folds"])], correlation=correlation,
                     correlation_by_cluster=[dict(cluster=x[0], rho=float(np.corrcoef(z)[0, 1]))
                                             for x, z in zip(rows, standardized, strict=True)],
                     cdf=transition_cdf(counts).tolist(), wall_seconds=perf_counter() - started))
    print(f"fit {len(rows)} clusters, {pit.shape[1]} paired transitions, rho={correlation:.6f}", flush=True)


def identity(row):
    return row["track"], row["system"], row["replica"], row["origin"]


def initialize_worker(cdf, correlation, draws, seeds):
    global FORECAST_INPUTS
    FORECAST_INPUTS = cdf, correlation, draws, seeds


def forecast_window(job):
    key, task, ordered = job
    cdf, correlation, draws, seeds = FORECAST_INPUTS
    prefixes = np.array([site["arms"]["direct_chi1"]["retained"] for site in ordered])
    cores = tuple(site["initial_basin"] for site in ordered)
    if prefixes.shape != (2, 3) or any(angular.initial_basin(p) != core for p, core in zip(prefixes, cores, strict=True)):
        raise ValueError("invalid sealed opening state")
    output, path_hashes = [], []
    started = perf_counter()
    for seed in seeds:
        rng = np.random.default_rng(seed_for(*key, seed))
        base_noise = rng.standard_normal((draws, task.horizon_frames, 2, 2))
        paths = {}
        for arm, dependence in (("coupled", correlation), ("independent", 0.)):
            uniforms = paired_uniforms(base_noise, dependence)
            paths[arm] = np.stack([angular.angular_paths(prefix, curve, uniform)
                                   for prefix, curve, uniform in zip(prefixes, cdf, uniforms, strict=True)])
        paths["shuffled"] = shuffled_partner(paths["coupled"], rng.permutation(draws))
        summaries = {arm: readout_paths(task, paired, initial_core=cores) for arm, paired in paths.items()}
        if not np.array_equal(summaries["coupled"]["child_onset_cdf"], summaries["shuffled"]["child_onset_cdf"]):
            raise ValueError("path shuffling changed empirical marginal CDFs")
        output.append({arm: dict(cdf=info["onset_cdf"].tolist(), child=info["child_onset_cdf"].tolist())
                       for arm, info in summaries.items()} | {
                           "marginal_product": dict(cdf=np.prod(summaries["coupled"]["child_onset_cdf"], axis=0).tolist())})
        path_hashes.append({arm: sha256(pair.tobytes()).hexdigest() for arm, pair in paths.items()})
    return dict(identity=key, cluster=ordered[0]["cluster"], query_ids=[site["query"] for site in ordered],
                task_sha256=task.hash, seeds=output, path_hashes=path_hashes, elapsed_seconds=perf_counter() - started)


def forecast(workers):
    cfg = registered()
    packed = read_gzip(DEST / "fit.json.gz")
    if packed["config_sha256"] != base.file_hash(CONFIG):
        raise ValueError("wrong paired-angular checkpoint")
    registry = {(c["track"], c["system"], c["replica"]): c for c in base.read(SITE_REGISTRY)["cases"] if c["track"] != "train"}
    grouped = defaultdict(dict)
    for site in read_gzip(PREFIXES)["rows"]:
        grouped[identity(site)][site["query"]] = site
    layout_budget = base.read(audit.CONFIG)["layout_budget"]
    tasks = {key: audit.compile_joint([base.rotamer_dsl(q) for q in value["queries"]], layout_budget)
             for key, value in registry.items()}
    jobs = [(key, tasks[key[:3]], [sites[leaf.id] for leaf in tasks[key[:3]].leaves])
            for key, sites in sorted(grouped.items()) if len(sites) == 2]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             initargs=(np.asarray(packed["cdf"]), packed["correlation"], cfg["draws"],
                                       cfg["random_seeds"])) as pool:
        rows = list(pool.map(forecast_window, jobs, chunksize=8))
    output = DEST / "forecast.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, dict(fit_sha256=base.file_hash(DEST / "fit.json.gz"), rows=rows,
                        wall_seconds=perf_counter() - started,
                        worker_seconds=sum(row["elapsed_seconds"] for row in rows)))
    print(f"sealed joint forecasts on {len(rows)} windows", flush=True)


def score():
    cfg = registered()
    forecast_path = DEST / "forecast.json.gz"
    sealed = read_gzip(forecast_path)
    if sealed["fit_sha256"] != base.file_hash(DEST / "fit.json.gz"):
        raise ValueError("forecast was generated with a different fit")
    if any(base.file_hash(Path(name)) != hashed for name, hashed in cfg["label_hashes"].items()):
        raise ValueError("original endpoint sources changed")
    joint = {(row["track"], row["system"], row["replica"], start["origin"]): start["lead"]
             for row in read_gzip(audit.LEGACY) if row["track"] != "train"
             for start in row["rows"] if start["eligible"]}
    if set(joint) != {tuple(row["identity"]) for row in sealed["rows"]} or len(joint) != len(sealed["rows"]):
        raise ValueError("joint forecast does not cover the frozen risk set")
    singles = {(*identity(row), row["query"]): row["event_lead"] for row in read_gzip(CHILD_LABELS)["rows"]}
    tracks = defaultdict(lambda: defaultdict(list))
    leads = np.arange(1, 50)
    raw = []
    for row in sealed["rows"]:
        key = tuple(row["identity"])
        outcome = leads >= (joint[key] or 50)
        child = np.array([leads >= (singles[(*key, query)] or 50) for query in row["query_ids"]])
        metrics = {}
        for arm in ARMS:
            paths = [seed[arm] for seed in row["seeds"]]
            metrics[arm] = float(np.mean((np.asarray([value["cdf"] for value in paths]) - outcome)**2))
            if arm != "marginal_product":
                for i, loss in enumerate(np.mean((np.asarray([value["child"] for value in paths]) - child)**2, axis=(0, 2))):
                    metrics[f"{arm}_child_{i}"] = float(loss)
        raw.append(dict(identity=key, cluster=row["cluster"], lead=joint[key], scores=metrics))
        tracks[key[0]][row["cluster"]].append(metrics)
    summary = {}
    for name, clusters in tracks.items():
        metrics = {field: np.array([np.mean([row[field] for row in rows]) for rows in clusters.values()])
                   for field in raw[0]["scores"]}
        sample = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(clusters), size=(5000, len(clusters)))
        differences = {arm: metrics["coupled"] - metrics[arm] for arm in ARMS if arm != "coupled"}
        summary[name] = dict(clusters=len(clusters), windows=sum(map(len, clusters.values())),
                             events=sum(row["lead"] is not None for row in raw if row["identity"][0] == name),
                             scores={key: float(value.mean()) for key, value in metrics.items()},
                             coupled_minus={key: dict(delta=float(value.mean()),
                                 ci95=np.quantile(value[sample].mean(axis=1), [.025, .975]).tolist())
                                 for key, value in differences.items()})
    output = DEST / "scores.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, raw)
    coverage._write(DEST / "summary.json", dict(forecast_sha256=base.file_hash(forecast_path),
                    scores_sha256=base.file_hash(output), config_sha256=base.file_hash(CONFIG),
                    paths_per_seed=cfg["draws"], windows=len(raw), tracks=summary, failures=[]))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage in {"fit", "forecast"}:
        {"fit": fit, "forecast": forecast}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
