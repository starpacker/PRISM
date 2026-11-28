"""Fit and score multiscale physical closure probes on the native ATLAS T03 roster."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np
import torch

from prism.v2 import atlas
from prism.v2.labels import circular_initial_core
from prism.v2.operators import angle, atom, distance, execute
from prism.v2.query_projector import _operand_supports
from prism.v3 import multiscale_closure as probe
from scripts import v2_benchmark_atlas_rotamer as angular
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as native
from scripts import v2_train_region_proposer as base
from scripts import v3_score_t03_critics as critics
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

OUT = Path("results/v3/atlas_v3_t03_multiscale_closure_v1")
CONFIG = OUT / "config.json"
FIT = OUT / "fit.json.gz"
FORECASTS = OUT / "densities.npz"
FORECAST_ROSTER = OUT / "forecast_roster.json.gz"
FORECAST_SEAL = OUT / "forecast_seal.json"
SCORES = OUT / "scores.json.gz"
SUMMARY = OUT / "summary.json"
CANDIDATE = "CA distance to closest supported same-chain nonlocal residue (sequence separation ≥4)"
BROADER = "Cα bend at the target and selected discarded angle/distance history, no coordinates after origin"
FIELDS = ("chi1_rad", "distance_nm")
TRACKS = ("validation_replica", "validation_replica_3", "validation_protein")
IDENTITY = ("system", "cluster", "track", "replica", "origin", "query")
WINDOWS = native.DEST / "forecasts.json.gz"
SOURCES = (
    Path(__file__), Path(probe.__file__), Path(critics.__file__),
    Path(native.__file__), Path(angular.__file__), Path(deploy.__file__),
    Path("prism/v2/atlas.py"), Path("prism/v2/operators.py"), Path("prism/v2/labels.py"),
    Path("data/splits/global_canonical.json"), native.REFERENCE / "config.json",
    native.DEST / "config.json", critics.CONFIG, WINDOWS,
)


def digest(path):
    return coverage._digest(path)


def freeze():
    _, roster, _ = critics.registered()
    if len(roster["train"]) != 120 or len(roster["development"]) != 111:
        raise ValueError("registered training or development source membership changed")
    train_groups = {row["cluster"] for row in roster["train"]}
    if len(train_groups) != 120 or any(row["track"] != "train" or row["replica"] != 1
                                       for row in roster["train"]):
        raise ValueError("training requires the 120 canonical R1 clusters")
    labels = {r["system"]: r for r in base.read(Path("data/splits/global_canonical.json"))["systems"]
              if r["dataset"] == "ATLAS"}
    sources = {}
    for phase in ("train", "development"):
        sources[phase] = []
        for case in roster[phase]:
            group = labels[case["system"]]
            track = case["track"]
            expected = "validation" if track == "validation_protein" else "train"
            if group["cluster"] != case["cluster"] or group["split"] != expected:
                raise ValueError("closure cohort differs from canonical source split")
            if phase == "development" and track not in TRACKS:
                raise ValueError("unexpected development track")
            if ((track == "validation_protein" and case["cluster"] in train_groups)
                    or (track in TRACKS[:2] and case["replica"] == 1)):
                raise ValueError("development source overlaps training replica or unseen group")
            sources[phase].append({k: case[k] for k in ("system", "cluster", "track", "replica", "xtc_stat")})
    if len({(r["system"], r["replica"]) for ss in sources.values() for r in ss}) != 231:
        raise ValueError("training and development reused a trajectory")
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    coverage._write(CONFIG, dict(
        schema="atlas-v3-t03-physical-multiscale-closure-v1",
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        snapshots={str(path): digest(path) for path in SOURCES}, sources=sources,
        arms=probe.ARMS, capacities=probe.CAPACITIES, layouts=probe.LAYOUTS, lags=probe.LAGS,
        prefix_frames=21, native_grid_ns=.1, original_task_horizon_ns=5.,
        fit_seed=261129, permutation_seed=261130, bootstrap_seed=261131,
        bootstrap_draws=5000, epochs=22, synthetic_epochs=24, synthetic_minimum_gain=.10,
        real_queries=2961, synthetic_seed=261132, synthetic_train_groups=24, synthetic_test_groups=12,
        auxiliary=CANDIDATE, discarded_context=BROADER,
        selection="The native T03 eligibility predicate gates the roster; its initial basin is recorded for audit and excluded from all probe inputs.",
        prediction="Independent conditional densities with R1-only feature centering/scale; initial prefix tensors only. Single mixture of three von Mises components in absolute χ1 and one log-normal physical distance marginal when present.",
        physical_scoring="NLL with a fixed -π angular PIT cut and Jacobian for the distance; report signed paired cluster bootstrap intervals, absolute NLL and PIT calibration for each field.",
        limitation="Window-level representation closure diagnosis for fixed candidate layouts and sampled context. No physical threshold for a closure certificate or long free-rollout result is registered.",
    ))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(path)) != h for path, h in cfg["snapshots"].items()):
        raise ValueError("registered snapshot changed")
    _, roster, sites = critics.registered()
    for phase, rows in cfg["sources"].items():
        if [{k: case[k] for k in rows[0]} for case in roster[phase]] != rows:
            raise ValueError(f"frozen case roster changed for {phase}")
    return cfg, roster, sites


def build_programs(reference, task, site):
    """Resolve the two auxiliary primitives using only the static topology and PDB."""
    atoms = np.flatnonzero(reference.atom_name == "CA")
    site_id = np.array(site["atom_indices"])
    chain = str(reference.chain_id[site_id[0]])
    residue = site["residue"]
    anchors = atoms[reference.chain_id[atoms] == chain]
    records = reference.residue_index[anchors]
    take = np.flatnonzero(records == residue)
    if len(take) != 1:
        raise ValueError(f"ambiguous target Cα on {task.id}")
    index = int(take[0])
    nonlocal_sites = np.flatnonzero(np.abs(np.arange(len(anchors)) - index) >= 4)
    if index in (0, len(anchors) - 1) or not len(nonlocal_sites):
        raise ValueError(f"insufficient local/nonlocal static support for {task.id}")
    xyz = reference.xyz_nm[0, anchors]
    ranked = np.linalg.norm(xyz[nonlocal_sites] - xyz[index], axis=1)
    nearest = int(nonlocal_sites[ranked.argmin()])

    def ca(i):
        return atom(chain=chain, resseq=int(records[i]), name="CA")

    return task.observable, distance(ca(index), ca(nearest), quantize=-1), angle(
        ca(index - 1), ca(index), ca(index + 1))


def execute_programs(programs, structure):
    return np.column_stack([execute(node, structure) for node in programs])


def task_records(reference, sites):
    checked = []
    for task, site in zip(critics.tasks(sites), sites, strict=True):
        programs = build_programs(reference, task, site)
        static_values = execute_programs(programs, reference)[0]
        kinds = []
        for node in programs:
            operands = _operand_supports(node, reference)
            named = [[[str(reference.chain_id[i]), int(reference.residue_index[i]), str(reference.atom_name[i])]
                      for i in indices] for indices in operands]
            kinds.append(dict(kind=node.op, units=node.unit, atoms=named,
                              program_sha256=critics.program_id(node)))
        checked.append((task, programs, static_values, kinds))
    return checked


def checked_reference(case):
    root = deploy.source_root()
    path = root / case["xtc"]
    if coverage._tag(path) != case["xtc_stat"]:
        raise ValueError(f"changed ATLAS source for {case['system']}")
    return path, critics.static_structure(case)


def load_trace(case):
    replica, stride = base.kernel.geometry(deploy.source_root(), case)
    trajectory = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    return trajectory


def train_case(case):
    start = perf_counter()
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("closure training requires canonical R1 only")
    _, ref = checked_reference(case)
    trace = load_trace(case)
    sites = angular.native_queries(deploy.source_root(), case)
    rows = []
    for task, programs, static, _ in task_records(ref, sites):
        values = execute_programs(programs, trace)
        for origin in coverage.window_origins(len(values), 21, 50):
            history = values[origin - 20:origin + 1]
            if circular_initial_core(task, history[:, 0]) is not None:
                rows.append((history, static, values[origin + np.asarray(probe.LAGS), :2]))
    return case["cluster"], rows, perf_counter() - start


def merge_training(cases):
    clusters, samples, weights = [], [], []
    for cluster, rows, _ in cases:
        if rows:
            clusters.extend([("train", cluster)] * len(rows))
            samples.extend(rows)
            weights.extend([1 / len(rows)] * len(rows))
    return tuple(map(np.stack, zip(*samples, strict=True))) + (clusters, np.asarray(weights))


def fit_suite(x, static, y, groups, weights, cfg, *, layouts, epochs):
    order = probe.shuffling_indices(groups, seed=cfg["permutation_seed"])
    states, seconds = {}, {}
    for layout in layouts:
        base_x, extra_x = probe.probe_features(x, static, layout)
        arms = probe.arm_features(base_x, extra_x, order)
        fields = 1 + int(probe.LAYOUTS[layout][1] > 0)
        for capacity in cfg["capacities"]:
            for arm in cfg["arms"]:
                start = perf_counter()
                key = recipe(layout, capacity, arm)
                states[key] = probe.fit_probe(arms[arm], static[:, 1], y, weights, fields=fields, capacity=capacity,
                                              seed=cfg["fit_seed"], epochs=epochs)
                seconds[key] = perf_counter() - start
    return states, seconds


def recipe(layout, capacity, arm):
    return "/".join((layout, capacity, arm))


def synthesize(groups, seed, track):
    """Persistent hidden driver measured by the discarded local-angle channel."""
    rng = np.random.default_rng(seed)
    per_group = 60
    n = groups * per_group
    centers = np.asarray([-np.pi / 3., np.pi / 3., np.pi])
    latent = rng.integers(3, size=n)
    previous = centers[rng.integers(3, size=n)]
    history = np.empty((n, 21, 3))
    history[:, :, 0] = previous[:, None] + rng.normal(0, .09, (n, 21))
    history[:, :, 1] = np.exp(rng.normal(0, .02, (n, 21)))
    history[:, :, 2] = .65 + .75 * latent[:, None] + rng.normal(0, .04, (n, 21))
    static = np.tile([0., 1., 1.5], (n, 1))
    out = np.empty((n, len(probe.LAGS), 2))
    out[:, :, 0] = centers[latent, None] + rng.normal(0, .10, (n, len(probe.LAGS)))
    out[:, :, 1] = np.exp(.27 * (latent[:, None] - 1.) + rng.normal(0, .035, (n, len(probe.LAGS))))
    return history, static, out, [(track, f"{track}:{i//per_group}") for i in range(n)], np.ones(n)


def positive_control(cfg):
    start = perf_counter()
    training = synthesize(cfg["synthetic_train_groups"], cfg["synthetic_seed"], "synthetic_train")
    held = synthesize(cfg["synthetic_test_groups"], cfg["synthetic_seed"] + 1, "synthetic_held")
    layout = "pair_h3_h1"
    states, _ = fit_suite(*training, cfg, layouts=(layout,), epochs=cfg["synthetic_epochs"])
    series, static, y, labels, _ = held
    order = probe.shuffling_indices(labels, seed=cfg["permutation_seed"])
    features = probe.arm_features(*probe.probe_features(series, static, layout), order)
    report = {}
    for capacity in cfg["capacities"]:
        nll = {}
        for arm in cfg["arms"]:
            nll[arm] = probe.measure_probe(probe.apply_probe(states[recipe(layout, capacity, arm)], features[arm],
                                                             static[:, 1]), y)[0].mean(axis=0)
        base_gain, sham_gain = (nll[k] - nll["extra"] for k in ("base", "permuted"))
        report[capacity] = dict(enabled=bool((np.minimum(base_gain, sham_gain) >
                                              cfg["synthetic_minimum_gain"]).all()),
                                absolute_nll={a: z.tolist() for a, z in nll.items()},
                                base_minus_extra=base_gain.tolist(), permuted_minus_extra=sham_gain.tolist())
    return dict(probes=report, wall_seconds=perf_counter() - start, seed=cfg["synthetic_seed"])


def fit(workers):
    cfg, roster, _ = registered()
    if FIT.exists():
        raise FileExistsError(FIT)
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(train_case, roster["train"]))
    data = merge_training(cases)
    if len({cluster for _, cluster in data[3]}) != 120:
        raise ValueError("a frozen R1 cluster has no legal training window")
    print("training rows", len(data[0]), flush=True)
    states, times = fit_suite(*data, cfg, layouts=probe.LAYOUTS, epochs=cfg["epochs"])
    positive = positive_control(cfg)
    writez(FIT, dict(config_sha256=digest(CONFIG), probes=states, positive_control=positive,
                     training_rows=len(data[0]), cluster_counts=dict(Counter(cluster for _, cluster in data[3])),
                     fit_seconds=times, prep_case_seconds=sum(c[2] for c in cases),
                     wall_seconds=perf_counter() - begin, device="CPU", workers=workers))


def prefix_case(args):
    case, sites, frozen_windows = args
    start = perf_counter()
    path, reference = checked_reference(case)
    lookup = {task.id: (task, programs, static, bindings)
              for task, programs, static, bindings in task_records(reference, sites)}
    rows = []
    with md.open(str(path)) as reader:
        for origin, group in sorted(frozen_windows.items()):
            prefix, times = deploy.raw_window(reader, reference, origin - 20, 21)
            for row in group:
                task, programs, static, bindings = lookup[row["query"]]
                series = execute_programs(programs, prefix)
                native_program = row["arms"]["direct_chi1"]
                if (not np.array_equal(series[-3:, 0], native_program["retained"])
                        or bindings[0]["program_sha256"] != native_program["program_sha256"]
                        or circular_initial_core(task, series[:, 0]) != row["initial_basin"]):
                    raise ValueError(f"native T03 prefix parity changed for {row['query']}")
                identity = {k: row[k] for k in IDENTITY}
                audit = dict(initial_basin=row["initial_basin"], task_sha256=task.hash, programs=bindings,
                             prefix_frames=(origin - 20, origin), duration_ns=float(times[-1] - times[0]),
                             prefix_sha256=sha256(series.tobytes()).hexdigest(),
                             coordinate_scalars_read=int(prefix.xyz_nm.size))
                rows.append((dict(identity, **audit), series, static))
    if coverage._tag(path) != case["xtc_stat"]:
        raise ValueError("source file changed during prefix read")
    return rows, perf_counter() - start


def forecast(workers):
    cfg, roster, sites = registered()
    if any(path.exists() for path in (FORECASTS, FORECAST_ROSTER, FORECAST_SEAL)):
        raise FileExistsError(FORECAST_SEAL)
    fit = read_gzip(FIT)
    if fit["config_sha256"] != digest(CONFIG):
        raise ValueError("closure state was fit outside the registered protocol")
    begin = perf_counter()
    windows = defaultdict(lambda: defaultdict(list))
    for row in read_gzip(WINDOWS)["rows"]:
        windows[(row["system"], row["replica"])][row["origin"]].append(row)
    arguments = [(c, sites[c["system"], c["replica"]], windows[c["system"], c["replica"]])
                 for c in roster["development"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        prepared = list(pool.map(prefix_case, arguments))
    identity, series, static = zip(*(row for rows, _ in prepared for row in rows), strict=True)
    if len(identity) != cfg["real_queries"] or len({tuple(r[k] for k in IDENTITY) for r in identity}) != len(identity):
        raise ValueError("different native T03 window roster")
    labels = [(row["track"], row["cluster"]) for row in identity]
    permutation = probe.shuffling_indices(labels, seed=cfg["permutation_seed"] + 1)
    predictions, durations = {}, {}
    series, static = np.stack(series), np.stack(static)
    for layout in cfg["layouts"]:
        arms = probe.arm_features(*probe.probe_features(series, static, layout), permutation)
        for capacity in cfg["capacities"]:
            for arm in cfg["arms"]:
                start = perf_counter()
                key = recipe(layout, capacity, arm)
                angular, distance = probe.apply_probe(fit["probes"][key], arms[arm], static[:, 1])
                predictions[key + "/angular"] = angular
                if distance is not None:
                    predictions[key + "/distance"] = distance
                durations[key] = perf_counter() - start
    np.savez_compressed(FORECASTS, **predictions)
    writez(FORECAST_ROSTER, dict(
        rows=identity, shuffled_source_indices=permutation.tolist(),
        prefix_case_seconds=sum(t for _, t in prepared), inference_seconds=durations,
        wall_seconds=perf_counter() - begin, workers=workers, device="CPU",
    ))
    coverage._write(FORECAST_SEAL, dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT),
                                       roster_sha256=digest(FORECAST_ROSTER), forecast_sha256=digest(FORECASTS)))
    print("sealed", len(identity), "density forecasts", flush=True)


def outcome_case(args):
    case, sites, windows = args
    start = perf_counter()
    _, reference = checked_reference(case)
    trace = load_trace(case)
    lookup = {task.id: (programs, values) for task, programs, _, _ in task_records(reference, sites)
              for values in (execute_programs(programs, trace),)}
    out = []
    for row in windows:
        programs, values = lookup[row["query"]]
        origin = row["origin"]
        if critics.program_id(programs[1]) != row["programs"][1]["program_sha256"]:
            raise ValueError("scored auxiliary mapping differs from sealed binding")
        onset = np.flatnonzero(angular.onsets(values[origin + 1:origin + 51, 0], row["initial_basin"]))
        event = int(onset[0] + 1) if len(onset) else None
        out.append((values[origin + np.asarray(probe.LAGS), :2], event))
    return out, perf_counter() - start


def summarize(scores, rows, events, cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    reports = {}
    groups = np.asarray([row["cluster"] for row in rows])
    event_frame = np.asarray([frame if frame is not None else np.inf for frame in events])
    for track in TRACKS:
        mask = np.asarray([row["track"] == track for row in rows])
        group_masks = tuple((groups == c) & mask for c in sorted(set(groups[mask])))
        draws = rng.integers(len(group_masks), size=(cfg["bootstrap_draws"], len(group_masks)))

        def cluster_means(values):
            return np.stack([values[gm].mean(axis=0) for gm in group_masks])

        def contrast(a, b):
            delta = cluster_means(a - b)
            return dict(delta=delta.mean(axis=0).tolist(),
                        ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0).tolist())

        records = {}
        for layout in cfg["layouts"]:
            for capacity in cfg["capacities"]:
                all_arms = {arm: scores[recipe(layout, capacity, arm)] for arm in cfg["arms"]}
                base_nll, extra_nll, fake_nll = (all_arms[a][0] for a in ("base", "extra", "permuted"))
                stats = {}
                for arm, (nll, pit) in all_arms.items():
                    bins = [cluster_means((pit >= lo) & (pit <= hi if hi == 1. else pit < hi)).mean(axis=0)
                            for lo, hi in zip(np.arange(10) / 10, np.arange(1, 11) / 10, strict=True)]
                    stats[arm] = dict(nll=cluster_means(nll).mean(axis=0).tolist(),
                                      central_90_coverage=cluster_means((pit >= .05) & (pit <= .95)).mean(axis=0).tolist(),
                                      pit_decile_frequencies=np.stack(bins, axis=-1).tolist())
                records[recipe(layout, capacity, "all")] = dict(
                    absolute=stats, base_minus_extra=contrast(base_nll, extra_nll),
                    base_minus_permuted=contrast(base_nll, fake_nll),
                    permuted_minus_extra=contrast(fake_nll, extra_nll),
                )
        retention = {}
        for capacity in cfg["capacities"]:
            h3, h4, pair = (scores[recipe(layout, capacity, "base")][0][..., :1]
                            for layout in ("target_h3", "target_h4", "pair_h3_h1"))
            retention[capacity] = dict(h3_minus_h4=contrast(h3, h4), h4_minus_pair=contrast(h4, pair))
        reports[track] = dict(closures=records, retention=retention, windows=int(mask.sum()),
                              clusters=len(group_masks), event_through_lag=[
                                  int((mask & (event_frame <= lag)).sum()) for lag in probe.LAGS],
                              native_events=int((mask & np.isfinite(event_frame)).sum()))
    return reports


def score(workers):
    cfg, roster, sites = registered()
    if SCORES.exists() or SUMMARY.exists():
        raise FileExistsError(SUMMARY)
    registered_seal = base.read(FORECAST_SEAL)
    expected = {k: digest(p) for k, p in (("config_sha256", CONFIG), ("fit_sha256", FIT),
                                          ("roster_sha256", FORECAST_ROSTER), ("forecast_sha256", FORECASTS))}
    if registered_seal != expected:
        raise ValueError("development outcomes require the previously sealed forecast and fit")
    begin = perf_counter()
    rows = read_gzip(FORECAST_ROSTER)["rows"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["system"], row["replica"]].append(row)
    jobs = [(case, sites[case["system"], case["replica"]], grouped[case["system"], case["replica"]])
            for case in roster["development"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(outcome_case, jobs))
    targets, events = zip(*(v for parts, _ in measured for v in parts), strict=True)
    scores, y = {}, np.stack(targets)
    with np.load(FORECASTS, allow_pickle=False) as distributions:
        for key in distributions.files:
            if key.endswith("/angular"):
                recipe_key = key.removesuffix("/angular")
                scores[recipe_key] = probe.measure_probe((distributions[key],
                                                           distributions.get(recipe_key + "/distance")), y)
    passed = read_gzip(FIT)["positive_control"]
    writez(SCORES, dict(target=y.tolist(), event_lead=events,
                        nll_and_pit={key: [v.tolist() for v in both] for key, both in scores.items()},
                        forecast_sha256=expected["forecast_sha256"], roster_sha256=expected["roster_sha256"]))
    coverage._write(SUMMARY, dict(
        tracks=summarize(scores, rows, events, cfg),
        lag_frames=probe.LAGS, lags_ns=[round(h * cfg["native_grid_ns"], 5) for h in probe.LAGS],
        fields=FIELDS, positive_control=passed, score_case_seconds=sum(t for _, t in measured),
        score_workers=workers, score_wall_seconds=perf_counter() - begin, score_sha256=digest(SCORES),
        forecast_seal_sha256=digest(FORECAST_SEAL), independent_free_rollout="NOT_RUN",
        confirmation_test="NOT_RUN", closure_certificate="NOT_REGISTERED",
    ))
    print("scored", len(y), "matched native T03 windows", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "freeze":
        freeze()
    else:
        globals()[args.stage](args.workers)


if __name__ == "__main__":
    main()
