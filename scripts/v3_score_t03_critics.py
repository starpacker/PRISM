"""Freeze, fit, predict and score the matched native ATLAS T03 critic matrix."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np
from scipy.special import ndtr

from prism.v2 import atlas
from prism.v2.dynamics import TokenDynamics
from prism.v2.operators import Structure, execute
from prism.v2.proposed_t03_rollout import bridge_angles
from prism.v2.relational_dynamics import generate_paths, load_model
from prism.v2.sidechain_proposer import expanded_bank
from prism.v2.taskspec import parse_task
from prism.v3 import t03_critics as scoring
from scripts import v2_benchmark_atlas_rotamer as angular
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as parent
from scripts import v2_train_region_proposer as base
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_t03_critics_v1")
LAYOUTS = ("direct_chi1", "ridge_proposer", "component_indirect", "component_swapped")
METHODS = ("shared", "specialized", "ar_var")
ARCHIVED = ("persistence", "var21", "angular_duration", "direct_hgb")
TRACKS = {"validation_protein", "validation_replica", "validation_replica_3"}
IDENTITY = ("system", "cluster", "track", "replica", "origin", "query")
PARENT = parent.DEST
REFERENCE = parent.REFERENCE
FIT = DEST / "fit.json"
FORECASTS = DEST / "forecasts.json.gz"
SCORES = DEST / "scores.json.gz"
CONFIG = DEST / "config.json"
ANGULAR = PARENT / "matched_angular" / "fit.json"


def digest(path):
    return base.file_hash(path)


def program_id(node):
    return sha256(repr(node).encode()).hexdigest()


def freeze():
    roster, cfg = parent.registered()
    source = [
        Path(__file__), Path(scoring.__file__), Path(parent.__file__), Path(angular.__file__),
        Path("prism/v2/proposed_t03_rollout.py"), Path("prism/v2/dynamics.py"),
        Path("prism/v2/relational_dynamics.py"), Path("prism/v2/sidechain_proposer.py"),
        PARENT / "config.json", PARENT / "fit.json", PARENT / "dynamics.json",
        PARENT / "forecasts.json.gz", ANGULAR, REFERENCE / "config.json",
    ]
    if len(roster["train"]) != 120 or len(roster["development"]) != 111:
        raise ValueError("registered roster differs")
    coverage._write(CONFIG, dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        snapshots={str(path.resolve().relative_to(Path.cwd())): digest(path) for path in source},
        reference_sha256=cfg["reference_sha256"],
        r1_clusters=cfg["train_clusters"], development_sources=len(roster["development"]),
        layouts=LAYOUTS, dynamics=METHODS, seeds=cfg["seeds"], draws=cfg["draws"],
        observed_frames=21, history_frames=3, stride_ns=.1, horizon_frames=50,
        differences=dict(smallest_brier=.01, minimum_coverage=1., allowed_material_rank_reversal=.10,
                         bootstrap_seeds=5000, bootstrap_seed=20261128,
                         ranking_pairs=[["direct_chi1", "component_swapped"],
                                        ["component_indirect", "component_swapped"]]),
        split="Frozen 120 R1 training clusters, disjoint unseen R1 development plus same-protein R2/R3 development. No confirmation/test.",
        representation="Separate regularized R1 multinomial onset model per layout with invariant features of three retained samples, static references, operator and registered prefix basin.",
        rollout="Three samples per scalar, same 21 eligible observation frames, task basin, static PDB bridge, draws and physical clock. Shared CDF and path digest replayed exactly. Specialized uses prior torsion duration and new noncircular chart bins. Linear AR/VAR advances three physical lags and decodes at each next step.",
        provenance="Existing layouts are frozen per window. The current component proposer exactly duplicates the direct target; ridge/indirect are independently trained selections and swapped uses the other site's selection. Role-specific named fixed finite-search policy has not been trained.",
        evaluation="Separate scoring reads independent raw references only after config, fit and forecasts are sealed. Bootstrap the equal-protein mean contrasts separately by track.",
    ))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(path)) != value for path, value in cfg["snapshots"].items()):
        raise ValueError("changed frozen source")
    roster, parent_cfg = parent.registered()
    if cfg["reference_sha256"] != parent_cfg["reference_sha256"]:
        raise ValueError("registered reference differs")
    reference = base.read(REFERENCE / "config.json")
    queries = {(case["system"], case["replica"]): case["queries"] for case in reference["cases"]}
    return cfg, roster, queries


def tasks(queries):
    return [parse_task(base.rotamer_dsl(q)) for q in queries]


def train_case(case):
    started = perf_counter()
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("critic fit requires registered R1 only")
    root = deploy.source_root()
    replica, stride = base.kernel.geometry(root, case)
    trajectory = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    reference = replace(trajectory, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    candidates = expanded_bank(reference, limit=parent._MODELS[0].anchor_limit)
    targets = tasks(angular.native_queries(root, case))
    values = {c.node: execute(c.node, trajectory) for c in candidates}
    static = {c.node: c.reference_value for c in candidates}
    values.update({task.observable: execute(task.observable, trajectory) for task in targets})
    static.update({task.observable: float(execute(task.observable, reference)[0]) for task in targets})
    origins = coverage.window_origins(trajectory.n_frames, 21, scoring.HORIZON)
    routes_used = set()
    training = {layout: [] for layout in LAYOUTS}
    for origin in origins:
        history = slice(origin - 20, origin + 1)
        prefix = replace(trajectory, xyz_nm=trajectory.xyz_nm[history])
        candidate_prefix = np.stack([values[c.node][history] for c in candidates])
        selections = parent.routes(targets, reference, prefix, candidates, candidate_prefix,
                                   parent._MODELS, parent._RIDGE)
        for task, selection in zip(targets, selections, strict=True):
            target = values[task.observable]
            basin = angular.initial_basin(target[history])
            if basin is None:
                continue
            future = target[origin + 1:origin + scoring.HORIZON + 1]
            hits = np.flatnonzero(angular.onsets(future, basin))
            onset = int(hits[0]) + 1 if len(hits) else scoring.HORIZON
            for layout in LAYOUTS:
                node = selection[layout][0]
                routes_used.add(node)
                retained = values[node][origin - 2:origin + 1]
                features = scoring.representation_features(node.op, retained, static[node],
                                                           static[task.observable], basin)
                training[layout].append((features, onset))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("changed R1 source during fit")
    return (case["cluster"], training,
            [(node.op, values[node], static[node]) for node in sorted(routes_used, key=program_id)],
            perf_counter() - started)


def train(workers):
    cfg, roster, _ = registered()
    start = perf_counter()
    arguments = roster["train"]
    with ProcessPoolExecutor(max_workers=workers, initializer=parent.install) as pool:
        cases = list(pool.map(train_case, arguments))
    if {case[0] for case in cases} != set(cfg["r1_clusters"]):
        raise ValueError("critic training clusters differ")
    traces = defaultdict(list)
    for _, _, selected, _ in cases:
        for kind, values, reference in selected:
            traces[kind].append((values, reference))
    specialist = {kind: scoring.fit_specialist(kind, rows) for kind, rows in traces.items()
                  if kind != "torsion"}
    var = {}
    for kind, rows in traces.items():
        model = scoring.fit_var(kind, rows, 7)
        var[kind] = {k: getattr(model, k).tolist() for k in ("mean", "scale", "coef", "noise")}
    probes, counts = {}, {}
    for layout in LAYOUTS:
        x, onset = zip(*(row for _, found, _, _ in cases for row in found[layout]), strict=True)
        probes[layout] = scoring.fit_probe(x, onset)
        counts[layout] = dict(windows=len(x), events=sum(o != scoring.HORIZON for o in onset))
    coverage._write(FIT, dict(
        config_sha256=digest(CONFIG), probes=probes, training_rows=counts, ar_var=var,
        specialist=specialist, trace_counts={kind: len(rows) for kind, rows in traces.items()},
        ar_var_transitions={kind: sum(len(range(0, len(values) - 3, 7)) for values, _ in rows)
                            for kind, rows in traces.items()},
        worker_seconds=sum(c[-1] for c in cases), wall_seconds=perf_counter() - start,
    ))
    print("R1 fit", counts, "wall", perf_counter() - start, flush=True)


def static_structure(case):
    path = deploy.source_root() / case["pdb"]
    if digest(path) != case["pdb_sha256"]:
        raise ValueError("changed frozen static PDB")
    reference = md.load_pdb(str(path))
    atoms = list(reference.top.atoms)
    return Structure(
        reference.xyz.astype(float), np.array([a.element.mass for a in atoms]),
        np.array([a.residue.index for a in atoms]), np.array([a.residue.name for a in atoms]),
        np.array([a.name for a in atoms]), np.array([a.residue.chain.chain_id for a in atoms]),
        np.array([a.element.symbol for a in atoms]),
    )


_SHARED = _BRIDGE = _DURATION = _VAR = _BINS = _PROBES = _LIMIT = None


def install_forecast():
    global _SHARED, _BRIDGE, _DURATION, _VAR, _BINS, _PROBES, _LIMIT
    state = base.read(FIT)
    if state["config_sha256"] != digest(CONFIG):
        raise ValueError("critic fit predates configuration")
    _SHARED = load_model(PARENT / "dynamics.json")
    _BRIDGE = base.read(PARENT / "fit.json")["readouts"]
    _DURATION = np.asarray(base.read(ANGULAR)["transition"])
    _VAR = {kind: TokenDynamics(3, *(np.asarray(params[k]) for k in ("mean", "scale", "coef", "noise")))
            for kind, params in state["ar_var"].items()}
    _BINS = state["specialist"]
    _PROBES = state["probes"]
    _LIMIT = parent.policies()[0][0].anchor_limit


def forecast_case(argument):
    case, sites, sealed, cfg = argument
    started = perf_counter()
    if case["track"] not in TRACKS:
        raise ValueError(f"unregistered evaluation track {case['track']}")
    reference = static_structure(case)
    task_lookup = {task.id: task for task in tasks(sites)}
    bank = {program_id(c.node): (c.node, c.reference_value) for c in expanded_bank(reference, limit=_LIMIT)}
    bank.update({program_id(task.observable): (task.observable, float(execute(task.observable, reference)[0]))
                 for task in task_lookup.values()})
    forecasts, timings = [], Counter()
    for row in sealed:
        task = task_lookup[row["query"]]
        target_reference = bank[program_id(task.observable)][1]
        basin = row["initial_basin"]
        old = row["arms"]
        if (old["direct_chi1"]["cdf"] != old["component_proposer"]["cdf"]
                or old["direct_chi1"]["draw_sha256"] != old["component_proposer"]["draw_sha256"]):
            raise ValueError("trained direct alias disagrees with its control")
        cells = {}
        for layout in LAYOUTS:
            info = old[layout]
            node, source_reference = bank[info["program_sha256"]]
            kind = node.op
            retained = np.asarray(info["retained"])
            if kind != info["operator"] or retained.shape != (3,) or info["retained_bytes"] != 24:
                raise ValueError("sealed prefix and static mapping differ")
            moment = perf_counter()
            features = scoring.representation_features(kind, retained, source_reference, target_reference, basin)
            probes = scoring.predict_probe(_PROBES[layout], features).tolist()
            timings["representation"] += perf_counter() - moment
            cells[layout] = dict(operator=kind, program=info["program"], program_sha256=info["program_sha256"],
                                 representation=probes, static_scalar=source_reference,
                                 retained_bytes=info["retained_bytes"], methods={method: [] for method in METHODS})
            for i, seed in enumerate(cfg["seeds"]):
                dims = (cfg["draws"], cfg["horizon_frames"])
                normal, bridge_uniform = parent.seeded_uniforms(case, task, row["origin"], seed, dims)
                # The first innovation is shared by the Gaussian controls; map it
                # monotonically to the specialist's first uniform innovation.
                random_key = ":".join(str(x) for x in (*parent.key(row), seed, "remaining"))
                rng = np.random.default_rng(int.from_bytes(sha256(random_key.encode()).digest()[:8], "big"))
                extra = rng.standard_normal(dims)
                uniform = np.stack((ndtr(normal[0, :, :, 0]), ndtr(extra)), axis=-1)
                var_noise = np.stack((normal[0, :, :, 0], extra), axis=-1) if kind == "torsion" else normal[0]
                for method in METHODS:
                    moment = perf_counter()
                    if method == "shared":
                        coordinate = generate_paths(_SHARED, (kind,), (retained,), (source_reference,),
                                                    innovations=normal)[0, :, :, 0]
                    elif method == "ar_var":
                        coordinate = scoring.predict_var(kind, _VAR[kind], retained, source_reference, var_noise)
                    elif kind == "torsion":
                        coordinate = angular.angular_paths(retained, _DURATION, uniform)
                    else:
                        coordinate = scoring.specialist_paths(kind, _BINS[kind], retained, source_reference, uniform)
                    if info["direct"]:
                        angles = coordinate
                    else:
                        bridge = _BRIDGE[kind]
                        indices = (bridge_uniform * len(bridge["residual"])).astype(int)
                        angles = bridge_angles(kind, coordinate, source_reference, target_reference, bridge, indices)
                    cdf = scoring.forecast_cdf(angles, basin).tolist()
                    physical_digest = sha256(angles.tobytes()).hexdigest()
                    if method == "shared" and (cdf != info["cdf"][i] or physical_digest != info["draw_sha256"][i]):
                        raise ValueError("shared dynamics do not replay the archived run")
                    stats = scoring.path_summary(angles)
                    cells[layout]["methods"][method].append(dict(cdf=cdf, path_sha256=physical_digest, physical=stats))
                    timings[method] += perf_counter() - moment
        forecasts.append(dict(**{k: row[k] for k in IDENTITY}, initial_basin=basin, layouts=cells))
    return forecasts, timings, perf_counter() - started


def forecast(workers):
    if FORECASTS.exists():
        raise FileExistsError(FORECASTS)
    cfg, roster, queries = registered()
    sealed = read_gzip(PARENT / "forecasts.json.gz")
    if sealed["fit_sha256"] != digest(PARENT / "fit.json"):
        raise ValueError("archived forecast has a mismatched fit")
    grouped = defaultdict(list)
    for row in sealed["rows"]:
        grouped[row["system"], row["replica"]].append(row)
    arguments = [(c, queries[c["system"], c["replica"]], grouped[c["system"], c["replica"]], cfg)
                 for c in roster["development"]]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install_forecast) as pool:
        results = list(pool.map(forecast_case, arguments))
    rows = [r for found, _, _ in results for r in found]
    if len(rows) != 2961 or len({parent.key(r) for r in rows}) != len(rows):
        raise ValueError("sealed forecast coverage differs")
    totals = sum((cost for _, cost, _ in results), Counter())
    writez(FORECASTS, dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT), rows=rows,
                           method_worker_seconds=totals, total_worker_seconds=sum(r[-1] for r in results),
                           wall_seconds=perf_counter() - start))
    coverage._write(DEST / "seal.json", dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT),
                                            forecasts_sha256=digest(FORECASTS), windows=len(rows)))
    print("sealed", len(rows), digest(FORECASTS), flush=True)


def evaluate():
    if SCORES.exists():
        raise FileExistsError(SCORES)
    cfg, _, _ = registered()
    seal = base.read(DEST / "seal.json")
    if (seal["config_sha256"], seal["fit_sha256"], seal["forecasts_sha256"]) != (
            digest(CONFIG), digest(FIT), digest(FORECASTS)):
        raise ValueError("forecast must be sealed before reading references")
    bundle = read_gzip(FORECASTS)
    truth_path = REFERENCE / "raw.json.gz"
    if cfg["reference_sha256"] != digest(truth_path):
        raise ValueError("registered independent labels differ")
    reference = {parent.key(r): r for r in read_gzip(truth_path)["rows"]}
    if {parent.key(row) for row in bundle["rows"]} != set(reference):
        raise ValueError("eligible windows differ")
    start = perf_counter()
    rows = []
    columns = ("representation", *METHODS)
    for row in bundle["rows"]:
        observed = reference[parent.key(row)]
        basin, onset = row["initial_basin"], observed["event_lead"]
        if (basin, row["track"], row["cluster"]) != (
                observed["initial_basin"], observed["track"], observed["cluster"]):
            raise ValueError("independent labels disagree with frozen prefix state")
        scores = {}
        physics = {}
        for layout, result in row["layouts"].items():
            scores[layout] = dict(representation=scoring.scored_cdf([result["representation"]], onset).tolist())
            physics[layout] = {}
            for method, reps in result["methods"].items():
                scores[layout][method] = scoring.scored_cdf([r["cdf"] for r in reps], onset).tolist()
                physics[layout][method] = [r["physical"] for r in reps]
        rows.append(dict(**{k: row[k] for k in IDENTITY}, onset=onset, scores=scores, physics=physics,
                         truth_physics=scoring.path_summary(np.asarray(observed["future_rad"])[None]),
                         archived={k: observed["scores"][k]["onset_brier"] for k in ARCHIVED}))
    writez(SCORES, rows)
    by_track = defaultdict(list)
    for row in rows:
        by_track[row["track"]].append(row)
    tracks = {}
    for role, role_rows in sorted(by_track.items()):
        groups = defaultdict(list)
        for row in role_rows:
            groups[row["cluster"]].append(row)
        draws = np.random.default_rng(cfg["differences"]["bootstrap_seed"]).integers(
            len(groups), size=(cfg["differences"]["bootstrap_seeds"], len(groups)))
        values = {layout: {col: np.array([np.mean([r["scores"][layout][col] for r in windows])
                                         for windows in groups.values()]) for col in columns}
                  for layout in LAYOUTS}

        def contrast(delta):
            return dict(mean=float(np.mean(delta)), ci95=np.quantile(delta[draws].mean(axis=-1), [.025, .975]).tolist())

        pairs = {}
        for a, b in combinations(LAYOUTS, 2):
            delta = {col: values[a][col] - values[b][col] for col in columns}
            threshold = cfg["differences"]["smallest_brier"]
            reversals = {}
            for other in ("representation", "specialized", "ar_var"):
                material = (np.abs(delta["shared"]) >= threshold) & (np.abs(delta[other]) >= threshold)
                reversals[other] = dict(material_clusters=int(material.sum()),
                                        reversed_clusters=int(np.sum(material & (delta["shared"] * delta[other] < 0))))
            pairs[f"{a} minus {b}"] = dict(contrasts={col: contrast(delta[col]) for col in columns},
                                            shared_material_reversals=reversals)
        def metrics(per_cluster):
            metrics = [np.mean([np.asarray(x) for x in cluster], axis=0) for cluster in per_cluster]
            return np.mean(metrics, axis=0).tolist()
        physical = {}
        for metric in ("core_occupancy", "core_transition_fraction", "mean_abs_circular_step"):
            physical[metric] = dict(
                truth=metrics([[r["truth_physics"][metric] for r in rs] for rs in groups.values()]),
                mean={layout: {method: metrics([[np.mean([p[metric] for p in r["physics"][layout][method]], axis=0)
                                                 for r in rs] for rs in groups.values()])
                               for method in METHODS} for layout in LAYOUTS})
        tracks[role] = dict(
            windows=len(role_rows), clusters=len(groups), events=sum(r["onset"] is not None for r in role_rows),
            means={layout: {col: float(v.mean()) for col, v in result.items()} for layout, result in values.items()},
            by_seed={layout: {method: np.mean([np.mean([r["scores"][layout][method] for r in rs], axis=0)
                                             for rs in groups.values()], axis=0).tolist() for method in METHODS}
                     for layout in LAYOUTS},
            archived={k: float(np.mean([np.mean([r["archived"][k] for r in rs]) for rs in groups.values()]))
                      for k in ARCHIVED},
            paired_layouts=pairs, physical=physical,
            paired_vs_shared={layout: {method: contrast(values[layout][method] - values[layout]["shared"])
                                       for method in ("specialized", "ar_var")} for layout in LAYOUTS},
        )
    coverage._write(DEST / "summary.json", dict(
        tracks=tracks, config_sha256=digest(CONFIG), fit_sha256=digest(FIT), forecasts_sha256=digest(FORECASTS),
        scores_sha256=digest(SCORES), windows=len(rows), failures=0, coverage=1.,
        cost=dict(forecast_worker_seconds=bundle["method_worker_seconds"],
                  forecast_total_worker_seconds=bundle["total_worker_seconds"],
                  forecast_wall_seconds=bundle["wall_seconds"], score_wall_seconds=perf_counter() - start),
    ))
    print({track: values["means"] for track, values in tracks.items()}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "evaluate"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    try:
        if args.stage in ("fit", "forecast"):
            {"fit": train, "forecast": forecast}[args.stage](args.workers)
        else:
            {"freeze": freeze, "evaluate": evaluate}[args.stage]()
    except Exception:
        path = DEST / f"{args.stage}.failure.json"
        if not path.exists():
            coverage._write(path, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
