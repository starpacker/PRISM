"""Freeze, fit and replay task-independent phase-conditioned T03 dynamics."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.proposed_t03_rollout import bridge_angles
from prism.v2.query_projector import _operand_supports
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3 import angular_phase as phase
from prism.v3 import t03_critics as score
from scripts import v2_benchmark_atlas_rotamer as angular
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as parent
from scripts import v2_train_region_proposer as base
from scripts import v3_score_t03_critics as matrix
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = matrix.DEST.with_name("atlas_v3_t03_angular_phase_v1")
CONFIG = DEST / "config.json"
FIT = DEST / "fit.json"
MODEL = DEST / "model.joblib"
FORECASTS = DEST / "forecasts.json.gz"
SEAL = DEST / "seal.json"
REPORT = DEST / "summary.json"
SCORES = DEST / "scores.json.gz"
MODES = ("phase_single", "phase_mixture")
AMINO_ACIDS = tuple("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
LEAD_BANDS = {"all": slice(0, 49), "early": slice(0, 10), "late": slice(30, 49)}


def freeze():
    frozen, _, _ = matrix.registered()
    paths = [
        Path(__file__), Path(phase.__file__), Path(matrix.__file__), Path(score.__file__),
        matrix.CONFIG, matrix.FORECASTS, matrix.DEST / "seal.json", parent.DEST / "forecasts.json.gz",
        parent.DEST / "fit.json", parent.DEST / "config.json", parent.REFERENCE / "config.json",
    ]
    coverage._write(CONFIG, dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        snapshots={str(p.resolve().relative_to(Path.cwd())): matrix.digest(p) for p in paths},
        r1_clusters=frozen["r1_clusters"], development_sources=111, eligible_windows=2961,
        history_frames=3, observed_frames=21, horizon_frames=50, stride_ns=.1,
        draws=frozen["draws"], seeds=frozen["seeds"], layouts=frozen["layouts"],
        variants=MODES, fit_base="Native chi1 queries plus two evenly spaced additional chi1 and two backbone torsions from each R1 protein.",
        activity_split_percentile=.60, transition_hop=1,
        input="Only frozen H3 retained angles and the mapped site's static PDB descriptors. No task identifier, initial target core, task times, or observed future in the transition. The mixture additionally samples one persistent binary state per path.",
        mixture="The R1 activity label counts core/gap region changes in each disjoint 50-step coordinate block. A low/high assignment uses an R1 family-conditional quantile. Predict that physical latent state from the block's preceding H3 and static descriptors. Transition fits predict the next physical region per step. Angular emissions condition on the drawn region and current bin.",
        non_torsion="Reuse sealed specialist CDFs and path summaries for non-torsion cells. Compare on the full matched matrix and report affected or unaffected cells.",
        score="Original 49-lead onset CDF Brier is primary. Extra diagnostics cover 0.1–1.0 and 3.1–4.9 ns, terminal calibration and core change. All three development tracks are kept separate.",
        criteria=dict(material_brier=.01, core_change_abs_error_ceiling=.015,
                      rank_reversal_max=.10, bootstrap_draws=5000, bootstrap_seed=20261128),
        reference_sha256=frozen["reference_sha256"],
    ))


def registered():
    config = base.read(CONFIG)
    if any(matrix.digest(Path(path)) != digest for path, digest in config["snapshots"].items()):
        raise ValueError("changed frozen source")
    _, roster, sites = matrix.registered()
    return config, roster, sites


def node_context(node, reference, value):
    """One static physical description keyed by the actual atom support."""
    support = tuple(tuple(group) for group in _operand_supports(node, reference))
    atoms = tuple(group[0] for group in support)
    if len(atoms) != 4 or any(len(group) != 1 for group in support):
        raise ValueError("a phase transition requires a four-atom torsion")
    residue = reference.residue_index[atoms[2]]
    name = reference.residue_name[atoms[2]]
    backbone = int(len(set(reference.residue_index[list(atoms)])) != 1)
    xyz = reference.xyz_nm[0]
    distances = np.linalg.norm(xyz - xyz[atoms[2]], axis=-1)
    external_heavy = (reference.residue_index != residue) & ~np.isin(reference.element, ("H", "D"))
    packing = [np.log1p(np.sum((distances < cutoff) & external_heavy)) for cutoff in (.4, .6, .8, 1.)]
    aa = np.asarray(AMINO_ACIDS) == name
    return atoms, backbone, np.r_[np.sin(value), np.cos(value), packing, aa, not aa.any()]


def train_case(case):
    started = perf_counter()
    if (case["track"], case["replica"]) != ("train", 1):
        raise ValueError("phase fit requires R1")
    root = deploy.source_root()
    replica, stride = base.kernel.geometry(root, case)
    full = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    reference = matrix.static_structure(case)
    candidate = expanded_bank(reference, limit=16)
    target = [q.observable for q in matrix.tasks(angular.native_queries(root, case))]
    selection = {node_context(node, reference, float(execute(node, reference)[0]))[0]: node for node in target}
    trace = []
    for name in ("sidechain_chi1", "backbone_phi"):
        candidates = [c for c in candidate if c.name == name and
                      node_context(c.node, reference, c.reference_value)[0] not in selection]
        for i in sorted(set(np.rint(np.linspace(0, len(candidates) - 1, min(len(candidates), 2))).astype(int))):
            item = candidates[i]
            selection[node_context(item.node, reference, item.reference_value)[0]] = item.node
    for node in selection.values():
        ref_value = float(execute(node, reference)[0])
        atoms, family, descriptors = node_context(node, reference, ref_value)
        physical = execute(node, full)
        origins = list(coverage.window_origins(len(physical), 21, score.HORIZON))
        blocks = np.stack([physical[i - 2:i + score.HORIZON + 1] for i in origins])
        trace.append((family, descriptors, blocks, atoms))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("R1 source changed during fit")
    return case["cluster"], trace, perf_counter() - started


def train(workers):
    if MODEL.exists() or FIT.exists():
        raise FileExistsError(MODEL)
    cfg, roster, _ = registered()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(train_case, roster["train"]))
    if {c[0] for c in cases} != set(cfg["r1_clusters"]):
        raise ValueError("wrong physical training clusters")
    traces = [trace for _, found, _ in cases for trace in found]
    blocks = np.concatenate([row[2] for row in traces])
    families = np.concatenate([np.full(len(row[2]), row[0], dtype=int) for row in traces])
    static = np.concatenate([np.repeat(row[1][None], len(row[2]), axis=0) for row in traces])
    counts = phase.block_labels(blocks[:, 2:])
    thresholds = np.array([np.quantile(counts[families == family], cfg["activity_split_percentile"])
                           for family in range(len(phase.FAMILIES))])
    modes = (counts > thresholds[families]).astype(int)
    window_features = phase.phase_features(blocks[:, :3], static, families)
    history = np.lib.stride_tricks.sliding_window_view(blocks, score.HISTORY, axis=1)[:, :-1]
    fit_hop = cfg["transition_hop"]
    history = history[:, ::fit_hop].reshape(-1, score.HISTORY)
    following = blocks[:, score.HISTORY::fit_hop].ravel()
    nsteps = len(following) // len(blocks)
    expanded_family = np.repeat(families, nsteps)
    expanded_mode = np.repeat(modes, nsteps)
    inputs = phase.phase_features(history, np.repeat(static, nsteps, axis=0), expanded_family)
    labels = phase.physical_states(following)
    emission = phase.train_emissions(expanded_family, history[:, -1], following)
    stage = perf_counter()
    with threadpool_limits(limits=min(6, workers)):
        mixture = phase.fit_mixture(window_features, modes)
        mixture_time = perf_counter() - stage
        stage = perf_counter()
        transition = phase.fit_transition(inputs, labels)
        single_time = perf_counter() - stage
        stage = perf_counter()
        conditional = phase.fit_transition(np.column_stack((inputs, expanded_mode)), labels)
        conditional_time = perf_counter() - stage
    with MODEL.open("xb") as stream:
        joblib.dump(dict(mixture=mixture, phase_mixture=conditional, phase_single=transition, emission=emission), stream,
                    compress=3)
    coverage._write(FIT, dict(
        config_sha256=matrix.digest(CONFIG), model_sha256=matrix.digest(MODEL),
        clustered_sites={cluster: [dict(operator_family=phase.FAMILIES[row[0]], atoms=row[3], blocks=len(row[2]))
                                    for row in traced] for cluster, traced, _ in cases},
        fit_seconds=dict(mode=mixture_time, single=single_time, conditional=conditional_time),
        wall_seconds=perf_counter() - start, extraction_worker_seconds=sum(c[-1] for c in cases),
        training_blocks=len(blocks), training_transitions=len(labels),
        summaries={name: dict(sites=sum(t[0] == i for t in traces),
                              blocks=int(np.sum(families == i)), high=int(np.sum(modes[families == i])),
                              threshold=float(thresholds[i]),
                              per_step_state_counts=np.bincount(labels[expanded_family == i], minlength=4).tolist())
                   for i, name in enumerate(phase.FAMILIES)},
    ))
    print(f"fitted {len(blocks)} R1 blocks and {len(labels)} transitions in {perf_counter() - start:.2f} seconds", flush=True)


_MODEL = _BRIDGES = _LIMIT = None


def install_forecast():
    global _MODEL, _BRIDGES, _LIMIT
    state = base.read(FIT)
    if state["config_sha256"] != matrix.digest(CONFIG) or state["model_sha256"] != matrix.digest(MODEL):
        raise ValueError("wrong phase model")
    _MODEL = joblib.load(MODEL)
    _BRIDGES = base.read(parent.DEST / "fit.json")["readouts"]
    _LIMIT = parent.policies()[0][0].anchor_limit


def phase_draws(identity, seed, draws, steps):
    """Physical innovations match across layouts and tasks at the same time."""
    key = ":".join(str(i) for i in (*identity, seed, "physical-phase"))
    rng = np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8], "big"))
    return rng.random((draws, steps, 3)), rng.random(draws)


def forecast_case(arguments):
    started = perf_counter()
    case, sites, sealed_rows, old_by_key, cfg = arguments
    if case["track"] not in matrix.TRACKS:
        raise ValueError("wrong phase forecast track")
    reference = matrix.static_structure(case)
    task = {q.id: q for q in matrix.tasks(sites)}
    bank = {matrix.program_id(c.node): (c.node, c.reference_value)
            for c in expanded_bank(reference, limit=_LIMIT)}
    bank.update({matrix.program_id(q.observable): (q.observable, float(execute(q.observable, reference)[0]))
                 for q in task.values()})
    context = {key: node_context(node, reference, value) for key, (node, value) in bank.items()
               if node.op == "torsion"}
    layouts, output, pending = cfg["layouts"], [], []
    for row in sealed_rows:
        previous = old_by_key[parent.key(row)]
        q = task[row["query"]]
        target_ref = bank[matrix.program_id(q.observable)][1]
        results = {}
        output.append(dict(**{k: row[k] for k in matrix.IDENTITY}, initial_basin=row["initial_basin"], layouts=results))
        for layout in layouts:
            info = row["arms"][layout]
            if info["operator"] == "torsion":
                atoms, family, static = context[info["program_sha256"]]
                results[layout] = dict(family=phase.FAMILIES[family], support=atoms, methods={method: [] for method in MODES})
                pending.append((row, info, q, target_ref, results[layout], family, static))
            else:
                archived = previous["layouts"][layout]["methods"]["specialized"]
                results[layout] = dict(family=None, methods={method: archived for method in MODES})
    if not pending:
        return output, dict(), 0, perf_counter() - started
    observed = np.array([r[1]["retained"] for r in pending])
    descriptors = np.array([r[-1] for r in pending])
    family = np.array([r[-2] for r in pending])
    samples, steps = cfg["draws"], cfg["horizon_frames"]
    timings = dict.fromkeys(MODES, 0.)
    matched = 0
    for seed in cfg["seeds"]:
        draws, mode_uniform = zip(*(phase_draws((row["system"], row["replica"], row["origin"]), seed, samples, steps)
                                    for row, *_ in pending), strict=True)
        draws = np.asarray(draws)
        mode_uniform = np.asarray(mode_uniform)
        for method in MODES:
            start = perf_counter()
            paths = phase.sample_paths(_MODEL[method], _MODEL["emission"], observed, descriptors, family, draws,
                                       mixture=_MODEL["mixture"] if method == "phase_mixture" else None,
                                       mode_uniform=mode_uniform)
            physical_hashes = {}
            for path, (row, info, q, target_ref, result, _, _) in zip(paths, pending, strict=True):
                physical = sha256(path.tobytes()).hexdigest()
                same = (row["origin"], tuple(result["support"]))
                if same in physical_hashes:
                    if physical_hashes[same] != physical:
                        raise ValueError("same physical site and history yielded task-dependent stochastic paths")
                    matched += 1
                physical_hashes[same] = physical
                if info["direct"]:
                    angle = path
                else:
                    _, uniforms = parent.seeded_uniforms(case, q, row["origin"], seed, (samples, steps))
                    bridge = _BRIDGES["torsion"]
                    offsets = (uniforms * len(bridge["residual"])).astype(int)
                    coordinate_ref = bank[info["program_sha256"]][1]
                    angle = bridge_angles("torsion", path, coordinate_ref, target_ref, bridge, offsets)
                result["methods"][method].append(dict(
                    cdf=score.forecast_cdf(angle, row["initial_basin"]).tolist(), physical=score.path_summary(angle),
                    path_sha256=sha256(angle.tobytes()).hexdigest(), coordinate_sha256=physical,
                    coordinate_step=score.path_summary(path)["mean_abs_circular_step"],
                ))
            timings[method] += perf_counter() - start
    return output, timings, matched, perf_counter() - started


def forecast(workers):
    if FORECASTS.exists() or SEAL.exists():
        raise FileExistsError(FORECASTS)
    cfg, roster, sites = registered()
    prefixes = read_gzip(parent.DEST / "forecasts.json.gz")
    old = read_gzip(matrix.FORECASTS)
    if base.read(matrix.DEST / "seal.json")["forecasts_sha256"] != matrix.digest(matrix.FORECASTS):
        raise ValueError("wrong archived locked matrix")
    prior = {parent.key(row): row for row in old["rows"]}
    group = defaultdict(list)
    for row in prefixes["rows"]:
        group[row["system"], row["replica"]].append(row)
    jobs = []
    for case in roster["development"]:
        key = (case["system"], case["replica"])
        rows = group.pop(key)
        jobs.append((case, sites[key], rows, {parent.key(row): prior[parent.key(row)] for row in rows}, cfg))
    if group:
        raise ValueError("unexpected development trajectories in sealed inputs")
    del old, prior, prefixes
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install_forecast) as pool:
        results = list(pool.map(forecast_case, jobs))
    rows = [row for found, _, _, _ in results for row in found]
    if len(rows) != cfg["eligible_windows"] or len({parent.key(row) for row in rows}) != len(rows):
        raise ValueError("phase forecast misses registered eligible windows")
    timing = {method: sum(case[1].get(method, 0.) for case in results) for method in MODES}
    writez(FORECASTS, dict(
        config_sha256=matrix.digest(CONFIG), fit_sha256=matrix.digest(FIT),
        model_sha256=matrix.digest(MODEL), rows=rows, forecast_method_worker_seconds=timing,
        forecast_worker_seconds=sum(case[3] for case in results), forecast_seconds=perf_counter() - start,
        same_support_task_path_checks=sum(case[2] for case in results),
    ))
    coverage._write(SEAL, dict(
        config_sha256=matrix.digest(CONFIG), fit_sha256=matrix.digest(FIT), model_sha256=matrix.digest(MODEL),
        forecasts_sha256=matrix.digest(FORECASTS), windows=len(rows),
    ))
    print("sealed", len(rows), matrix.digest(FORECASTS), flush=True)


def score_band_cdf(samples, onset):
    cdf = np.asarray([x["cdf"] for x in samples])
    full = score.scored_cdf(cdf, onset)
    label = np.arange(1, 50) >= (onset if onset is not None else 50)
    square = (cdf - label) ** 2
    return dict(all=full.tolist(), early=square[:, LEAD_BANDS["early"]].mean(axis=1).tolist(),
                late=square[:, LEAD_BANDS["late"]].mean(axis=1).tolist(),
                prob05=cdf[:, 4].tolist(), prob49=cdf[:, 48].tolist(),
                core=[x["physical"]["core_transition_fraction"] for x in samples],
                step=[x["physical"]["mean_abs_circular_step"] for x in samples])


def summarize(rows, cfg):
    by_track = defaultdict(list)
    for row in rows:
        by_track[row["track"]].append(row)
    report = {}
    methods = (*matrix.METHODS, *MODES)
    layouts = cfg["layouts"]
    keys = ("all", "early", "late", "prob05", "prob49", "core", "step")
    threshold = cfg["criteria"]["material_brier"]
    for track, group in by_track.items():
        clusters = defaultdict(list)
        for row in group:
            clusters[row["cluster"]].append(row)
        grouped = list(clusters.values())
        draws = np.random.default_rng(cfg["criteria"]["bootstrap_seed"]).integers(
            len(grouped), size=(cfg["criteria"]["bootstrap_draws"], len(grouped)))

        def paired(delta):
            return dict(diff=float(delta.mean()),
                        ci95=np.quantile(delta[draws].mean(axis=-1), [.025, .975]).tolist())

        def aggregate(extract):
            return np.asarray([np.mean([extract(row) for row in cluster], axis=0) for cluster in grouped])

        seeds = {layout: {method: {key: aggregate(lambda r: r["layouts"][layout][method][key])
                                  for key in keys} for method in methods} for layout in layouts}
        stats = {layout: {method: {key: float(np.mean(v)) for key, v in measure.items()}
                          for method, measure in cells.items()} for layout, cells in seeds.items()}
        truth = {key: aggregate(lambda r: r["truth"][key]) for key in ("prob05", "prob49", "core", "step", "var21")}
        comparisons = {layout: {f"{method} minus {reference}": {
            key: paired(cells[method][key].mean(axis=-1) - cells[reference][key].mean(axis=-1))
            for key in (*LEAD_BANDS.keys(), "core", "step")
        } for method in MODES for reference in matrix.METHODS} for layout, cells in seeds.items()}
        rank = {}
        for challenger in ("component_swapped", "component_indirect"):
            effect = {m: seeds["direct_chi1"][m]["all"].mean(axis=-1) - seeds[challenger][m]["all"].mean(axis=-1)
                      for m in methods}
            reversal = {}
            for new in MODES:
                reversal[new] = {}
                for old in ("shared", "ar_var", "specialized"):
                    comparable = (np.abs(effect[new]) >= threshold) & (np.abs(effect[old]) >= threshold)
                    flipped = comparable & (effect[new] * effect[old] < 0)
                    reversal[new][old] = dict(comparable=int(comparable.sum()), reversed=int(flipped.sum()))
            rank[f"direct_chi1 minus {challenger}"] = dict(effects={m: paired(e) for m, e in effect.items()},
                                                          reversals=reversal)
        report[track] = dict(
            windows=len(group), clusters=len(grouped), events=sum(r["onset"] is not None for r in group),
            phase_windows={layout: sum(r["families"][layout] is not None for r in group) for layout in layouts},
            phase_backbone_windows={layout: sum(r["families"][layout] == "backbone" for r in group) for layout in layouts},
            means=stats, observed={k: float(v.mean()) for k, v in truth.items()}, comparisons=comparisons,
            direct_by_seed={m: {k: values.mean(axis=0).tolist() for k, values in cells.items()}
                            for m, cells in seeds["direct_chi1"].items()},
            direct_vs_var21={m: paired(seeds["direct_chi1"][m]["all"].mean(axis=-1) - truth["var21"]) for m in MODES},
            ranking=rank,
        )
    return report


def evaluate():
    if SCORES.exists() or REPORT.exists():
        raise FileExistsError(SCORES)
    cfg, _, _ = registered()
    frozen = base.read(SEAL)
    for key, path in (("config", CONFIG), ("fit", FIT), ("model", MODEL), ("forecasts", FORECASTS)):
        if frozen[f"{key}_sha256"] != matrix.digest(path):
            raise ValueError("new and independently sealed predictions are required before scoring")
    forecasts = read_gzip(FORECASTS)
    archived = {parent.key(row): row for row in read_gzip(matrix.FORECASTS)["rows"]}
    truth_path = parent.REFERENCE / "raw.json.gz"
    if cfg["reference_sha256"] != matrix.digest(truth_path):
        raise ValueError("wrong reference label archive")
    reference = {parent.key(row): row for row in read_gzip(truth_path)["rows"]}
    if set(reference) != set(archived) or set(reference) != {parent.key(row) for row in forecasts["rows"]}:
        raise ValueError("eligible windows differ")
    start = perf_counter()
    scored = []
    for row in forecasts["rows"]:
        identity = parent.key(row)
        truth, old = reference[identity], archived[identity]
        if any(row[k] != truth[k] or row[k] != old[k] for k in (*matrix.IDENTITY, "initial_basin")):
            raise ValueError("frozen cohort keys and observed basin must match")
        onset = truth["event_lead"]
        physical = score.path_summary(np.asarray(truth["future_rad"])[None])
        layouts = {}
        for layout, new in row["layouts"].items():
            same = old["layouts"][layout]["methods"]
            layouts[layout] = {m: score_band_cdf(p, onset) for m, p in (same | new["methods"]).items()}
        scored.append(dict(
            **{k: row[k] for k in matrix.IDENTITY}, onset=onset, layouts=layouts,
            truth=dict(prob05=int(onset is not None and onset <= 5), prob49=int(onset is not None),
                       core=physical["core_transition_fraction"], step=physical["mean_abs_circular_step"],
                       var21=truth["scores"]["var21"]["onset_brier"]),
            families={layout: result["family"] for layout, result in row["layouts"].items()},
        ))
    report = summarize(scored, cfg)
    writez(SCORES, scored)
    cost = {k: forecasts[k] for k in ("forecast_method_worker_seconds", "forecast_worker_seconds",
                                      "forecast_seconds", "same_support_task_path_checks")}
    coverage._write(REPORT, dict(
        config_sha256=matrix.digest(CONFIG), forecasts_sha256=matrix.digest(FORECASTS),
        scores_sha256=matrix.digest(SCORES), tracks=report, failures=0, coverage=1.,
        score_seconds=perf_counter() - start, **cost,
    ))
    for track, values in report.items():
        print(track, values["means"]["direct_chi1"], values["observed"], flush=True)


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
