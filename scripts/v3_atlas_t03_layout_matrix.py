"""Fit and score an equal-storage T03 layout × physical-kernel matrix."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.labels import circular_initial_core, label_future
from prism.v2.operators import atom, distance, execute
from prism.v2.relational_dynamics import generate_paths
from prism.v3 import t03_critics as metrics, t03_layout_matrix as kernel
from prism.v3.conditional_aux_event_probe import event_features
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts import v3_score_factorized_auxiliary as pointer
from scripts import v3_score_t03_coupled_phase as audit
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_t03_layout_matrix_v1")
CONFIG, FIT, PREFIX, PRED, SEAL, RAW, SUMMARY = (
    DEST / f for f in ("config.json", "fit.json.gz", "prefix.json.gz", "forecasts.json.gz",
                       "seal.json", "scores.json.gz", "summary.json")
)
LAYOUTS = ("time", "manual", "matched_region", "finite", "learned")
ENGINES = ("representation", "var", "core", "shared")
KEYS = ("system", "cluster", "track", "replica")
digest = parent.base.file_hash
read = parent.base.read
write = parent.coverage._write
FIT_CACHE = None


def freeze():
    original, cohort = parent.registered()
    pointer.experiment.registered()
    train = {r["cluster"] for r in cohort["train"]}
    unseen = {r["cluster"] for r in cohort["development"] if r["track"] == "validation_protein"}
    train_rows, dev_rows = cohort["train"], cohort["development"]
    if (len(train) != 120 or len(train_rows) != 120 or len(dev_rows) != 111 or train & unseen
            or len({r["xtc"] for r in (*train_rows, *dev_rows)}) != 231):
        raise ValueError("unexpected canonical training or development partition")
    sources = (Path(__file__).resolve().relative_to(Path.cwd()), Path(kernel.__file__),
        Path(parent.__file__), Path(pointer.__file__), Path(metrics.__file__),
        Path("data/splits/global_canonical.json"), parent.CONFIG, parent.SITE_REGISTRY,
        pointer.experiment.CONFIG, pointer.experiment.MODEL,
        parent.DEST / "fit.json", parent.DEST / "dynamics.json", audit.phase_run.CONFIG)
    write(CONFIG, dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p): digest(p) for p in sources},
        cohorts={name: [{k: r[k] for k in (*KEYS, "xtc_stat")} for r in cohort[name]]
                 for name in ("train", "development")},
        outcomes_sha256=original["labels_sha256"], arms=LAYOUTS, engines=ENGINES,
        seeds=original["seeds"], draws=original["draws"], horizon=50, observed=21, stride_ns=.1,
        bootstrap_seed=20261228, bootstrap_draws=5000, tolerance_nm=.05, minimum_brier=.01,
        fit_hop=3, expected_windows=2961,
        primary_comparisons=[[layout, "time"] for layout in ("manual", "finite", "learned")]
            + [["manual", "matched_region"], ["learned", "finite"]],
        purpose="Development-only Stage 01 diagnostic; independent evaluation on the existing native risk sets.",
        slots="Four persistent float64 slots in every free kernel. H4 versus three target lags and one current "
              "auxiliary. Same declared initial basin only in the probe/readout, excluded from physical kernels.",
        candidates="Manual nearest same-chain C-alpha separated by at least four sequence indices, alternative "
              "to the same anchor with smallest PDB distance difference <= 0.05 nm, R1 finite typed-region "
              "rule, frozen factorized pointer. Missing physical support falls back to H4 and remains in denominator.",
        fit="For both new physical kernels pool unique mapping programs per R1 query/window by operator layout. "
            "Fit from physical steps only. The shared set kernel is the previously fitted R1 snapshot.",
        statistics="Mean seed and window loss per cluster, equal cluster weights. 95% bootstrap diagnostic "
                   "intervals, with unchanged 0.01 material difference. Track-wise, no cross-track pooling.",
        data_overlap="R1 training clusters disjoint from unseen development. R2 and R3 reuse protein identity "
                     "but have distinct trajectories. Development previously exposed; confirmation excluded."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(path)) != value for path, value in cfg["sources"].items()):
        raise ValueError("frozen T03 matrix source changed")
    original, cohort = parent.registered()
    for name, cases in cfg["cohorts"].items():
        if cases != [{k: r[k] for k in (*KEYS, "xtc_stat")} for r in cohort[name]]:
            raise ValueError(f"changed frozen {name} roster")
    return cfg, original, cohort


def pack_case(argument):
    case, sites, cfg, training = argument
    tick = perf_counter()
    root = parent.deploy.source_root()
    replica, stride = parent.base.kernel.geometry(root, case)
    frames = (replica.n_frames - 1) // stride + 1
    observed, horizon = cfg["observed"], cfg["horizon"]
    origins = list(parent.coverage.window_origins(frames, observed, horizon))
    full = np.arange(frames)
    indices = full if training else np.unique(np.concatenate([full[o-observed+1:o+1] for o in origins]))
    native = atlas.build_structure(replica, indices * stride)
    reference = replace(native, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = [("T03", parent.parse_task(parent.base.rotamer_dsl(site))) for site in sites]
    if any((t.horizon_frames, t.protocol.history_frames, t.protocol.stride_ns)
           != (horizon, observed, cfg["stride_ns"]) for _, t in tasks):
        raise ValueError("original T03 physical clock changed")
    candidates, kinds, values, refs, targets = parent.physical_tables(reference, native, tasks)
    context = parent.static_context(reference, tasks, candidates, kinds)
    manual = [manual_support(reference, native, site, cfg["tolerance_nm"]) for site in sites]
    finite = [parent.rule_choices(kinds, ctx[1], ctx[2], parent.CFG["near_nm"])[1][parent.FINITE["T03"]]
              for ctx in context]
    rows, dynamics, probes = [], [], []
    for origin in origins:
        take = np.searchsorted(indices, full[origin-observed+1:origin+1])
        if not np.array_equal(indices[take], full[origin-observed+1:origin+1]):
            raise ValueError("input is not the exact authorized prefix")
        candidate_prefix = values[:, take]
        for i, ((_, task), (target, target_ref), ctx) in enumerate(zip(tasks, targets, context, strict=True)):
            history = target[take]
            basin = circular_initial_core(task, history)
            if basin is None:
                continue
            data, eligible = parent.features(task, history, candidate_prefix, kinds, refs, ctx)
            offered = pointer.factor.propose_regions(data["attention"], kinds, eligible, pointer.REGION["attention"])
            _, winner, _ = pointer.factor.select_operator(data["attention"], offered, pointer.TYPE["attention"])
            options = dict(time=None, **manual[i])
            for arm, index in (("finite", finite[i]), ("learned", winner.candidate)):
                options[arm] = (candidates[index].node, float(refs[index]), values[index])
            if training:
                truth = label_future(task, target, origin)
                onset = truth.event_frame - origin if truth.event else horizon
                steps = np.arange(origin, origin + horizon, cfg["fit_hop"])
            record = dict(**{k: case[k] for k in KEYS}, query=task.id, origin=origin,
                          initial_basin=basin, task_sha256=task.hash, arms={})
            used = set()
            for arm, selected in options.items():
                if selected is None:
                    auxiliary, anchor, trace = None, 0., None
                    slots = history[-4:]
                else:
                    auxiliary, anchor, trace = selected
                    slots = np.r_[trace[take[-1]], history[-3:]]
                nodes = [task.observable] if auxiliary is None else [task.observable, auxiliary]
                encoded = json.dumps([repr(node) for node in nodes], separators=(",", ":")).encode()
                mapping = sha256(encoded).hexdigest()
                kind = None if auxiliary is None else auxiliary.op
                anchors = [target_ref, anchor]
                if training:
                    probes.append((arm, repr_features(kind, slots, anchors, basin), onset))
                    if mapping not in used:
                        sample = target[steps[:, None] + np.arange(-3, 1)]
                        following = target[steps + 1, None]
                        if kind is not None:
                            sample[:, 0] = trace[steps]
                            following = np.column_stack((following, trace[steps + 1]))
                        dynamics.append((kind, sample, anchors, following))
                        used.add(mapping)
                else:
                    record["arms"][arm] = dict(kind=kind, retained=slots.tolist(), anchors=anchors,
                        mapping_sha256=mapping, text_bytes=len(encoded), retained_bytes=slots.nbytes,
                        atoms=[parent.atom_snapshot(node, reference) for node in nodes],
                        fallback=selected is None and arm != "time")
            if not training:
                rows.append(record)
    if parent.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("native trajectory identity changed")
    return rows, dynamics, probes, perf_counter() - tick


def manual_support(reference, native, site, tolerance):
    site_index = np.asarray(site["atom_indices"])
    chain = reference.chain_id[site_index[0]]
    ca = np.flatnonzero((reference.chain_id == chain) & (reference.atom_name == "CA"))
    matches = np.flatnonzero(reference.residue_index[ca] == site["residue"])
    if len(matches) != 1:
        raise ValueError("ambiguous T03 C-alpha address")
    target = int(matches[0])
    indices = kernel.packing_partners(reference.xyz_nm[0, ca], target, tolerance)

    def address(position):
        return atom(chain=str(chain), resseq=int(reference.residue_index[ca[position]]), name="CA")

    def binding(position):
        if position is None:
            return None
        node = distance(address(target), address(position), quantize=-1)
        return node, float(execute(node, reference)[0]), execute(node, native)

    return dict(zip(("manual", "matched_region"), map(binding, indices), strict=True))


def repr_features(kind, slots, anchors, basin):
    types = ("torsion",) if kind is None else ("torsion", kind)
    retained = (slots,) if kind is None else (slots[-3:], slots[:1])
    return np.r_[event_features(types, retained, basin), np.sin(anchors[0]), np.cos(anchors[0])]


def collect(cfg, original, cohort, workers, *, training):
    root = parent.deploy.source_root()
    registry = {(r["system"], r["replica"]): r["queries"]
                for r in read(parent.SITE_REGISTRY)["cases"]}
    cases = cohort["train" if training else "development"]
    sites = [parent.base.rotamer.native_queries(root, c) if training
             else registry[c["system"], c["replica"]] for c in cases]
    jobs = ((case, queries, cfg, training) for case, queries in zip(cases, sites, strict=True))
    with ProcessPoolExecutor(max_workers=workers, initializer=pointer.install, initargs=(original,)) as pool:
        return list(pool.map(pack_case, jobs))


def fit(workers):
    cfg, original, cohort = registered()
    start = perf_counter()
    sources = collect(cfg, original, cohort, workers, training=True)
    transitions, labels = defaultdict(list), defaultdict(list)
    for case, (_, steps, probes, _) in zip(cohort["train"], sources, strict=True):
        for kind, state, anchors, following in steps:
            transitions[kind].append((state, np.broadcast_to(anchors, (len(state), 2)), following))
        for arm, x, onset in probes:
            labels[arm].append((x, onset))
        if not steps or not probes:
            raise ValueError(f"empty R1 source {case['system']}")
    models, counts, heads = {}, {}, {}
    for kind, records in transitions.items():
        state, anchors, following = [np.concatenate(v) for v in zip(*records, strict=True)]
        identifier = kind or "time"
        models[identifier] = kernel.fit(kind, state, anchors, following)
        counts[identifier] = len(following)
    for arm, records in labels.items():
        x, onset = zip(*records, strict=True)
        heads[arm] = metrics.fit_probe(np.asarray(x), onset)
    writez(FIT, dict(config_sha256=digest(CONFIG), models=models, representation=heads, transitions=counts,
        training_clusters=len(sources), label_counts={k: len(v) for k, v in labels.items()},
        wall_seconds=perf_counter()-start, source_worker_seconds=sum(p[-1] for p in sources)))
    print("R1 fit", counts, "representation windows per arm", {k: len(v) for k,v in labels.items()}, flush=True)


def extraction(workers):
    cfg, original, cohort = registered()
    start = perf_counter()
    parts = collect(cfg, original, cohort, workers, training=False)
    rows = [row for part, _, _, _ in parts for row in part]
    count = Counter(r["track"] for r in rows)
    if len(rows) != cfg["expected_windows"] or len({parent.key(r) for r in rows}) != len(rows):
        raise ValueError("independent T03 register incomplete")
    fallbacks = Counter((row["track"], arm) for row in rows for arm in LAYOUTS if row["arms"][arm]["fallback"])
    writez(PREFIX, dict(config_sha256=digest(CONFIG), rows=rows, counts=dict(count),
        fallbacks=[[*identity, n] for identity, n in sorted(fallbacks.items())],
        wall_seconds=perf_counter()-start, source_worker_seconds=sum(p[-1] for p in parts)))
    print("permitted prefixes", count, "fallbacks", fallbacks, flush=True)


def install_generation():
    global FIT_CACHE
    FIT_CACHE = read_gzip(FIT), parent.load_model(parent.DEST / "dynamics.json")


def generate_case(arguments):
    rows, cfg = arguments
    models, shared = FIT_CACHE
    records = [{k: v for k,v in row.items() if k != "arms"} | {"arms": {}} for row in rows]
    by_layout = defaultdict(list)
    for i, row in enumerate(rows):
        for arm, a in row["arms"].items():
            slots = np.asarray(a["retained"], dtype=float)
            if slots.nbytes != 32 or a["retained_bytes"] != 32 or not np.array_equal(
                    slots[-3:], row["arms"]["time"]["retained"][-3:]):
                raise ValueError("unmatched state size or target history")
            key = (arm, a["kind"])
            by_layout[key].append((i, a))
    costs = Counter()
    for (arm, kind), cases in by_layout.items():
        state = np.array([a["retained"] for _,a in cases])
        anchors = np.array([a["anchors"] for _,a in cases])
        basins = [rows[i]["initial_basin"] for i, _ in cases]
        start = perf_counter()
        heads = models["representation"]
        feature = [repr_features(kind, x, anchor, basin)
                   for x, anchor, basin in zip(state, anchors, basins, strict=True)]
        rep_arm = "time" if kind is None else arm
        rep = metrics.predict_probe(heads[rep_arm], feature)
        for (i,a), cdf in zip(cases, rep, strict=True):
            records[i]["arms"][arm] = dict(mapping_sha256=a["mapping_sha256"], fallback=a["fallback"],
                representation=dict(cdf=[cdf.tolist()]), var=dict(cdf=[], hashes=[], physical=[]),
                core=dict(cdf=[], hashes=[], physical=[]), shared=dict(cdf=[], hashes=[], physical=[]))
        costs["representation"] += perf_counter() - start
        types = ("torsion",) if kind is None else ("torsion", kind)
        retained = (state,) if kind is None else (state[:, -3:], state[:, :1])
        for seed in cfg["seeds"]:
            noise = np.stack([np.random.default_rng(parent.seed_for(*parent.key(rows[i]), seed, "layout-matrix"))
                             .standard_normal((cfg["draws"], cfg["horizon"], 4)) for i,_ in cases])
            for name in ENGINES[1:]:
                start = perf_counter()
                if name == "shared":
                    paths = generate_paths(shared, types, retained, tuple(anchors.T[:len(types)]),
                                           innovations=noise[..., :len(types)])
                else:
                    paths = kernel.generate(name, models["models"][kind or "time"], kind, state, anchors, noise)
                for (i,_), generated, basin in zip(cases, paths, basins, strict=True):
                    cell = records[i]["arms"][arm][name]
                    target = generated[..., 0]
                    cell["cdf"].append(metrics.forecast_cdf(target, basin).tolist())
                    cell["hashes"].append(sha256(generated.tobytes()).hexdigest())
                    cell["physical"].append(metrics.path_summary(target))
                costs[name] += perf_counter() - start
    return records, costs


def replay(cfg, prefixes, workers):
    groups = defaultdict(list)
    for row in prefixes["rows"]:
        groups[tuple(row[key] for key in KEYS)].append(row)
    with ProcessPoolExecutor(max_workers=workers, initializer=install_generation) as pool:
        return list(pool.map(generate_case, ((group, cfg) for group in groups.values())))


def forecast(workers):
    cfg, _, _ = registered()
    predecessors = (CONFIG, FIT, PREFIX)
    if not all(audit.check_committed(p) for p in predecessors):
        raise ValueError("commit registered fit and prefix before generation")
    prefixes = read_gzip(PREFIX)
    if any(doc["config_sha256"] != digest(CONFIG) for doc in (prefixes, read_gzip(FIT))):
        raise ValueError("matrix prefix or fit provenance mismatch")
    start = perf_counter()
    batches = replay(cfg, prefixes, workers)
    rows = [r for batch, _ in batches for r in batch]
    writez(PRED, dict(rows=rows, worker_seconds=dict(sum((c for _,c in batches), Counter())),
                     wall_seconds=perf_counter()-start))
    write(SEAL, dict(sha256={str(p): digest(p) for p in (*predecessors,PRED)}, windows=len(rows)))
    print("forecast seal", len(rows), digest(PRED), flush=True)


def check():
    cfg, _, _ = registered()
    for path in (CONFIG, FIT, PREFIX, PRED, SEAL):
        if not audit.check_committed(path):
            raise ValueError(f"expected committed artifact {path}")
    if any(digest(Path(p)) != value for p,value in read(SEAL)["sha256"].items()):
        raise ValueError("forecast seal mismatch")
    return cfg


def independent_scores(cfg, forecasts):
    if digest(parent.LABELS) != cfg["outcomes_sha256"]:
        raise ValueError("original independent labels changed")
    truth = {parent.key(r): r for r in read_gzip(parent.LABELS)["rows"]}
    if set(truth) != {parent.key(r) for r in forecasts} or len(truth) != len(forecasts):
        raise ValueError("native eligible denominator differs from predictions")
    output = []
    for row in forecasts:
        reference = truth[parent.key(row)]
        if (row["initial_basin"],row["cluster"]) != (reference["initial_basin"],reference["cluster"]):
            raise ValueError("independent evaluator disagrees on frozen origin")
        onset = reference["event_lead"]
        output.append(dict(**{k: row[k] for k in (*KEYS,"origin","query")},
            onset=onset, matched=not row["arms"]["matched_region"]["fallback"],
            brier={name:{arm: metrics.scored_cdf(cell[name]["cdf"], onset).tolist()
                         for arm,cell in row["arms"].items()} for name in ENGINES},
            physical={name:{arm:[float(np.mean([r[key] for r in cell[name]["physical"]]))
                      for key in ("core_transition_fraction","mean_abs_circular_step")]
                      for arm,cell in row["arms"].items()} for name in ENGINES[1:]},
            native_physical=metrics.path_summary(np.asarray(reference["future_rad"])[None])))
    return output


def summary(cfg, rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track"]].append(row)
    combined = {}
    for track, records in tracks.items():
        result = dict(windows=len(records), events=sum(r["onset"] is not None for r in records))
        ranked = {}
        for name in ENGINES:
            clusters = group_by_cluster(records)
            boot = np.random.default_rng(cfg["bootstrap_seed"]).integers(
                len(clusters), size=(cfg["bootstrap_draws"], len(clusters)))
            values = {arm: np.array([np.mean([r["brier"][name][arm] for r in group])
                                     for group in clusters]) for arm in LAYOUTS}
            comparisons = {}
            ranked[name] = np.stack([values[a]-values[b] for a,b in cfg["primary_comparisons"]])
            for (a,b), effect in zip(cfg["primary_comparisons"],ranked[name],strict=True):
                comparisons[f"{a}-{b}"] = paired(effect, boot)
            matched = group_by_cluster([r for r in records if r["matched"]])
            if matched:
                effect = np.array([np.mean([np.mean(r["brier"][name]["manual"])
                    - np.mean(r["brier"][name]["matched_region"]) for r in group]) for group in matched])
                draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(matched),
                             size=(cfg["bootstrap_draws"],len(matched)))
                comparisons["manual-matched_region/common_support"] = paired(effect, draws)
            result[name] = dict(clusters=len(clusters),
                mean={arm:float(v.mean()) for arm,v in values.items()}, differences=comparisons)
            if name != "representation":
                result[name]["physics"] = {arm:np.mean([np.mean([r["physical"][name][arm] for r in group], axis=0)
                                                         for group in clusters], axis=0).tolist() for arm in LAYOUTS}
        result["matched_windows"] = sum(r["matched"] for r in records)
        result["native_physics"] = {k: float(np.mean([np.mean([r["native_physical"][k] for r in c])
                for c in group_by_cluster(records)]))
                for k in ("core_transition_fraction","mean_abs_circular_step")}
        minimum = cfg["minimum_brier"]
        result["ranking"] = {}
        for reference in ("representation", "var"):
            for name in ("var", "core", "shared"):
                if name == reference:
                    continue
                ref, value = ranked[reference], ranked[name]
                decisive, separated = np.abs(ref) >= minimum, np.abs(value) >= minimum
                result["ranking"][f"{name}_vs_{reference}"] = dict(
                    pairs=len(ref.ravel()), reference_decisive=int(decisive.sum()),
                    both_decisive=int((decisive & separated).sum()),
                    reversed=int((decisive & separated & (ref * value < 0)).sum()))
        combined[track] = result
    return combined


def group_by_cluster(records):
    clusters = defaultdict(list)
    for row in records:
        clusters[row["cluster"]].append(row)
    return list(clusters.values())


def paired(values, boot):
    return dict(delta=float(values.mean()), ci95=np.quantile(values[boot].mean(axis=1), [.025,.975]).tolist(),
                clusters=len(values))


def score():
    cfg = check()
    start = perf_counter()
    saved = read_gzip(PRED)
    rows = independent_scores(cfg, saved["rows"])
    writez(RAW, rows)
    tracks = summary(cfg, rows)
    write(SUMMARY, dict(tracks=tracks, seal_sha256=digest(SEAL), scores_sha256=digest(RAW),
                       wall_seconds=perf_counter()-start))
    for track, result in tracks.items():
        print(track, {name: result[name]["mean"] for name in ENGINES}, flush=True)


def verify(workers):
    cfg = check()
    saved = read_gzip(PRED)
    prefixes = read_gzip(PREFIX)
    rebuilt = [row for batch, _ in replay(cfg, prefixes, workers) for row in batch]
    if rebuilt != saved["rows"]:
        raise ValueError("path and CDF replay differs")
    scores = independent_scores(cfg, rebuilt)
    if scores != read_gzip(RAW) or summary(cfg, scores) != read(SUMMARY)["tracks"]:
        raise ValueError("independent score replay differs")
    write(DEST / "audit.json", dict(windows=len(scores), layouts=len(LAYOUTS),
        physical_path_hashes=len(scores)*len(LAYOUTS)*(len(ENGINES)-1)*len(cfg["seeds"]),
        prediction_sha256=digest(PRED), score_sha256=digest(RAW)))
    print("exact physical paths, CDFs and original risk replay", len(scores), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","fit","extract","forecast","score","verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("freeze", "score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"fit":fit,"extract":extraction,"forecast":forecast,"verify":verify}[args.stage](args.workers)
