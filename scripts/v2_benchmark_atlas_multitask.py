"""Compare matched and swapped task-conditioned mappings on frozen ATLAS prefixes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas, dynamics
from prism.v2.benchmark import benchmark_case
from prism.v2.context_projector import candidate_indices, context_features, context_mapping, measure_context, propose_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_register_atlas_multitask import FAMILIES, KEYS, frozen_inputs
from scripts.v2_replay_atlas_context import restore_model, restore_ranker
from scripts.v2_replay_benchmark import task_for


GUIDED_OPERATOR = {"T02": "angle", "T04": "soft_contact"}
TRAIN_BLOCKS = 4
SWAP_ARMS = tuple(f"from_{family}" for family in FAMILIES)


@dataclass(frozen=True)
class SharedCase:
    projected: trial.Case
    windows: tuple
    bank: tuple
    fixed: int


def shared_bank(queries):
    """Build one static proposal bank, independent of which task will rank it."""
    unique = {}
    fixed = None
    for q in queries:
        typed = tuple(q.candidates[i] for i in candidate_indices(q.candidates, "typed"))
        if q.family == "T11":
            proposals = typed
        else:
            distance = next((c for c in typed if c.name == "spatial"), typed[0])
            auxiliary = next((c for c in typed if c.node.op == GUIDED_OPERATOR[q.family]), None)
            if auxiliary is None:
                auxiliary = next((c for c in typed if c.node != distance.node), None)
            proposals = (distance,) if auxiliary is None else (distance, auxiliary)
        for candidate in proposals:
            name = f"{q.task.id}/{candidate.name}"
            unique.setdefault(candidate.node, replace(candidate, name=name))
            if q.family == "T11" and candidate.name == "span_first_last":
                fixed = candidate.node
    if fixed is None:
        raise ValueError("registered full-chain span is missing")
    pool = tuple(unique.values())
    return pool, list(unique).index(fixed)


def global_query(protocol, reference, observed, registered):
    n_alpha = int(np.count_nonzero(reference.atom_name == "CA"))
    task = task_for(protocol, 0, n_alpha, 300)
    bound = project_query(task, reference)
    if (n_alpha, task.hash, bound.binding_hash) != (registered["n_ca"], registered["task_sha256"],
                                                   registered["target_binding_sha256"]):
        raise ValueError("T11 static task or binding differs from the registered protocol")
    return trial.QueryTrace(task, "T11", "gyration", bound, execute(task.observable, observed),
                            propose_context(reference, bound, expanded=True), None,
                            (), tuple(row["origin"] for row in registered["risk"]))


def prepare_case(metadata, reference, observed, local_queries, protocol, registered):
    queries = (*local_queries, global_query(protocol, reference, observed, registered))
    bank, fixed = shared_bank(queries)
    measured = measure_context(observed, bank)
    common = tuple(row for row in registered["risk"] if row["tasks"])
    queries = tuple(replace(q, candidates=bank, context=measured,
                    maps=tuple(context_mapping(q.task, q.bound, c).hash for c in bank)) for q in queries)
    return SharedCase(trial.Case(metadata, reference, queries), common, bank, fixed)


def project_case(args):
    atlas_root, case, archive, protocol, registered = args
    start = time.perf_counter()
    reference, observed = trial.load_case_geometry(atlas_root, case, archive)
    local = trial.project_registered_queries(case, archive, reference, observed, expanded_context=True)
    shared = prepare_case(case, reference, observed, local.queries, protocol, registered)
    global_trace = shared.projected.queries[-1]
    grid = protocol["window_grid"]
    values = global_trace.target
    origins = range(grid["first_end_frame"], len(values)-global_trace.task.horizon_frames, grid["spacing_frames"])
    actual = {}
    for origin in origins:
        accepted = benchmark_case(global_trace.task, values, origin)
        if accepted is not None:
            label = accepted.label
            actual[origin] = label.event_frame - origin if label.event else None
    if actual != {w["origin"]: w["event_lead"] for w in registered["risk"]}:
        raise ValueError("native T11 label does not replay the pre-fit registration")
    return shared, time.perf_counter()-start


def batches(shared):
    origins = defaultdict(list)
    for row in shared.windows:
        for task_id in row["tasks"].values():
            origins[task_id].append(row["origin"])
    for q in shared.projected.queries:
        chosen = origins.pop(q.task.id, ())
        if chosen:
            if not set(chosen) <= set(q.starts):
                raise ValueError("a selected task lacks its registered origin")
            yield replace(q, starts=tuple(chosen))
    if origins:
        raise ValueError("unbound scheduled task")


def projection_inputs(case, query, *, replay=False):
    # Independent replay cuts the native trajectory and provides exactly one prefix.
    indices = np.arange(query.task.protocol.history_frames)
    if replay:
        indices = indices[None, :]
    else:
        indices = np.asarray(query.starts)[:, None] - len(indices) + 1 + indices
    target, values = query.target[indices, None], query.context[indices]
    static, full = context_features(query.task, case.reference, query.bound, query.candidates,
                                    target, values, semantic=True)
    return target, values, static, full


def seeds_and_blocks(family, protocol, *, training=False):
    seeds = tuple(protocol["seeds"]) if family == "T11" else trial.SEEDS
    paths = protocol["rollout_samples"] if family == "T11" else trial.SAMPLES
    return seeds, TRAIN_BLOCKS if training else paths // trial.SAMPLES


def fit_streams(training, timings):
    tick = time.perf_counter()
    models, counts, diagnostics = trial.fit_dynamics([c.projected for c in training], operator_conditioned=True)
    timings["fit_dynamics_s"] += time.perf_counter()-tick
    return models, trial.dynamics_artifact(models, counts, diagnostics)


def crossfit(training, assignments, protocol, timings):
    records, rows, states = [], [], {}
    for fold in sorted(set(assignments.values())):
        fit = [c for c in training if assignments[c.projected.metadata["cluster"]] != fold]
        held = [c for c in training if assignments[c.projected.metadata["cluster"]] == fold]
        models, state = fit_streams(fit, timings)
        states[str(fold)] = dict(dynamics=state, held_clusters=sorted(c.projected.metadata["cluster"] for c in held))
        for shared in held:
            case = shared.projected
            for q in batches(shared):
                target, values, static, full = projection_inputs(case, q)
                seeds, blocks = seeds_and_blocks(q.family, protocol, training=True)
                identities, scores = trial.measure(case, q, models, target, values, timings,
                    seeds=seeds, sample_blocks=blocks, operator_conditioned=True)
                means = scores.mean(axis=-1)
                records.append((case, q, identities, static, full, means[:, :1] - means[:, 1:]))
                rows.append(dict(fold=fold, candidates=[c.name for c in shared.bank], identities=identities,
                                 candidate_scores_seeded=scores.tolist()))
        print(f"fold {fold}, {sum(len(r['identities']) for r in rows)} cumulative labelled task windows", flush=True)
    tick = time.perf_counter()
    rankers, _, scales = trial.fit_utility(records)
    families = {family: trial.fit_utility([r for r in records if r[1].family == family])[0]["learned"]
                for family in FAMILIES}
    timings["fit_rankers_s"] += time.perf_counter()-tick
    return rankers | families, scales, states, rows


def fit_var(training, timings):
    tick = time.perf_counter()
    windows = defaultdict(list)
    for case in training:
        for q in case.projected.queries:
            if q.kind == "break":
                continue
            target = controls.encode(q.family, q.target / q.encoding_scale)
            x, y = dynamics.make_windows(target, q.task.protocol.history_frames)
            windows[q.model_group].append((x[::controls.FIT_HOP], y[::controls.FIT_HOP]))
    models, states = {}, {}
    for group, pairs in windows.items():
        x, y = (np.concatenate(blocks) for blocks in zip(*pairs, strict=True))
        model = models[group] = dynamics.TokenDynamics.fit(x, y, ridge=controls.RIDGE)
        states[group] = dict(history=model.history, ridge=model.ridge, windows=len(x),
                             **{name: getattr(model, name).tolist() for name in ("mean", "scale", "coef", "noise")})
    timings["fit_var_s"] += time.perf_counter()-tick
    return models, states


def labels_for(query):
    return [label_future(query.task, query.target, origin) for origin in query.starts]


def event_truth(query, labels):
    if query.family == "T04":
        return np.asarray([label.event for label in labels])[:, None]
    leads = np.arange(1, query.task.horizon_frames-query.task.dwell_frames+2)
    onset = np.array([label.event_frame-label.start if label.event else len(leads)+1 for label in labels])
    return leads >= onset[:, None]


def fit_climatology(training):
    targets = defaultdict(list)
    for shared in training:
        for q in batches(shared):
            if q.family != "T02":
                targets[q.kind].append(event_truth(q, labels_for(q)))
    return {kind: np.concatenate(values).mean(axis=0) for kind, values in targets.items()}


def predict_choices(shared, rankers, *, replay=False):
    windows = {r["origin"]: {} for r in shared.windows}
    if replay:
        window, = shared.windows
        queries = tuple(replace(q, starts=(window["origin"],)) for q in shared.projected.queries
                        if q.task.id in window["tasks"].values())
    else:
        queries = tuple(batches(shared))
    for q in queries:
        _, _, static, full = projection_inputs(shared.projected, q, replay=replay)
        learn = rankers["learned"].predict(full)
        best = learn.argmax(axis=1)
        stopped = np.where(learn.max(axis=1) > 0, best, -1)
        static_only = rankers["static"].choose(static, allow_stop=False)
        specialist = rankers[q.family].choose(full, allow_stop=False)
        for i, origin in enumerate(q.starts):
            windows[origin][q.family] = dict(rank=int(best[i]), learned_stop=int(stopped[i]),
                                             static_rank=int(static_only[i]), per_task_rank=int(specialist[i]))
    if any(set(choices) != set(FAMILIES) for choices in windows.values()):
        raise ValueError("same-prefix selection requires all requested task descriptions")
    return windows


def selection_for(family, choices, fixed):
    return {f"from_{source}": pick["rank"] for source, pick in choices.items()} | {
        key: choices[family][key] for key in ("learned_stop", "static_rank", "per_task_rank")
    } | {"target_stream": -1, "fixed_aux": fixed}


def var_forecasts(query, identifiers, model, target, seeds, blocks):
    normalized = controls.encode(query.family, target[..., 0] / query.encoding_scale)
    dimension = normalized.shape[-1]
    keys = trial.forecast_seed_keys(identifiers)
    for seed in seeds:
        noise = trial.forecast_innovations(keys, seed, query.task.horizon_frames, dimension+1, blocks)
        yield controls.decode(query.family, dynamics.generate_batch(model, normalized, noise[..., :dimension])) * query.encoding_scale


def paired_baselines(q, labels, target, climatology):
    if q.family == "T02":
        path = np.broadcast_to(target[:, -1, 0][:, None, None, None], (len(target), 1, 1, q.task.horizon_frames))
        return {"persistence": trial.score_ensembles(q.task, q.family, path, labels)[:, 0]}
    truth = event_truth(q, labels)
    return {"persistence": truth.mean(axis=1), "train_climatology": ((truth-climatology[q.kind])**2).mean(axis=1)}


def case_layout(shared):
    case = shared.projected
    references = {q.task.id: dict(family=q.family, kind=q.kind, task_sha256=q.task.hash,
                  binding_sha256=q.bound.binding_hash, atoms=q.bound.atom_indices, context_mappings=q.maps,
                  program_nodes=tuple(q.task.observable.n_nodes+c.node.n_nodes for c in shared.bank))
                  for q in case.queries}
    return dict(record={k: case.metadata[k] for k in KEYS}, queries=references,
                candidates=[dict(name=c.name, atoms=c.atoms, operator=c.node.op, node_count=c.node.n_nodes,
                                 reference_value=c.reference_value) for c in shared.bank], fixed=shared.fixed)


def evaluate_case(shared, models, var, rankers, climate, protocol, earlier, timings):
    tick = time.perf_counter()
    source_choices = predict_choices(shared, rankers)
    timings["selector_projection_and_features_s"] += time.perf_counter()-tick
    historic = {w["origin"]: w for w in shared.windows}
    rows = []
    for q in batches(shared):
        target, context, _, _ = projection_inputs(shared.projected, q)
        seeds, blocks = seeds_and_blocks(q.family, protocol)
        measured, scores = trial.measure(shared.projected, q, models, target, context, timings,
                                        seeds=seeds, sample_blocks=blocks, operator_conditioned=True)
        labels = labels_for(q)
        baseline = paired_baselines(q, labels, target, climate)
        keys = [controls._window_key(r) for r in measured]
        tick = time.perf_counter()
        scored_var = np.stack([trial.score_ensembles(q.task, q.family, p[:, None], labels)[:, 0]
                               for p in var_forecasts(q, keys, var[q.model_group], target, seeds, blocks)], axis=-1)
        timings["var_rollout_and_readout_s"] += time.perf_counter()-tick
        for i, row in enumerate(measured):
            choices = selection_for(q.family, source_choices[row["origin"]], shared.fixed)
            by_seed = {name: scores[i, j+1].tolist() for name, j in choices.items()}
            by_seed["target_history_var"] = scored_var[i].tolist()
            values = {arm: float(np.mean(s)) for arm, s in by_seed.items()}
            values.update((key, float(score[i])) for key, score in baseline.items())
            if q.family == "T04":
                old = earlier[controls._window_key(row)]
                if old["event_lead"] != row["event_lead"]:
                    raise ValueError("the matched local event differs from the original T04 baseline")
                values.update(rolling_memory=old["scores"]["rolling_a_target_stream"],
                              hgb_ema_rms3=old["scores"]["hgb_ema_rms3"], direct_hgb=old["scores"]["direct_hgb"])
            registered = historic[row["origin"]]
            if q.family == "T11":
                if registered["event_lead"] != row["event_lead"]:
                    raise ValueError("the native T11 onset differs from its registration")
                if "legacy_var21" in registered:
                    if not np.isclose(values["persistence"], registered["legacy_persistence"], rtol=0, atol=1e-15):
                        raise ValueError("T11 persistence no longer matches its historical metric")
                    values["legacy_var21"] = registered["legacy_var21"]
            rows.append(dict(row, trials=registered["tasks"], choices=choices, scores=values, seeded=by_seed,
                             candidate_scores=scores[i].tolist()))
    return rows


def summarize(rows, layouts, registry):
    scores = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired, swaps = {}, {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["track"], row["family"]].append(row)
    for (track, family), group in sorted(groups.items()):
        arms = scores[track][family]
        intended = f"from_{family}"
        n = arms[intended]["clusters"]
        indices = rng.integers(n, size=(5000, n))
        pairs = paired.setdefault(track, {}).setdefault(family, {})
        controls_in_scope = [key for key in (*SWAP_ARMS, "target_stream", "target_history_var", "fixed_aux",
                              "static_rank", "per_task_rank", "rolling_memory", "hgb_ema_rms3", "legacy_var21")
                             if key in arms and key != intended]
        for arm in (intended, "learned_stop"):
            for other in controls_in_scope:
                delta = np.asarray(arms[arm]["cluster_scores"]) - arms[other]["cluster_scores"]
                pairs[f"{arm}-{other}"] = dict(mean=float(delta.mean()),
                    ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist())
        counts = Counter(windows=len(group), stopped=sum(row["choices"]["learned_stop"] < 0 for row in group))
        for other in SWAP_ARMS:
            if other == intended:
                continue
            for row in group:
                lib = layouts[controls._case_key(row)]["candidates"]
                a, b = (lib[row["choices"][key]] for key in (intended, other))
                counts[f"{other}_support_changed"] += a["atoms"] != b["atoms"]
                counts[f"{other}_operator_changed"] += a["operator"] != b["operator"]
        swaps.setdefault(track, {})[family] = dict(counts)
    for track, expected in registry.items():
        if track != "train" and any(len(groups[track, family]) != expected["common_origins"] for family in FAMILIES):
            raise ValueError("the rollout comparison missed or duplicated a registered task window")
    return dict(scores=scores, paired=paired, selection=swaps)


def rebuild_prefix(atlas_root, case, registration, window, protocol, layout):
    pdb = atlas_root / case["pdb"]
    replica = data.inspect_atlas(pdb, case["replica"])
    if (coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(replica.path) != case["xtc_stat"]
            or sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]):
        raise ValueError("source identity changed before independent replay")
    stride = round(protocol["stride_ns"]/replica.dt_ns)
    width, horizon = protocol["retained_history_frames"][0], protocol["horizon_frames"]
    origin = window["origin"]
    observed = atlas.build_structure(replica, np.arange(origin-width+1, origin+1)*stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
    local = []
    for definition in case["queries"]:
        task = trial.parse_task(definition["task"])
        bound = project_query(task, reference)
        if bound.atom_indices != tuple(sorted(definition["atom_indices"])):
            raise ValueError("independent replay resolved a different local target")
        local.append(trial.QueryTrace(task, definition["family"], definition["kind"], bound,
                     execute(task.observable, observed), propose_context(reference, bound, expanded=True), None, (), ()))
    rebuilt = prepare_case(case, reference, observed, local, protocol, dict(registration, risk=[window]))
    if json.loads(json.dumps(case_layout(rebuilt))) != json.loads(json.dumps(layout)):
        raise ValueError("candidate and target atom binding changed during independent replay")
    return rebuilt, replica, observed, stride


def replay_prefix(atlas_root, case, registration, window, models, var, rankers, protocol, expected, layout):
    tick = time.perf_counter()
    rebuilt, replica, observed, stride = rebuild_prefix(atlas_root, case, registration, window, protocol, layout)
    width, horizon = protocol["retained_history_frames"][0], protocol["horizon_frames"]
    origin = window["origin"]
    selection, = predict_choices(rebuilt, rankers, replay=True).values()
    target_queries = [q for q in rebuilt.projected.queries if q.task.id in window["tasks"].values()]
    forecasts, var_paths, evidence, timings = {}, {}, [], defaultdict(float)
    timings["native_prefix_and_projection_s"] = time.perf_counter()-tick
    for q in target_queries:
        row = expected[q.family]
        choices = selection_for(q.family, selection, rebuilt.fixed)
        if choices != row["choices"]:
            raise ValueError("ranker restored from disk made a different prefix-only choice")
        target, values, _, _ = projection_inputs(rebuilt.projected, q, replay=True)
        for j in set(choices.values()) - {-1}:
            mapping = context_mapping(q.task, q.bound, rebuilt.bank[j])
            expected_input = np.column_stack((target[0, :, 0], values[0, :, j]))
            if mapping.hash != q.maps[j] or not np.allclose(mapping.project(observed), expected_input, rtol=0, atol=1e-12):
                raise ValueError("selected compiled mapping did not reproduce the physical prefix")
        seeds, blocks = seeds_and_blocks(q.family, protocol)
        identifiers = [controls._window_key(row)]
        forecasts[q.family] = [np.concatenate((base, samples), axis=1) for base, samples in trial.physical_forecasts(
            identifiers, models, target, values, timings, family=q.family, model_group=q.model_group,
            steps=horizon, candidates=q.candidates, operator_conditioned=True, seeds=seeds,
            sample_blocks=blocks, target_scale=q.encoding_scale)]
        var_paths[q.family] = list(var_forecasts(q, identifiers, var[q.model_group], target, seeds, blocks))

    # Reference future is read only after every task and control finishes generation.
    future = atlas.build_structure(replica, np.arange(origin+1, origin+horizon+1)*stride)
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("source changed during replay")
    for q in target_queries:
        row = expected[q.family]
        label = label_future(q.task, np.r_[q.target, execute(q.task.observable, future)], width-1)
        lead = label.event_frame-label.start if label.event else None
        if q.family != "T02" and lead != row["event_lead"]:
            raise ValueError("independent native labels disagree with the registered onset")
        bank = np.stack([trial.score_ensembles(q.task, q.family, paths, [label])[0]
                         for paths in forecasts[q.family]], axis=-1)
        seeded = {arm: bank[index+1].tolist() for arm, index in row["choices"].items()}
        seeded["target_history_var"] = [float(trial.score_ensembles(q.task, q.family, p[:, None], [label])[0, 0])
                                        for p in var_paths[q.family]]
        delta = max(float(np.max(np.abs(np.asarray(scores) - row["seeded"][arm]))) for arm, scores in seeded.items())
        if delta > 1e-12:
            raise ValueError(f"independent task replay differs by {delta}")
        arms = {}
        for arm, j in row["choices"].items():
            support = set(q.bound.atom_indices)
            if j >= 0:
                support.update(rebuilt.bank[j].atoms)
                model = models[q.model_group, trial.augmented_dynamics_label(rebuilt.bank[j].node.op, operator_conditioned=True)]
            else:
                model = models[q.model_group, "target"]
            arms[arm] = dict(required_coordinate_scalars=3*width*len(support), cached_scalars=model.cached_scalars)
        evidence.append(dict(family=q.family, query=q.task.id, max_delta=delta, seeded=seeded, arms=arms,
                            target_atoms=q.bound.atom_indices, supplied_coordinate_scalars=observed.xyz_nm.size))
    return dict(record={field: case[field] for field in KEYS}, origin=origin, tasks=evidence, timings_s=dict(timings))


def replay(atlas_root, cases, score_rows, layouts, fit, protocol, *, model_loader=restore_model):
    models = {tuple(k.split(":")): model_loader(v, controls.RIDGE) for k, v in fit["models"].items()}
    var = {key: dynamics.TokenDynamics(v["history"], *(np.asarray(v[k]) for k in ("mean", "scale", "coef", "noise")),
                                      ridge=v["ridge"]) for key, v in fit["var"].items()}
    rankers = {name: restore_ranker(state) for name, state in fit["rankers"].items()}
    by_origin = defaultdict(dict)
    for row in score_rows:
        by_origin[controls._case_key(row), row["origin"]][row["family"]] = row
    trials, counts = [], Counter()
    for case, _, registration in cases:
        role = case["track"]
        if role == "train" or counts[role] >= 2:
            continue
        window = next((r for r in registration["risk"] if r["tasks"]), None)
        if window is None:
            continue
        key = controls._case_key(case)
        trials.append(replay_prefix(atlas_root, case, registration, window, models, var, rankers,
                                    protocol, by_origin[key, window["origin"]], layouts[key]))
        counts[role] += 1
    if counts != {"validation_protein": 2, "validation_replica": 2, "validation_replica_3": 2}:
        raise ValueError("independent replay is missing a development track")
    return trials


def load_inputs(args):
    admitted, _, protocol, folds, parents = frozen_inputs(args.selector, args.r3_registry)
    config, archive = (args.protocol.with_suffix(f".{ext}.json") for ext in ("config", "coverage"))
    c, r = (json.loads(p.read_bytes()) for p in (config, archive))
    if (c["schema"] != "prism-atlas-matched-task-protocol-v1" or c["training_cluster_folds"] != folds
            or c["parents"] != parents or c["t11_protocol"] != protocol or r["failures"]
            or r["config_sha256"] != coverage._digest(config)):
        raise ValueError("model fitting requires the frozen common-prefix registration")
    cases = []
    for (case, local), reg, registered in zip(admitted, r["rows"], c["cases"], strict=True):
        if (any(case[k] != v for k, v in registered.items()) or controls._case_key(case) != controls._case_key(reg["record"])
                or reg["sampled_frames"] != local["sampled_frames"]):
            raise ValueError("registered case or source identity changed")
        cases.append((case, local, reg))
    past, _, _, results, digests = load_checkpoint(args.contact_reference)
    local_parent = str(controls.FROZEN_CONFIG.relative_to(coverage.ROOT))
    if (not past.get("volatility_transfer") or past["parents"].get(local_parent) != parents[local_parent]
            or any(coverage._digest(coverage.ROOT / name) != digest for name, digest in past["parents"].items())):
        raise ValueError("T04 comparison does not match the registered source checkpoint")
    old = {controls._window_key(row): row for row in results["rows"]}
    if len(old) != len(results["rows"]):
        raise ValueError("duplicate original T04 baseline windows")
    return cases, protocol, folds, r["coverage"], parents | past["parents"] | digests | {
        str(p): coverage._digest(p) for p in (config, archive)}, old


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "protocol", "contact-reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    paths = {key: args.out.with_suffix(f".{suffix}") for key, suffix in (("config", "config.json"),
             ("raw", "raw.json.gz"), ("fit", "fit.json"), ("replay", "replay.json"),
             ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    cases, protocol, folds, registry, parents, previously_scored = load_inputs(args)
    files = ("scripts/v2_benchmark_atlas_multitask.py", "scripts/v2_register_atlas_multitask.py",
             "scripts/v2_benchmark_atlas_context.py", "scripts/v2_benchmark_atlas_controls.py",
             "scripts/v2_replay_atlas_context.py", "prism/v2/context_projector.py", "prism/v2/query_projector.py",
             "prism/v2/streaming_memory.py", "prism/v2/dynamics.py", "prism/v2/atlas.py", "prism/v2/labels.py")
    coverage._write(paths["config"], dict(schema="prism-atlas-matched-task-rollout-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files}, training_cluster_folds=folds,
        dynamics=dict(memory_half_life_ns=trial.HALF_LIFE_NS, hop=controls.FIT_HOP, ridge=controls.RIDGE,
             task_groups="phi, psi, contact log distance, log gyration divided by registered threshold",
             auxiliary="one selected variable, jointly evolved with an operator-specific linear transition"),
        ranker=dict(ridge=trial.GAIN_RIDGE, train_paths=trial.SAMPLES*TRAIN_BLOCKS,
             features="physical program, task descriptors, static reference and observed prefix; no task ID",
             comparisons="one exact target and one context chosen using each of the three task descriptions"),
        rollout={f: dict(seeds=seeds_and_blocks(f, protocol)[0], paths=seeds_and_blocks(f, protocol)[1]*trial.SAMPLES)
                 for f in FAMILIES}, grid=dict(history_ns=2, forecast_ns=5, stride_ns=.1),
        metrics=dict(T02="circular energy", T04="confirmed event Brier", T11=protocol["metric"]), workers=args.workers))
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    start = time.perf_counter()
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    train_times, dev_times = defaultdict(float), defaultdict(float)
    try:
        def inputs(training):
            return ((atlas_root, case, local, protocol, reg) for case, local, reg in cases
                    if (case["track"] == "train") == training)

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            training = []
            for projected, duration in pool.map(project_case, inputs(True)):
                training.append(projected)
                train_times["projection_worker_s"] += duration
        rankers, scales, fold_states, training_rows = crossfit(training, folds, protocol, train_times)
        if sum(len(row["identities"]) for row in training_rows) != len(FAMILIES)*registry["train"]["common_origins"]:
            raise ValueError("training fold utilities did not cover the registered task windows")
        models, model_states = fit_streams(training, train_times)
        var, var_states = fit_var(training, train_times)
        climate = fit_climatology(training)
        coverage._write(paths["fit"], dict(config_sha256=digest, models=model_states, var=var_states, folds=fold_states,
            rankers=trial.ranker_artifact(rankers), utility_scales=scales, climatology={k: v.tolist() for k, v in climate.items()}))
        rows, layouts = [], {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared, duration in pool.map(project_case, inputs(False)):
                dev_times["projection_worker_s"] += duration
                layouts[controls._case_key(shared.projected.metadata)] = case_layout(shared)
                rows.extend(evaluate_case(shared, models, var, rankers, climate, protocol, previously_scored, dev_times))
        stats = summarize(rows, layouts, registry)
        verified = replay(atlas_root, cases, rows, layouts, json.loads(paths["fit"].read_bytes()), protocol)
        fit_hash = coverage._digest(paths["fit"])
        coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=verified))
        with paths["raw"].open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(layouts=list(layouts.values()), rows=rows, training=training_rows),
                                    separators=(",", ":"), allow_nan=False).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
            replay_sha256=coverage._digest(paths["replay"]), elapsed_s=time.perf_counter()-start,
            timings_s=dict(train=train_times, development=dev_times), failures=[], **stats))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, elapsed_s=time.perf_counter()-start,
                        timings_s=dict(train=train_times, development=dev_times), error=traceback.format_exc()))
        raise
    print(paths["summary"], coverage._digest(paths["summary"]), len(rows), "matched development task windows", flush=True)


if __name__ == "__main__":
    main()
