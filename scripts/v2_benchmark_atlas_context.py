"""Train and evaluate a query-conditioned context projector on frozen ATLAS tracks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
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
from numpy.lib.stride_tricks import sliding_window_view

from prism import data
from prism.v2 import atlas
from prism.v2.context_projector import (
    GainRanker, candidate_indices, context_features, context_mapping, encode_context, measure_context, propose_context,
)
from prism.v2.labels import in_state, label_future
from prism.v2.multistep_memory import refine_coupled_target, refine_streaming
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_benchmark_task_coverage_v2 as extension


ROOT = coverage.ROOT
REFERENCE = coverage.DEST / "atlas_controls_t02_t04_v1_raw.json"
REFERENCE_CONFIG = coverage.DEST / "atlas_controls_t02_t04_v1_config.json"
REFERENCE_SHA256 = "fb78167c73ba30e2938e6e06186adc33c2f51a149c46457f89a9e994ec7fb305"
REFERENCE_CONFIG_SHA256 = "4896363a9ebac48ee562d1ac84ef8d5f1ff3ba863639bec9e4fcc339de69acdf"
CONTACT_REFERENCE_CONFIG = coverage.DEST / "contact_memory_atlas_v1.config.json"
CONTACT_REFERENCE_RAW = coverage.DEST / "contact_memory_atlas_v1.raw.json.gz"
CONTACT_REFERENCE_SUMMARY = coverage.DEST / "contact_memory_atlas_v1.summary.json"
CONTACT_CONFIG_SHA256 = "caca56c620703b00cb51a9573fbd99eb4f0f8cb2fcf1a960a67e82a9433f1b64"
CONTACT_SUMMARY_SHA256 = "99debb5255d78c5472064d426a80c8e07bbd62700570c5ea59b209fe3be97da0"
CONTACT_REFINE_LEADS = (1, 2, 5, 10, 20, 35, 50)
CONTACT_REFINE_MAXITER = 70
HALF_LIFE_NS = 1.0
GAIN_RIDGE = 0.1
FOLDS = 5
FOLD_SEED = 20261203
SEEDS = controls.SEEDS
SAMPLES = controls.ROLLOUT_SAMPLES
POLICIES = ("fixed_by_kind", "uniform", "static_rank", "learned_rank",
            "learned_stop", "task_swap", "oracle")
BANK_CONTROLS = ("fixed_base", "learned_base", "oracle_base", "fixed_matched_distance",
                 "learned_matched_distance", "oracle_matched_distance")


@dataclass(frozen=True)
class QueryTrace:
    task: object
    family: str
    kind: str
    bound: object
    target: np.ndarray
    candidates: tuple
    context: np.ndarray
    maps: tuple
    starts: tuple

    @property
    def model_group(self):
        if self.family == "T02":
            return self.kind
        return "gyration" if self.family == "T11" else "distance"

    @property
    def encoding_scale(self):
        return self.task.prediction.threshold if self.family == "T11" else 1.0


@dataclass(frozen=True)
class Case:
    metadata: dict
    reference: object
    queries: tuple[QueryTrace, ...]


def fold_assignment(rows, *, folds, seed):
    if any(row["track"] != "train" for row in rows):
        raise ValueError("utility folds require training cases only")
    groups = {row["cluster"] for row in rows}
    if folds < 2 or len(groups) < folds:
        raise ValueError("too few independent training clusters")
    ordered = sorted(groups, key=lambda group: (sha256(f"{seed}:{group}".encode()).digest(), group))
    return {key: i % folds for i, key in enumerate(ordered)}


def load_inputs():
    paths = (controls.FROZEN_CONFIG, controls.FROZEN_RAW, REFERENCE_CONFIG, REFERENCE)
    cohort, archive, reference_config, reference = (json.loads(p.read_bytes()) for p in paths)
    hashes = {p: coverage._digest(p) for p in paths}
    if (hashes[paths[0]] != controls.FROZEN_CONFIG_HASH or hashes[paths[1]] != controls.FROZEN_RAW_HASH
            or hashes[REFERENCE] != REFERENCE_SHA256 or hashes[REFERENCE_CONFIG] != REFERENCE_CONFIG_SHA256
            or archive["protocol_sha256"] != hashes[paths[0]] or archive["failures"]
            or reference_config["cohort_sha256"] != hashes[paths[0]]
            or reference_config["label_archive_sha256"] != hashes[paths[1]]
            or reference["config_sha256"] != hashes[paths[2]] or reference["failures"]):
        raise ValueError("frozen ATLAS cohort, labels or matched controls changed")
    groups = defaultdict(set)
    for case, row in zip(cohort["cases"], archive["rows"], strict=True):
        extension.validate_reused_row(case, row)
        groups[case["track"]].add(case["cluster"])
    if (set(groups) != controls.TRACKS or groups["train"] & groups["validation_protein"]
            or groups["train"] != groups["validation_replica"]):
        raise ValueError("inconsistent cohort or independent replica assignment")
    return cohort, archive, reference, {str(p.relative_to(ROOT)): h for p, h in hashes.items()}


def add_direct_comparator(reference, parents):
    paths = (CONTACT_REFERENCE_CONFIG, CONTACT_REFERENCE_SUMMARY, CONTACT_REFERENCE_RAW)
    hashes = {p: coverage._digest(p) for p in paths}
    config, summary = (json.loads(p.read_bytes()) for p in paths[:2])
    if (hashes[paths[0]] != CONTACT_CONFIG_SHA256 or hashes[paths[1]] != CONTACT_SUMMARY_SHA256
            or summary["config_sha256"] != hashes[paths[0]] or summary["raw_sha256"] != hashes[paths[2]]
            or summary["failures"] or config["parents"] != parents):
        raise ValueError("the matched direct comparator archive differs from its frozen provenance")
    with gzip.open(paths[2], "rt") as reader:
        direct_rows = json.load(reader)
    keyed = {controls._window_key(row): row for row in direct_rows}
    if len(keyed) != len(direct_rows):
        raise ValueError("the direct comparator has duplicate window identities")
    for row in reference["rows"]:
        if row["family"] == "T04":
            direct = keyed.pop(controls._window_key(row))
            if (row["family"], row["kind"], row["event_lead"]) != (
                    direct["family"], direct["kind"], direct["event_lead"]):
                raise ValueError("the direct comparator changed the registered risk set or label")
            row["scores"]["direct_hgb"] = direct["scores"]["direct_hgb"]
    if keyed:
        raise ValueError("the direct comparator contains unmatched contact windows")
    parents.update({str(p.relative_to(ROOT)): h for p, h in hashes.items()})


def load_case_geometry(atlas_root, case, archive):
    pdb = atlas_root / case["pdb"]
    xtc = atlas_root / case["xtc"]
    if coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(xtc) != case["xtc_stat"]:
        raise ValueError(f"{case['system']} source changed")
    replica = data.inspect_atlas(pdb, case["replica"])
    if sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]:
        raise ValueError(f"{case['system']} sequence changed")
    stride = round(coverage.STRIDE_NS / replica.dt_ns)
    if stride < 1 or not np.isclose(stride * replica.dt_ns, coverage.STRIDE_NS, rtol=0, atol=1e-8):
        raise ValueError("source grid differs from the frozen benchmark")
    observed = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    if observed.n_frames != archive["sampled_frames"] or coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError(f"{case['system']} source changed during projection")
    reference = replace(observed, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
    return reference, observed


def project_case(atlas_root, case, archive, *, expanded_context=False):
    reference, observed = load_case_geometry(atlas_root, case, archive)
    return project_registered_queries(case, archive, reference, observed, expanded_context=expanded_context)


def project_registered_queries(case, archive, reference, observed, *, expanded_context):
    queries = []
    for description, windows in zip(case["queries"], archive["queries"], strict=True):
        task = parse_task(description["task"])
        bound = project_query(task, reference)
        if bound.atom_indices != tuple(sorted(description["atom_indices"])):
            raise ValueError(f"target support changed: {task.id}")
        candidates = propose_context(reference, bound, expanded=expanded_context)
        maps = tuple(context_mapping(task, bound, candidate).hash for candidate in candidates)
        target = execute(task.observable, observed)
        context = measure_context(observed, candidates)
        if not np.isfinite(target).all():
            raise ValueError(f"invalid target measurement: {task.id}")
        origins = coverage.window_origins(len(target), task.protocol.history_frames, task.horizon_frames)
        if description["family"] == "T02":
            if list(origins) != windows["eligible_starts"]:
                raise ValueError(f"torsion windows changed: {task.id}")
            starts = tuple(origins)
        else:
            risk = coverage.contact_windows(target, origins, task)
            if risk != windows["risk_windows"]:
                raise ValueError(f"contact labels changed: {task.id}")
            starts = tuple(row["start"] for row in risk)
        queries.append(QueryTrace(task, description["family"], description["kind"], bound,
                                  target, candidates, context, maps, starts))
    return Case(case, reference, tuple(queries))


def augmented_dynamics_label(operator, *, operator_conditioned):
    return f"augmented_{operator}" if operator_conditioned else "augmented"


def augmented_model_columns(candidates, candidate_count, *, operator_conditioned):
    if not operator_conditioned:
        return {"augmented": range(candidate_count)}
    if len(candidates) != candidate_count:
        raise ValueError("each auxiliary history must have a matching operator")
    columns = defaultdict(list)
    for i, candidate in enumerate(candidates):
        columns[augmented_dynamics_label(candidate.node.op, operator_conditioned=True)].append(i)
    return columns


def fit_dynamics(cases, *, refine_contact=False, operator_conditioned=False, context_is_encoded=False):
    blocks = defaultdict(list)
    for case in cases:
        if case.metadata["track"] != "train":
            raise ValueError("dynamics must only fit training replicas")
        for query in case.queries:
            if query.kind == "break":
                continue
            width = query.task.protocol.history_frames
            target = controls.encode(query.family, query.target / query.encoding_scale)
            context = query.context if context_is_encoded else encode_context(query.context, query.candidates)
            refine = refine_contact and query.family == "T04"
            horizon = query.task.horizon_frames if refine else 1
            starts = np.arange(0, len(target) - width - horizon + 1, controls.FIT_HOP)
            indices = starts[:, None] + np.arange(width)
            following = starts + width
            x, y = target[indices], target[following]
            future = target[following[:, None] + np.arange(horizon)] if refine else None
            blocks[query.model_group, "target"].append((x, y[:, None], future))
            x_context = context[indices].swapaxes(1, 2)[..., None]
            y_context = context[following, :, None]
            n = len(x)
            routes = augmented_model_columns(query.candidates, context.shape[1],
                                             operator_conditioned=operator_conditioned)
            for label, columns in routes.items():
                k = len(columns)
                augmented_x = np.concatenate((np.broadcast_to(x[:, None], (n, k, *x.shape[1:])),
                                              x_context[:, columns]), axis=-1)
                augmented_y = np.concatenate((np.broadcast_to(y[:, None], (n, k, y.shape[-1])),
                                              y_context[:, columns]), axis=-1)
                blocks[query.model_group, label].append((
                    augmented_x.reshape(-1, width, target.shape[-1] + 1),
                    augmented_y.reshape(-1, 1, target.shape[-1] + 1),
                    np.repeat(future[:, :, 0], k, axis=0) if refine else None,
                ))
    models, counts, diagnostics = {}, {}, {}
    for (group, label), items in blocks.items():
        x, y = (np.concatenate([item[i] for item in items]) for i in (0, 1))
        model = StreamingMemory.fit(x, y, half_life_ns=HALF_LIFE_NS,
                                    stride_ns=coverage.STRIDE_NS, ridge=controls.RIDGE)
        key = f"{group}:{label}"
        if refine_contact and group == "distance":
            future = np.concatenate([item[2] for item in items])
            options = dict(leads=CONTACT_REFINE_LEADS, maxiter=CONTACT_REFINE_MAXITER)
            if label == "target":
                model, diagnostics[key] = refine_streaming(model, x, future, **options)
            else:
                model, diagnostics[key] = refine_coupled_target(model, x, future, target=0, **options)
        models[group, label] = model
        counts[key] = len(x)
    return models, counts, diagnostics


def score_ensembles(task, family, paths, labels):
    """Apply the registered metrics to (windows, candidates, samples, leads)."""
    if paths.ndim != 4 or len(paths) != len(labels) or not np.isfinite(paths).all():
        raise ValueError("invalid batched physical forecasts or reference windows")
    if family == "T02":
        truth = np.stack([label.values for label in labels])
        # For signed angles on [-pi, pi], sorted half-angle differences have
        # nonnegative sine. The prefix sums compute exactly the pair term.
        angles = np.sort(paths, axis=2) * 0.5
        sine, cosine = np.sin(angles), np.cos(angles)
        pair_sum = (sine * np.cumsum(cosine, axis=2) - cosine * np.cumsum(sine, axis=2)).sum(axis=2)
        spread = 2 * pair_sum.mean(axis=-1) / paths.shape[2]**2
        error = 2 * np.abs(np.sin((paths - truth[:, None, None, :]) / 2)).mean(axis=(-1, -2))
        return error - spread
    if family not in {"T04", "T11"}:
        raise ValueError(f"unsupported score family: {family}")
    states = in_state(paths, task.prediction.threshold, task.prediction.direction)
    onsets = sliding_window_view(states, task.dwell_frames, axis=-1).all(axis=-1)
    if family == "T11":
        leads = np.arange(1, onsets.shape[-1] + 1)
        truth = leads >= np.array([label.event_frame - label.start if label.event else len(leads) + 1
                                   for label in labels])[:, None]
        cdf = np.logical_or.accumulate(onsets, axis=-1).mean(axis=2)
        return ((cdf - truth[:, None]) ** 2).mean(axis=-1)
    probability = onsets.any(axis=-1).mean(axis=-1)
    observed = np.array([label.event for label in labels], dtype=bool)
    return (probability - observed[:, None]) ** 2


def observed_inputs(case, query):
    width = query.task.protocol.history_frames
    indices = np.asarray(query.starts)[:, None] - width + 1 + np.arange(width)
    target, context = query.target[indices, None], query.context[indices]
    features = context_features(query.task, case.reference, query.bound, query.candidates, target, context)
    return indices, target, context, features


def forecast_seed_keys(identities):
    return [int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], "little") for key in identities]


def forecast_innovations(keys, seed, steps, dimension, blocks):
    # Preserve the first registered block at every lead when adding paths.
    return np.stack([np.random.default_rng(np.random.SeedSequence([seed, key]))
                     .normal(size=(blocks, steps, SAMPLES, dimension)).transpose(0, 2, 1, 3)
                     .reshape(blocks * SAMPLES, steps, dimension) for key in keys])


def physical_forecasts(identities, models, target, context, timings, *, family, model_group, steps,
                       candidates, operator_conditioned=False, sample_blocks=1, context_is_encoded=False,
                       seeds=SEEDS, target_scale=1.0):
    """Free rollouts from the observed histories and seeded innovations only."""
    start_time = time.perf_counter()
    encoded = controls.encode(family, target[..., 0] / target_scale)
    if not context_is_encoded:
        context = encode_context(context, candidates)
    n, width, k = context.shape
    d = encoded.shape[-1]
    history = np.concatenate((np.broadcast_to(encoded[:, None], (n, k, width, d)),
                              context.swapaxes(1, 2)[..., None]), axis=-1)
    target_model = models[model_group, "target"]
    routes = []
    columns_by_model = augmented_model_columns(candidates, k, operator_conditioned=operator_conditioned)
    for label, columns in columns_by_model.items():
        inputs = history[:, columns].reshape(n * len(columns), width, d + 1)
        routes.append((models[model_group, label], columns, inputs))
    ids = forecast_seed_keys(identities)
    if sample_blocks < 1:
        raise ValueError("forecast sampling requires at least one block of paths")
    samples = sample_blocks * SAMPLES
    timings["assemble_model_inputs_s"] += time.perf_counter() - start_time
    for seed in seeds:
        start_time = time.perf_counter()
        noise = forecast_innovations(ids, seed, steps, d + 1, sample_blocks)
        timings["sample_innovations_s"] += time.perf_counter() - start_time
        start_time = time.perf_counter()
        target_paths = target_model.generate_batch(encoded, noise[..., :d])
        timings["rollout_target_s"] += time.perf_counter() - start_time
        start_time = time.perf_counter()
        candidate_paths = np.empty((n, k, samples, steps, d + 1))
        for model, columns, inputs in routes:
            count = len(columns)
            paths = model.generate_batch(inputs, np.repeat(noise, count, axis=0))
            candidate_paths[:, columns] = paths.reshape(n, count, samples, steps, d + 1)
        timings["rollout_all_candidates_s"] += time.perf_counter() - start_time
        yield (controls.decode(family, target_paths)[:, None] * target_scale,
               controls.decode(family, candidate_paths[..., :d]) * target_scale)


def measure(case, query, models, target, context, timings, *, operator_conditioned=False, sample_blocks=1,
            context_is_encoded=False, seeds=SEEDS):
    identity = {field: case.metadata[field] for field in extension.KEY_FIELDS}
    rows = [dict(identity, origin=origin, family=query.family, query=query.task.id, kind=query.kind)
            for origin in query.starts]
    identifiers = [controls._window_key(row) for row in rows]
    # Only the evaluator sees future labels. The generator receives two prefix arrays.
    labels = [label_future(query.task, query.target, origin) for origin in query.starts]
    if query.family in {"T04", "T11"}:
        for row, label in zip(rows, labels, strict=True):
            row["event_lead"] = label.event_frame - label.start if label.event else None
    per_seed = []
    for target_paths, candidate_paths in physical_forecasts(
        identifiers, models, target, context, timings, family=query.family, model_group=query.model_group,
        steps=query.task.horizon_frames, candidates=query.candidates, operator_conditioned=operator_conditioned,
        sample_blocks=sample_blocks, context_is_encoded=context_is_encoded, seeds=seeds, target_scale=query.encoding_scale,
    ):
        tick = time.perf_counter()
        scores = score_ensembles(query.task, query.family, np.concatenate((target_paths, candidate_paths), axis=1), labels)
        per_seed.append(scores)
        timings["score_s"] += time.perf_counter() - tick
    return rows, np.stack(per_seed, axis=-1)


def fit_utility(records, *, equal_family=False):
    groups = defaultdict(int)
    for case, query, _, static, full, gains in records:
        groups[case.metadata["cluster"], query.family] += len(gains)
    families = Counter(family for _, family in groups)
    blocks, deviations, baseline = [], defaultdict(list), defaultdict(lambda: defaultdict(list))
    for case, query, _, static, full, gains in records:
        n, k = gains.shape
        weight = 1 / (groups[case.metadata["cluster"], query.family] * k)
        if equal_family:
            weight /= families[query.family]
        block = (query, static.reshape(n * k, -1), full.reshape(n * k, -1), gains.ravel(), np.full(n * k, weight))
        blocks.append(block)
        deviations[query.family].append((np.abs(gains).ravel(), np.full(n * k, weight)))
        for i, candidate in enumerate(query.candidates):
            baseline[query.kind][candidate.name].append((float(gains[:, i].sum()) * weight, n * weight))
    scales = {family: max(sum(float(x @ w) for x, w in items) / sum(float(w.sum()) for _, w in items), 1e-12)
              for family, items in deviations.items()}
    gain = np.concatenate([values / scales[query.family] for query, _, _, values, _ in blocks])
    weights = np.concatenate([weights for _, _, _, _, weights in blocks])
    rankers = {label: GainRanker.fit(np.concatenate([b[i] for b in blocks]), gain, weights, ridge=GAIN_RIDGE)
               for label, i in (("static", 1), ("learned", 2))}
    fixed = {}
    for kind, candidates in baseline.items():
        average = {name: sum(g for g, _ in entries) / sum(w for _, w in entries)
                   for name, entries in candidates.items()}
        fixed[kind] = sorted(candidates, key=lambda name: (-average[name], name))
    return rankers, fixed, scales


def ranker_artifact(rankers):
    return {name: {field: value.tolist() if isinstance(value, np.ndarray) else value
                   for field, value in vars(ranker).items()} for name, ranker in rankers.items()}


def decisions(case, query, indices, context, features, rankers, fixed, timings):
    tick = time.perf_counter()
    static, full = features
    k, n = len(query.candidates), len(query.starts)
    names = [candidate.name for candidate in query.candidates]
    expanded = query.candidates[0].reference_value is not None
    primary = candidate_indices(query.candidates, "typed") if expanded else np.arange(k)

    def fixed_selection(bank):
        available = {names[j]: j for j in bank}
        chosen = next(available[name] for name in fixed[query.kind] if name in available)
        return np.full(n, chosen)

    def rank(bank, ranker, values, *, stop=False):
        index = rankers[ranker].choose(values[:, bank], allow_stop=stop)
        return np.where(index < 0, -1, bank[index])

    random = [int.from_bytes(sha256(f"{FOLD_SEED}:{case.metadata['system']}:{case.metadata['replica']}:"
                                   f"{query.task.id}:{start}".encode()).digest()[:8], "little") % len(primary)
              for start in query.starts]
    options = dict(fixed_by_kind=fixed_selection(primary), uniform=primary[np.asarray(random)],
                   static_rank=rank(primary, "static", static), learned_rank=rank(primary, "learned", full),
                   learned_stop=rank(primary, "learned", full, stop=True))
    if expanded:
        base = candidate_indices(query.candidates, "base")
        matched = candidate_indices(query.candidates, "size_matched_distance")
        if len(matched) != len(primary):
            raise ValueError("the typed and expanded distance banks must contain the same number of choices")
        options.update(fixed_base=fixed_selection(base), learned_base=rank(base, "learned", full),
                       fixed_matched_distance=fixed_selection(matched), learned_matched_distance=rank(matched, "learned", full))
    timings["rank_and_fixed_choices_s"] += time.perf_counter() - tick
    tick = time.perf_counter()
    swapped = next(
        other for other in case.queries if other.kind == query.kind and other.bound.atom_indices != query.bound.atom_indices
    )
    _, swapped_features = context_features(swapped.task, case.reference, swapped.bound, query.candidates,
                                            swapped.target[indices, None], context)
    options["task_swap"] = rank(primary, "learned", swapped_features)
    timings["counterfactual_query_s"] += time.perf_counter() - tick
    return options, swapped.task.id


def held_seed_oracle(scores, candidates):
    """Hindsight diagnostic using other innovation draws for the chosen candidate."""
    bank = scores[:, candidates + 1, :]
    if bank.shape[-1] < 2:
        raise ValueError("held-seed diagnostics require distinct innovation draws")
    choice = (bank.sum(axis=-1, keepdims=True) - bank).argmin(axis=1)
    return np.take_along_axis(bank, choice[:, None, :], axis=1)[:, 0].mean(axis=-1)


def dynamics_artifact(models, counts, diagnostics):
    result = {}
    for (group, label), model in models.items():
        key = f"{group}:{label}"
        transition = model.transition
        d = transition.mean.size
        drift = np.block([[np.eye(d) * model.decay, np.eye(d) * (1 - model.decay)],
                          [transition.coef[:d].T, transition.coef[d:2*d].T]])
        result[key] = dict(
            observed_frames=model.observed_frames, decay=model.decay, persistent_scalars=model.cached_scalars,
            spectral_radius=float(np.max(np.abs(np.linalg.eigvals(drift)))), training_windows=counts[key],
            mean=transition.mean.tolist(), scale=transition.scale.tolist(),
            coef=transition.coef.tolist(), noise=transition.noise.tolist(),
        )
        if key in diagnostics:
            result[key]["multistep_fit"] = json.loads(json.dumps(diagnostics[key], allow_nan=False))
    return result


def paired_summary(rows):
    table = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    differences = {}
    for track, groups in sorted(table.items()):
        differences[track] = {}
        for group, arms in sorted(groups.items()):
            refs = {"learned_rank": ("fixed_by_kind", "static_rank", "task_swap", "uniform",
                                    "target_stream", "target_history_var"),
                    "fixed_by_kind": ("target_stream", "target_history_var"),
                    "learned_stop": ("target_stream", "target_history_var"),
                    "oracle": ("fixed_by_kind", "target_stream", "target_history_var")}
            if "oracle_matched_distance" in arms:
                refs["learned_rank"] += ("learned_base", "learned_matched_distance")
                refs["fixed_by_kind"] += ("fixed_base", "fixed_matched_distance")
                refs["oracle"] += ("oracle_base", "oracle_matched_distance")
                refs["oracle_held_seed"] = ("oracle_base_held_seed", "oracle_matched_distance_held_seed",
                                             "target_stream", "target_history_var")
            if "direct_hgb" in arms:
                refs["target_stream"] = ()
                refs = {method: (*alternatives, "direct_hgb") for method, alternatives in refs.items()}
            n = arms["target_stream"]["clusters"]
            draws = rng.integers(0, n, size=(5000, n))
            comparisons = {}
            for method, alternatives in refs.items():
                scores = np.array(arms[method]["cluster_scores"])
                for other in alternatives:
                    d = scores - arms[other]["cluster_scores"]
                    comparisons[f"{method}-{other}"] = dict(mean=float(d.mean()),
                         ci95=np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist())
            differences[track][group] = comparisons
    choices = {}
    for track in sorted(table):
        choices[track] = {}
        for family in ("T02", "T04"):
            cases = [r for r in rows if (r["track"], r["family"]) == (track, family)]
            chosen = [r["choices"] for r in cases]
            choices[track][family] = dict(
                windows=len(cases), same_selection_after_task_swap=sum(c["learned_rank"] == c["task_swap"] for c in chosen),
                stops=sum(c["learned_stop"] == "stop" for c in chosen),
                shapes={method: {name: sum(c[method] == name for c in chosen)
                                 for name in sorted({c[method] for c in chosen})} for method in POLICIES},
            )
            if cases and "chosen_operators" in cases[0]:
                operators = [row["chosen_operators"] for row in cases]
                choices[track][family]["operators"] = {method: {op: sum(o[method] == op for o in operators)
                        for op in sorted({o[method] for o in operators})} for method in (*POLICIES, *BANK_CONTROLS)}
                choices[track][family]["atom_support_changes_after_task_swap"] = sum(
                    row["atom_support_changed_after_task_swap"] for row in cases)
    return dict(scores=table, paired=differences, choices=choices)


def run(atlas_root, cohort, archive, reference, folds, timings, *, refine_contact=False,
        expanded_context=False, operator_conditioned=False):
    def cases(training):
        for case, archived in zip(cohort["cases"], archive["rows"], strict=True):
            if (case["track"] == "train") == training:
                tick = time.perf_counter()
                projected = project_case(atlas_root, case, archived, expanded_context=expanded_context)
                timings["train_projection_s" if training else "dev_projection_s"] += time.perf_counter() - tick
                yield projected

    train = list(cases(True))
    records, fold_fits = [], {}
    for fold in sorted(set(folds.values())):
        tick = time.perf_counter()
        models, counts, diagnostics = fit_dynamics(
            [case for case in train if folds[case.metadata["cluster"]] != fold], refine_contact=refine_contact,
            operator_conditioned=operator_conditioned)
        fold_fits[str(fold)] = dynamics_artifact(models, counts, diagnostics)
        timings["crossfit_dynamics_s"] += time.perf_counter() - tick
        for case in train:
            if folds[case.metadata["cluster"]] != fold:
                continue
            for q in case.queries:
                if q.starts:
                    _, target, context, (static, full) = observed_inputs(case, q)
                    identities, scores = measure(case, q, models, target, context, timings,
                                                operator_conditioned=operator_conditioned)
                    gains = scores[:, :1].mean(axis=-1) - scores[:, 1:].mean(axis=-1)
                    records.append((case, q, identities, static, full, gains))
        print(f"OOF fold {fold}: {sum(len(item[2]) for item in records)} cumulative windows", flush=True)
    tick = time.perf_counter()
    rankers, fixed, scales = fit_utility(records)
    timings["ranker_fit_s"] += time.perf_counter() - tick
    tick = time.perf_counter()
    models, counts, diagnostics = fit_dynamics(train, refine_contact=refine_contact,
                                               operator_conditioned=operator_conditioned)
    fit = dynamics_artifact(models, counts, diagnostics)
    timings["full_dynamics_fit_s"] += time.perf_counter() - tick

    references = {controls._window_key(r): r for r in reference["rows"]}
    if len(references) != len(reference["rows"]):
        raise ValueError("comparator archive has duplicate window identities")
    result, layouts = [], []
    for case in cases(False):
        for q in case.queries:
            if not q.starts:
                continue
            tick = time.perf_counter()
            indices, target, context, features = observed_inputs(case, q)
            timings["legal_prefix_features_s"] += time.perf_counter() - tick
            choice, swapped = decisions(case, q, indices, context, features, rankers, fixed, timings)
            rows, scores = measure(case, q, models, target, context, timings,
                                   operator_conditioned=operator_conditioned)
            means = scores.mean(axis=-1)
            layout = dict(
                record={field: case.metadata[field] for field in extension.KEY_FIELDS},
                query=q.task.id, task_sha256=q.task.hash, target_atoms=q.bound.atom_indices,
                full_coordinates_supplied=case.reference.n_atoms * 3 * q.task.protocol.history_frames,
                candidate_atoms={c.name: c.atoms for c in q.candidates},
                candidate_mapping_sha256={c.name: v for c, v in zip(q.candidates, q.maps, strict=True)},
                swapped_query=swapped,
            )
            diagnostics = {}
            if expanded_context:
                banks = {"oracle": "typed", "oracle_base": "base", "oracle_matched_distance": "size_matched_distance"}
                for mode, bank in banks.items():
                    columns = candidate_indices(q.candidates, bank)
                    choice[mode] = columns[means[:, columns + 1].argmin(axis=1)]
                    diagnostics[mode + "_held_seed"] = held_seed_oracle(scores, columns)
                programs = [context_mapping(q.task, q.bound, c) for c in q.candidates]
                layout.update(candidate_libraries={c.name: c.library for c in q.candidates},
                    candidate_operators={c.name: c.node.op for c in q.candidates},
                    candidate_program_nodes={c.name: m.n_nodes for c, m in zip(q.candidates, programs, strict=True)},
                    candidate_selector_bits={c.name: m.support_bits for c, m in zip(q.candidates, programs, strict=True)})
            else:
                choice["oracle"] = means[:, 1:].argmin(axis=1)  # outcome-dependent diagnostic only
            layouts.append(layout)
            names = ["stop", *(candidate.name for candidate in q.candidates)]
            policies = (*POLICIES, *BANK_CONTROLS) if expanded_context else POLICIES
            for i, row in enumerate(rows):
                reference_row = references.pop(controls._window_key(row))
                if row.get("event_lead") != reference_row.get("event_lead"):
                    raise ValueError(f"frozen event lead changed: {controls._window_key(row)}")
                report_scores = dict(reference_row["scores"], target_stream=float(means[i, 0]))
                by_policy = {policy: names[choice[policy][i] + 1] for policy in policies}
                report_scores.update((policy, float(means[i, choice[policy][i] + 1])) for policy in policies)
                report_scores.update((name, float(values[i])) for name, values in diagnostics.items())
                row.update(scores=report_scores, choices=by_policy,
                           candidate_scores_seeded=dict(zip(names, scores[i].tolist(), strict=True)))
                if expanded_context:
                    row["chosen_operators"] = {p: layout["candidate_operators"].get(name, "stop") for p, name in by_policy.items()}
                    row["atom_support_changed_after_task_swap"] = (
                        q.candidates[choice["learned_rank"][i]].atoms != q.candidates[choice["task_swap"][i]].atoms)
                result.append(row)
        print(f"{case.metadata['track']}/{case.metadata['system']}: {len(result)} cumulative windows", flush=True)
    if references:
        raise ValueError(f"{len(references)} unmatched registered comparator windows")
    training = [dict(identities=rows, candidates=[c.name for c in q.candidates],
                     static=static.tolist(), full=full.tolist(), gain=gains.tolist())
                for _, q, rows, static, full, gains in records]
    return dict(training=training, layouts=layouts, rows=result), dict(
        fold_dynamics=fold_fits, dynamics=fit, rankers=ranker_artifact(rankers), scales=scales, fixed=fixed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new artifact name prefix")
    parser.add_argument("--refine-contact", action="store_true",
                        help="cross-fit contact models with a common multi-step target objective")
    parser.add_argument("--expanded-context", action="store_true",
                        help="add typed and size-matched distance candidates to the refined study")
    parser.add_argument("--operator-conditioned-dynamics", action="store_true",
                        help="use the expanded study and fit distinct dynamics per auxiliary operator")
    args = parser.parse_args()
    expanded_context = args.expanded_context or args.operator_conditioned_dynamics
    refine_contact = args.refine_contact or expanded_context
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config_path = args.out.with_suffix(".config.json")
    raw_path = args.out.with_suffix(".raw.json.gz")
    fit_path = args.out.with_suffix(".fit.json")
    summary_path = args.out.with_suffix(".summary.json")
    failure_path = args.out.with_suffix(".failure.json")
    if any(path.exists() for path in (config_path, raw_path, fit_path, summary_path, failure_path)):
        raise FileExistsError(args.out)
    cohort, archive, reference, parents = load_inputs()
    if refine_contact:
        add_direct_comparator(reference, parents)
    atlas_root = Path(tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    folds = fold_assignment([case for case in cohort["cases"] if case["track"] == "train"],
                            folds=FOLDS, seed=FOLD_SEED)
    code_paths = (
        "scripts/v2_benchmark_atlas_context.py", "scripts/v2_benchmark_atlas_controls.py",
        "scripts/v2_benchmark_task_coverage.py", "scripts/v2_benchmark_task_coverage_v2.py",
        "prism/v2/context_projector.py", "prism/v2/query_projector.py", "prism/v2/streaming_memory.py",
        "prism/v2/atlas.py", "prism/v2/dynamics.py", "prism/v2/operators.py",
        "prism/v2/taskspec.py", "prism/v2/labels.py", "prism/data.py", "prism/memory.py",
        "prism/v2/multistep_memory.py",
    )
    schema = "prism-atlas-context-refined-v2" if refine_contact else "prism-atlas-context-v1"
    if expanded_context:
        schema = "prism-atlas-operator-context-v1" if args.operator_conditioned_dynamics else "prism-atlas-typed-context-v1"
    config = dict(schema=schema,
        scope="frozen training, independent R2, unseen development proteins",
        parents=parents, code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(ROOT / name) for name in code_paths},
        training_cluster_folds=folds, fold_seed=FOLD_SEED, rollout_seeds=SEEDS, samples=SAMPLES,
        policies=POLICIES, W_ns=coverage.HISTORY_NS, stride_ns=coverage.STRIDE_NS,
        prediction_ns=coverage.HORIZON_NS, memory_half_life_ns=HALF_LIFE_NS, dynamics_fit_hop=controls.FIT_HOP,
        dynamics_ridge=controls.RIDGE, utility_ridge=GAIN_RIDGE,
        fit_rule="train cluster crossfit path scores; gain target-only minus auxiliary; cluster × family weights",
        selector_inputs="static physical query + allowed histories, no query ID or future inputs",
        paired_control="same fitted dynamics table and innovations; one auxiliary scalar unless STOP",
        policies_scope={"task_swap": "change to another same-kind query with different support, keep original pool and target",
                        "oracle": "best auxiliary in hindsight for diagnosis only"},
        metric={"T02": "time-mean circular energy", "T04": "window Brier for registered first passage"},
        persistent_scalars={"T02_target": 4, "T02_augmented": 6, "T04_target": 2, "T04_augmented": 4},
        bootstrap_seed=controls.BOOTSTRAP_SEED)
    if refine_contact:
        config["contact_refinement"] = dict(
            leads=CONTACT_REFINE_LEADS, maxiter=CONTACT_REFINE_MAXITER,
            objective="Gaussian free-rollout marginal CRPS of the log target distance",
            training_origins="complete 5 ns futures; same origins for target and all auxiliary candidates",
            augmented_fit="update target drift and innovation scale alone; retain the one-step auxiliary equation",
            direct_reference="same-window direct event HGB, target history only",
        )
    if expanded_context:
        config["expanded_context"] = dict(
            typed="original distances plus up to two local C-alpha angles and one soft flank-contact fraction",
            size_matched_distance="original distances plus an unused distance within each new operator's support",
            transforms="log distance, logit(angle/pi), logit(soft contact) minus each static reference value",
            controls=BANK_CONTROLS, operator_conditioned_dynamics=args.operator_conditioned_dynamics,
            training="one shared ranker per feature protocol across candidates and operators",
            augmented_dynamics=("one fit per target kind and auxiliary operator, dispatched by the static operator"
                                if args.operator_conditioned_dynamics else "one common fit per target kind"),
            budget="fixed physical prefix, one auxiliary scalar; atom support and program size vary and are recorded",
            oracle="report hindsight minima and a held-innovation-seed diagnostic; both access outcome scores",
        )
    coverage._write(config_path, config)
    config_hash = coverage._digest(config_path)
    print(config_path, config_hash, flush=True)
    tick = time.perf_counter()
    timings = defaultdict(float)
    try:
        raw, fit = run(atlas_root, cohort, archive, reference, folds, timings,
                       refine_contact=refine_contact, expanded_context=expanded_context,
                       operator_conditioned=args.operator_conditioned_dynamics)
        result = paired_summary(raw["rows"])
    except Exception:
        coverage._write(failure_path, dict(config_sha256=config_hash, error=traceback.format_exc(),
                                           elapsed_s=time.perf_counter() - tick, timings_s=dict(timings)))
        raise
    with raw_path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(raw, allow_nan=False, separators=(",", ":")).encode())
    coverage._write(fit_path, dict(config_sha256=config_hash, **fit))
    summary = dict(config_sha256=config_hash, raw_sha256=coverage._digest(raw_path),
                   fit_sha256=coverage._digest(fit_path), failures=[], elapsed_s=time.perf_counter() - tick,
                   timings_s=dict(timings), **result)
    coverage._write(summary_path, summary)
    print(summary_path, coverage._digest(summary_path))
    for track, groups in summary["scores"].items():
        for group in ("T02", "T04"):
            print(track, group, {name: row["macro_score"] for name, row in groups[group].items()})


if __name__ == "__main__":
    main()
