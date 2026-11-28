"""Compare one PCA, tICA or VAMP context scalar on registered ATLAS rollouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2.context_projector import candidate_indices, encode_context, measure_context, propose_context
from prism.v2.context_projections import METHODS, LinearContextProjection, fit_linear_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_replay_atlas_context import REPLAYS_PER_KIND, load_prefix, restore_model


LAG = 10  # 1 ns on the registered ATLAS grid
RIDGE = 1e-6


def projection_inputs(candidates, values):
    columns = candidate_indices(candidates, "typed")
    bank = tuple(candidates[i] for i in columns)
    return tuple(c.name for c in bank), encode_context(values[..., columns], bank)


def fit_controls(cases, frozen_dynamics, timings):
    start = time.perf_counter()
    traces = defaultdict(list)
    prepared = []
    for case in cases:
        if case.metadata["track"] != "train":
            raise ValueError("linear context can only be fit on training systems")
        entries = []
        for query in case.queries:
            if query.kind != "break":
                names, values = projection_inputs(query.candidates, query.context)
                traces[query.model_group].append((names, values))
                entries.append((query, names, values))
        prepared.append((case, entries))
    projections = {group: fit_linear_context(examples, lag=LAG, ridge=RIDGE) for group, examples in traces.items()}
    prepared = [(case, [(query, projections[query.model_group].project(names, values))
                        for query, names, values in entries]) for case, entries in prepared]
    timings["fit_linear_projections_s"] = time.perf_counter() - start
    models, states = {}, {}
    for i, name in enumerate(METHODS):
        start = time.perf_counter()
        inputs = [replace(case, queries=tuple(replace(query, candidates=(), context=projected[:, i:i + 1])
                                              for query, projected in examples)) for case, examples in prepared]
        models[name], counts, diagnostics = trial.fit_dynamics(inputs, refine_contact=True, context_is_encoded=True)
        states[name] = trial.dynamics_artifact(models[name], counts, diagnostics)
        for group in projections:
            target = states[name][f"{group}:target"]
            if target != frozen_dynamics[f"{group}:target"]:
                raise ValueError("a linear comparison changed the target-only fit")
            if counts[f"{group}:augmented"] != counts[f"{group}:target"]:
                raise ValueError("each matched training window must have one latent coordinate")
        timings[name]["fit_augmented_dynamics_s"] = time.perf_counter() - start
    return projections, models, states


def score_development(cases, source, projections, models, timings):
    rows = {controls._window_key(row): row for row in source["rows"]}
    layouts = {(*controls._case_key(lay["record"]), lay["query"]): lay for lay in source["layouts"]}
    results, output_layouts = [], []
    for case in cases:
        for query in case.queries:
            if not query.starts:
                continue
            tick = time.perf_counter()
            key = (*controls._case_key(case.metadata), query.task.id)
            layout = layouts.pop(key)
            if (query.task.hash != layout["task_sha256"]
                    or {c.name: h for c, h in zip(query.candidates, query.maps, strict=True)}
                    != layout["candidate_mapping_sha256"]):
                raise ValueError("the baseline must use the registered physical candidate observations")
            projection = projections[query.model_group]
            indices = (np.asarray(query.starts)[:, None] - query.task.protocol.history_frames + 1
                       + np.arange(query.task.protocol.history_frames))
            target = query.target[indices, None]
            names, context = projection_inputs(query.candidates, query.context[indices])
            latent = projection.project(names, context)
            support = sorted({atom for c in query.candidates if c.name in names and c.name in projection.names
                              for atom in c.atoms})
            output_layouts.append(dict(layout, linear_context_atoms=support,
                                       linear_context_slots=tuple(name for name in names if name in projection.names)))
            timings["dev_prefix_projection_s"] += time.perf_counter() - tick
            q = replace(query, candidates=())
            by_method = {}
            for i, name in enumerate(METHODS):
                measured, scores = trial.measure(case, q, models[name], target, latent[..., i:i + 1], timings[name],
                                                 context_is_encoded=True)
                by_method[name] = scores[:, 1]
                for row, target_scores in zip(measured, scores[:, 0], strict=True):
                    original = rows[controls._window_key(row)]
                    if (row.get("event_lead") != original.get("event_lead") or not np.allclose(
                            target_scores, original["candidate_scores_seeded"]["stop"], rtol=0, atol=1e-10)):
                        raise ValueError("target-only rollout or registered event lead did not match")
            for i, row in enumerate(measured):
                original = rows.pop(controls._window_key(row))
                seeds = {name: scores[i].tolist() for name, scores in by_method.items()}
                scores = {**original["scores"], **{name: float(np.mean(values)) for name, values in seeds.items()}}
                results.append(dict(original, scores=scores, linear_scores_seeded=seeds))
    if rows or layouts:
        raise ValueError("the baseline did not cover all registered development windows")
    return results, output_layouts


def baseline_summary(scores):
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired = {}
    for track, groups in sorted(scores.items()):
        paired[track] = {}
        for family, arms in sorted(groups.items()):
            n = arms["target_stream"]["clusters"]
            draws = rng.integers(0, n, size=(5000, n))
            paired[track][family] = comparisons = {}
            references = ["learned_rank", "fixed_by_kind", "target_history_var", "target_stream"]
            if "direct_hgb" in arms:
                references.append("direct_hgb")
            for mode in METHODS:
                s = np.asarray(arms[mode]["cluster_scores"])
                for other in references:
                    delta = s - arms[other]["cluster_scores"]
                    comparisons[f"{mode}-{other}"] = dict(
                        mean=float(delta.mean()), ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
    return paired


def replay_case(atlas_root, case, row, config, projections, models, layout):
    started = time.perf_counter()
    description, task, observed, reference, replica, stride = load_prefix(atlas_root, case, row, config)
    loading = time.perf_counter() - started
    started = time.perf_counter()
    target = project_query(task, observed)
    if target.atom_indices != tuple(layout["target_atoms"]):
        raise ValueError("the restored baseline target binds different atoms")
    pool = propose_context(reference, target, expanded=True)
    bank = tuple(pool[i] for i in candidate_indices(pool, "typed"))
    group, family = controls._model_group(description), description["family"]
    names, inputs = projection_inputs(bank, measure_context(observed, bank))
    projection = projections[group]
    support = sorted({atom for c in bank if c.name in projection.names for atom in c.atoms})
    if support != layout["linear_context_atoms"]:
        raise ValueError("the restored baseline reads different atoms")
    latent = projection.project(names, inputs)
    project_s = time.perf_counter() - started
    identity = controls._window_key(row)
    generated, timing = {}, {}
    for i, method in enumerate(METHODS):
        ticks = defaultdict(float)
        generated[method] = [candidate for _, candidate in trial.physical_forecasts(
            [identity], models[method], target.values[None], latent[None, :, i:i + 1], ticks, family=family,
            model_group=group, steps=task.horizon_frames, candidates=(), context_is_encoded=True)]
        timing[method] = ticks["rollout_all_candidates_s"]
    # Read truth after all three latent programs have generated their paths.
    origin = row["origin"]
    truth = trial.atlas.build_structure(replica, (origin + np.arange(1, task.horizon_frames + 1)) * stride)
    label = label_future(task, np.r_[target.values[:, 0], execute(task.observable, truth)], observed.n_frames - 1)
    event_lead = label.event_frame - label.start if label.event else None
    if coverage._tag(replica.path) != case["xtc_stat"] or event_lead != row.get("event_lead"):
        raise ValueError("the restored baseline has a different frozen source or label")
    evidence = {}
    for method in METHODS:
        scores = [float(trial.score_ensembles(task, family, draws, [label])[0, 0]) for draws in generated[method]]
        delta = float(np.max(np.abs(np.asarray(scores) - row["linear_scores_seeded"][method])))
        if delta > 1e-10:
            raise ValueError(f"restored baseline score changed for {identity} {method}, delta={delta}")
        evidence[method] = dict(scores=scores, rollout_s=timing[method], max_archived_delta=delta,
                                state_scalars=models[method][group, "augmented"].cached_scalars)
    return dict(identity=identity, track=row["track"], family=family, kind=description["kind"],
                loading_s=loading, projection_s=project_s, auxiliary_atoms=support, arms=evidence)


def replay_saved(atlas_root, cohort, prefix):
    config_path, fit_path, summary_path, raw_path = (
        prefix.with_suffix(f".{ext}") for ext in ("config.json", "fit.json", "summary.json", "raw.json.gz"))
    config, fit, summary = (json.loads(path.read_bytes()) for path in (config_path, fit_path, summary_path))
    config_hash = coverage._digest(config_path)
    if (summary["failures"] or config_hash != summary["config_sha256"] or config_hash != fit["config_sha256"]
            or coverage._digest(fit_path) != summary["fit_sha256"] or coverage._digest(raw_path) != summary["raw_sha256"]):
        raise ValueError("linear baseline checkpoint hashes changed")
    with gzip.open(raw_path, "rt") as reader:
        raw = json.load(reader)
    projections = {group: LinearContextProjection(tuple(z["names"]), np.asarray(z["mean"]), np.asarray(z["scale"]),
                                                  {k: np.asarray(v) for k, v in z["directions"].items()},
                                                  z["training_lag_pairs"]) for group, z in fit["projections"].items()}
    models = {method: {tuple(key.split(":")): restore_model(state, config["dynamics_ridge"])
                       for key, state in states.items()} for method, states in fit["dynamics"].items()}
    cases = {controls._case_key(case): case for case in cohort["cases"] if case["track"] != "train"}
    layouts = {(*controls._case_key(lay["record"]), lay["query"]): lay for lay in raw["layouts"]}
    counts = Counter()
    results, failures = [], []
    for row in raw["rows"]:
        bucket = row["track"], row["kind"]
        if counts[bucket] >= REPLAYS_PER_KIND:
            continue
        counts[bucket] += 1
        key = controls._case_key(row)
        try:
            results.append(replay_case(atlas_root, cases[key], row, config, projections, models,
                                       layouts[(*key, row["query"])]))
        except Exception:
            failures.append(dict(identity=controls._window_key(row), error=traceback.format_exc()))
    coverage._write(prefix.with_suffix(".replay.json"), dict(config_sha256=config_hash, fit_sha256=summary["fit_sha256"],
                                                            results=results, failures=failures))
    if failures:
        raise ValueError(f"{len(failures)} restored baseline windows failed")
    return len(results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="frozen operator-conditioned Projector archive")
    parser.add_argument("--out", type=Path, required=True, help="new artifact prefix")
    args = parser.parse_args()
    config_path, fit_path, summary_path, raw_path, failure_path, replay_path = (
        args.out.with_suffix(f".{ext}") for ext in ("config.json", "fit.json", "summary.json", "raw.json.gz",
                                                    "failure.json", "replay.json"))
    if any(path.exists() for path in (config_path, fit_path, summary_path, raw_path, failure_path, replay_path)):
        raise FileExistsError(args.out)
    parent, parent_fit, _, source, checkpoint = load_checkpoint(args.source)
    cohort, archive, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    if parent["parents"] != parents:
        raise ValueError("linear context needs the frozen matched cohort")
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    code_paths = dict.fromkeys((*parent["code_sha256"], "prism/v2/context_projections.py",
                               "scripts/v2_benchmark_atlas_context_projections.py",
                               "scripts/v2_benchmark_atlas_context_sampling.py", "scripts/v2_replay_atlas_context.py"))
    config = dict(schema="prism-atlas-linear-context-v1", parents=parents, checkpoints=checkpoint,
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  code_sha256={name: coverage._digest(coverage.ROOT / name) for name in code_paths},
                  training_clusters=parent["training_cluster_folds"], samples=parent["samples"],
                  rollout_seeds=parent["rollout_seeds"], stride_ns=parent["stride_ns"], W_ns=parent["W_ns"],
                  prediction_ns=parent["prediction_ns"], dynamics_ridge=parent["dynamics_ridge"],
                  metric=parent["metric"], projection_methods=METHODS, projection_lag_frames=LAG, projection_ridge=RIDGE,
                  scope="ATLAS training R1, independent R2 and unseen development; fit only on R1",
                  projection_input="the typed scalar bank, static reference transforms, absent slots at training mean",
                  budget="one projected scalar plus exact target; measured support is the union of candidate atoms")
    coverage._write(config_path, config)
    config_hash = coverage._digest(config_path)
    print(config_path, config_hash, flush=True)
    timings = defaultdict(float, {method: defaultdict(float) for method in METHODS})

    def cases(training):
        for case, saved in zip(cohort["cases"], archive["rows"], strict=True):
            if (case["track"] == "train") == training:
                tick = time.perf_counter()
                observed = trial.project_case(atlas_root, case, saved, expanded_context=True)
                timings["train_trace_loading_s" if training else "development_trace_loading_s"] += time.perf_counter() - tick
                yield observed

    started = time.perf_counter()
    try:
        projections, models, states = fit_controls(list(cases(True)), parent_fit["dynamics"], timings)
        rows, layouts = score_development(cases(False), source, projections, models, timings)
        scores = controls.summarize(rows)
        paired = baseline_summary(scores)
    except Exception:
        coverage._write(failure_path, dict(config_sha256=config_hash, error=traceback.format_exc(),
                                           elapsed_s=time.perf_counter() - started, timings_s=dict(timings)))
        raise
    with raw_path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(rows=rows, layouts=layouts), separators=(",", ":"), allow_nan=False).encode())
    fitted = {group: dict(names=z.names, mean=z.mean.tolist(), scale=z.scale.tolist(),
                          directions={k: v.tolist() for k, v in z.directions.items()},
                          training_lag_pairs=z.training_lag_pairs) for group, z in projections.items()}
    coverage._write(fit_path, dict(config_sha256=config_hash, projections=fitted, dynamics=states))
    coverage._write(summary_path, dict(config_sha256=config_hash, raw_sha256=coverage._digest(raw_path),
                                      fit_sha256=coverage._digest(fit_path), scores=scores, paired=paired, failures=[],
                                      elapsed_s=time.perf_counter() - started, timings_s=dict(timings)))
    replayed = replay_saved(atlas_root, cohort, args.out)
    print(summary_path, coverage._digest(summary_path), f"{len(rows)} scored, {replayed} prefix windows replayed", flush=True)


if __name__ == "__main__":
    main()
