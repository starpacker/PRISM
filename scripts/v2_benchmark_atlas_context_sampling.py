"""Compare candidate-utility training sample budgets with frozen physical rollouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2.context_projector import candidate_indices
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model, restore_ranker


BASE = trial.SAMPLES
MORE = 4 * BASE
CHECKPOINT_PARTS = ("config.json", "fit.json", "summary.json", "raw.json.gz")


def load_checkpoint(prefix):
    paths = [prefix.with_suffix(f".{part}") for part in CHECKPOINT_PARTS]
    digests = {str(path): coverage._digest(path) for path in paths}
    config, fit, summary = (json.loads(path.read_bytes()) for path in paths[:3])
    if (fit["config_sha256"] != digests[str(paths[0])]
            or summary["config_sha256"] != digests[str(paths[0])]
            or summary["fit_sha256"] != digests[str(paths[1])]
            or summary["raw_sha256"] != digests[str(paths[3])]
            or summary["failures"]):
        raise ValueError("source checkpoint or its score archive changed")
    if (config["samples"] != BASE or tuple(config["rollout_seeds"]) != trial.SEEDS
            or config["utility_ridge"] != trial.GAIN_RIDGE or "contact_refinement" not in config
            or not config.get("expanded_context", {}).get("operator_conditioned_dynamics")):
        raise ValueError("source must match the registered operator-conditioned benchmark")
    with gzip.open(paths[3], "rt") as reader:
        raw = json.load(reader)
    return config, fit, summary, raw, digests


def stability_counts(scores, columns, *, fixed):
    """Count agreement over independent draws while identifying tied optima."""
    bank = scores[:, columns + 1, :]
    fixed_scores = scores[:, fixed + 1, :]
    differences = bank[:, columns != fixed] - fixed_scores[:, None, :]
    flips = (differences.min(axis=-1) < -1e-12) & (differences.max(axis=-1) > 1e-12)
    other_scores = bank.sum(axis=-1, keepdims=True) - bank
    winner = other_scores.argmin(axis=1)
    ties = np.isclose(other_scores, other_scores.min(axis=1, keepdims=True), rtol=0, atol=1e-12)
    unique = (ties.sum(axis=1) == 1).all(axis=1)
    same = unique & (winner == winner[:, :1]).all(axis=1)
    held_scores = trial.held_seed_oracle(scores, columns)
    return dict(windows=len(scores), nonfixed_pairs=int(flips.size), sign_flip_pairs=int(flips.sum()),
                unique_winner_windows=int(unique.sum()), same_unique_winner_windows=int(same.sum()),
                held_minus_fixed_sum=float((held_scores - fixed_scores.mean(axis=-1)).sum()))


def training_utility(atlas_root, cohort, archive, config, fit, previous, timings):
    folds = config["training_cluster_folds"]
    ridge = config["dynamics_ridge"]
    cases = defaultdict(list)
    for case, archived in zip(cohort["cases"], archive["rows"], strict=True):
        if case["track"] == "train":
            cases[folds[case["cluster"]]].append((case, archived))
    previous_records = iter(previous)
    records, output = [], []
    checks = defaultdict(Counter)
    max_delta = 0.0
    for fold, group in sorted(cases.items()):
        models = {tuple(key.split(":")): restore_model(state, ridge)
                  for key, state in fit["fold_dynamics"][str(fold)].items()}
        for case, archived in group:
            tick = time.perf_counter()
            projected = trial.project_case(atlas_root, case, archived, expanded_context=True)
            timings["train_projection_s"] += time.perf_counter() - tick
            for query in projected.queries:
                if not query.starts:
                    continue
                _, target, context, (static, full) = trial.observed_inputs(projected, query)
                names = [candidate.name for candidate in query.candidates]
                columns = candidate_indices(query.candidates, "typed")
                available = {names[i]: i for i in columns}
                fixed = next(available[name] for name in fit["fixed"][query.kind] if name in available)
                parent = next(previous_records)
                samples = {}
                for count in (BASE, MORE):
                    rows, scores = trial.measure(projected, query, models, target, context, timings[str(count)],
                                                 operator_conditioned=True, sample_blocks=count // BASE)
                    if rows != parent["identities"] or names != parent["candidates"]:
                        raise ValueError("training windows or candidate order changed")
                    if not np.array_equal(static, parent["static"]) or not np.array_equal(full, parent["full"]):
                        raise ValueError("training selector features changed")
                    gains = scores[:, :1].mean(axis=-1) - scores[:, 1:].mean(axis=-1)
                    if count == BASE:
                        delta = float(np.max(np.abs(gains - np.asarray(parent["gain"]))))
                        if delta > 1e-10:
                            raise ValueError(f"registered training scores did not replay, delta={delta}")
                        max_delta = max(max_delta, delta)
                    checks[query.family, str(count)].update(stability_counts(scores, columns, fixed=fixed))
                    samples[str(count)] = scores.tolist()
                records.append((projected, query, rows, static, full, gains))
                output.append(dict(identities=rows, candidates=names, static=static.tolist(), full=full.tolist(),
                                   gain=gains.tolist(), sampling_scores_seeded=samples, fixed_comparator=names[fixed]))
        print(f"restored fold {fold}: {sum(len(record[2]) for record in records)} cumulative training windows",
              flush=True)
    if next(previous_records, None) is not None:
        raise ValueError("unmatched source training records")
    diagnostics = {family: {str(count): dict(checks[family, str(count)]) for count in (BASE, MORE)}
                   for family in ("T02", "T04")}
    return records, output, diagnostics, max_delta


def development_choices(atlas_root, cohort, archive, raw, previous_fit, rankers, fixed, timings):
    by_case = defaultdict(list)
    for row in raw["rows"]:
        by_case[(*controls._case_key(row), row["query"])].append(row)
    layouts = {(*controls._case_key(lay["record"]), lay["query"]): lay for lay in raw["layouts"]}
    previous_rankers = {name: restore_ranker(state) for name, state in previous_fit["rankers"].items()}
    results, changes = [], defaultdict(Counter)
    for case, archived in zip(cohort["cases"], archive["rows"], strict=True):
        if case["track"] == "train":
            continue
        tick = time.perf_counter()
        projected = trial.project_case(atlas_root, case, archived, expanded_context=True)
        timings["dev_projection_s"] += time.perf_counter() - tick
        for query in projected.queries:
            if not query.starts:
                continue
            indices, _, context, features = trial.observed_inputs(projected, query)
            low, before = trial.decisions(projected, query, indices, context, features, previous_rankers,
                                          previous_fit["fixed"], timings[str(BASE)])
            high, after = trial.decisions(projected, query, indices, context, features, rankers, fixed,
                                           timings[str(MORE)])
            key = (*controls._case_key(case), query.task.id)
            source, layout = by_case.pop(key), layouts.pop(key)
            names = ["stop", *(c.name for c in query.candidates)]
            atoms = {c.name: c.atoms for c in query.candidates}
            operators = {c.name: c.node.op for c in query.candidates}
            if (tuple(row["origin"] for row in source) != query.starts or before != after
                    or after != layout["swapped_query"] or query.task.hash != layout["task_sha256"]
                    or dict(zip(names[1:], query.maps, strict=True)) != layout["candidate_mapping_sha256"]):
                raise ValueError("development labels or mappings changed since source scoring")
            counters = changes[case["track"], query.family]
            for i, row in enumerate(source):
                if any(row["choices"][policy] != names[choice[i] + 1] for policy, choice in low.items()):
                    raise ValueError(f"could not replay the 32-path selector at {controls._window_key(row)}")
                choices = {**row["choices"], **{policy: names[choice[i] + 1] for policy, choice in high.items()}}
                scores = {**row["scores"], **{policy: float(np.mean(row["candidate_scores_seeded"][choices[policy]]))
                                              for policy in high}}
                results.append(dict(row, choices=choices, scores=scores,
                                    chosen_operators={policy: operators.get(name, "stop")
                                                      for policy, name in choices.items()},
                                    atom_support_changed_after_task_swap=atoms[choices["learned_rank"]]
                                    != atoms[choices["task_swap"]]))
                counters["windows"] += 1
                for policy in ("learned_rank", "fixed_by_kind", "learned_stop"):
                    counters[policy] += atoms.get(choices[policy]) != atoms.get(row["choices"][policy])
    if by_case or layouts:
        raise ValueError("unmatched source development rows or layouts")
    return results, {track: {family: dict(changes[track, family]) for family in ("T02", "T04")}
                     for track in ("validation_protein", "validation_replica")}


def paired_budgets(base, more):
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    result = {}
    for track, groups in sorted(more.items()):
        result[track] = {}
        for family in ("T02", "T04"):
            old, new = base[track][family], groups[family]
            n = new["target_stream"]["clusters"]
            if old["target_stream"] != new["target_stream"]:
                raise ValueError("the matched development target or denominators changed")
            draws = rng.integers(0, n, size=(5000, n))
            comparisons = [(policy, policy) for policy in ("fixed_by_kind", "learned_rank", "learned_stop", "task_swap")]
            comparisons.append(("learned_rank", "fixed_by_kind"))
            comparisons.append(("learned_stop", "fixed_by_kind"))
            result[track][family] = {}
            for high, low in comparisons:
                d = np.array(new[high]["cluster_scores"]) - old[low]["cluster_scores"]
                result[track][family][f"{high}_{MORE}-{low}_{BASE}"] = dict(
                    mean=float(d.mean()), ci95=np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist())
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="frozen operator-conditioned archive prefix")
    parser.add_argument("--out", type=Path, required=True, help="new artifact prefix")
    args = parser.parse_args()
    config_path, fit_path, summary_path, raw_path, failure_path = (
        args.out.with_suffix(f".{part}") for part in (*CHECKPOINT_PARTS, "failure.json"))
    if any(p.exists() for p in (config_path, fit_path, summary_path, raw_path, failure_path)):
        raise FileExistsError(args.out)
    parent, fit, summary, raw, checkpoint = load_checkpoint(args.source)
    cohort, archive, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    folds = trial.fold_assignment([c for c in cohort["cases"] if c["track"] == "train"],
                                 folds=trial.FOLDS, seed=trial.FOLD_SEED)
    if parents != parent["parents"] or folds != parent["training_cluster_folds"]:
        raise ValueError("same-window comparison needs the registered data split")
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    code_paths = (*parent["code_sha256"], "scripts/v2_replay_atlas_context.py",
                  "scripts/v2_benchmark_atlas_context_sampling.py")
    configuration = dict(parent, schema="prism-atlas-context-sampling-v1", checkpoint_parents=checkpoint,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={p: coverage._digest(coverage.ROOT / p) for p in code_paths},
        utility_sampling=dict(training_paths_per_seed=[BASE, MORE], evaluation_paths_per_seed=BASE,
                              fitted_paths_per_seed=MORE, selection="unchanged ridge and fixed-template fitting",
                              dynamics="restore source out-of-fold and full dynamics without refitting",
                              innovation_pairing="larger training ensembles extend the registered initial block",
                              evaluation="reroute legal prefixes with frozen per-candidate scores; separately replay chosen rollouts"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    coverage._write(config_path, configuration)
    config_hash = coverage._digest(config_path)
    print(config_path, config_hash, flush=True)
    timings = defaultdict(float, {str(n): defaultdict(float) for n in (BASE, MORE)})
    tick = time.perf_counter()
    try:
        records, training, diagnostics, max_delta = training_utility(
            atlas_root, cohort, archive, parent, fit, raw["training"], timings)
        started = time.perf_counter()
        rankers, fixed, scales = trial.fit_utility(records)
        timings["ranker_fit_s"] = time.perf_counter() - started
        rows, changes = development_choices(atlas_root, cohort, archive, raw, fit, rankers, fixed, timings)
        result = trial.paired_summary(rows)
        budget_pairs = paired_budgets(summary["scores"], result["scores"])
    except Exception:
        coverage._write(failure_path, dict(config_sha256=config_hash, error=traceback.format_exc(),
                                           elapsed_s=time.perf_counter() - tick, timings_s=dict(timings)))
        raise
    new_raw = dict(training=training, layouts=raw["layouts"], rows=rows)
    with raw_path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(new_raw, separators=(",", ":"), allow_nan=False).encode())
    coverage._write(fit_path, dict(fit, config_sha256=config_hash, rankers=trial.ranker_artifact(rankers),
                                   fixed=fixed, scales=scales))
    result = dict(config_sha256=config_hash, raw_sha256=coverage._digest(raw_path), fit_sha256=coverage._digest(fit_path),
                  failures=[], elapsed_s=time.perf_counter() - tick, timings_s=dict(timings),
                  training_registered_gain_max_delta=max_delta, training_stability=diagnostics,
                  policy_changes=changes, paired_budgets=budget_pairs, **result)
    coverage._write(summary_path, result)
    print(summary_path, coverage._digest(summary_path), f"{len(rows)} paired development windows", flush=True)


if __name__ == "__main__":
    main()
