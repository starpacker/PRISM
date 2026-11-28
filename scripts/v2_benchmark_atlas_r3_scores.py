"""Evaluate the frozen ATLAS Projector and controls on registered R3 windows."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import numpy as np

from prism.v2.dynamics import TokenDynamics
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_benchmark_task_coverage_v2 as coverage_v2
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_r3_coverage import TRACK, third_replicas
from scripts.v2_replay_atlas_context import replay_case, restore_model, restore_ranker


def load_registry(prefix, checkpoint):
    spec, labels = (prefix.with_suffix(f".{ext}") for ext in ("config.json", "coverage.json"))
    locked = json.loads(spec.read_bytes())
    if locked["schema"] != "prism-atlas-r3-projector-v1" or locked["model_checkpoint"] != checkpoint:
        raise ValueError("R3 evaluation needs the frozen checkpoint in the registered protocol")
    saved = json.loads(labels.read_bytes())
    hashes = {str(path): coverage._digest(path) for path in (spec, labels)}
    if saved["config_sha256"] != hashes[str(spec)] or saved["failures"] or not locked["cases"]:
        raise ValueError("invalid frozen R3 coverage archive")
    for case, row in zip(locked["cases"], saved["rows"], strict=True):
        if case["track"] != TRACK or case["replica"] != 3:
            raise ValueError("R3 coverage must contain only registered third replicas")
        coverage_v2.validate_reused_row(case, row)
    return locked, saved, hashes


def restore_controls(reference):
    summary = json.loads(trial.CONTACT_REFERENCE_SUMMARY.read_bytes())
    fitted = trial.CONTACT_REFERENCE_CONFIG.with_suffix("").with_suffix(".fit.json")
    direct = fitted.with_suffix("").with_suffix(".direct.joblib")
    payload = json.loads(fitted.read_bytes())
    paths = {str(path.relative_to(coverage.ROOT)): coverage._digest(path) for path in (fitted, direct)}
    if (payload["config_sha256"] != coverage._digest(trial.CONTACT_REFERENCE_CONFIG)
            or tuple(paths.values()) != (summary["fit_sha256"], payload["direct_sha256"])):
        raise ValueError("saved direct event controls differ from the frozen comparison")
    var = {group: TokenDynamics(state["history"], *(np.asarray(state[key])
           for key in ("mean", "scale", "coef", "noise")), controls.RIDGE)
           for group, state in reference["models"].items()}
    return var, joblib.load(direct), paths


def score_replica(atlas_root, case, frozen, baselines, fit, models, rankers, var, direct, timings):
    tick = time.perf_counter()
    projected = trial.project_case(atlas_root, case, frozen, expanded_context=True)
    timings["project_whole_trace_s"] += time.perf_counter() - tick
    var_scores = controls._case_scores(atlas_root, case, baselines, var, timings)
    result, layouts = [], []
    for q in projected.queries:
        if not q.starts:
            continue
        indices, target, context, features = trial.observed_inputs(projected, q)
        choices, other = trial.decisions(projected, q, indices, context, features, rankers, fit["fixed"], timings)
        if q.family == "T04":
            tick = time.perf_counter()
            probability = direct[q.kind].predict_proba(controls.encode(q.family, target[..., 0])[..., 0])[:, 1]
            timings["direct_hgb_s"] += time.perf_counter() - tick
        measured, scores = trial.measure(projected, q, models, target, context, timings, operator_conditioned=True)
        locked = {r["origin"]: r for r in baselines[q.task.id]}
        names = ["stop", *(c.name for c in q.candidates)]
        layouts.append(dict(record={f: case[f] for f in coverage_v2.KEY_FIELDS}, query=q.task.id,
                            task_sha256=q.task.hash, target_atoms=q.bound.atom_indices, swapped_query=other,
                            candidate_atoms={c.name: c.atoms for c in q.candidates},
                            candidate_mapping_sha256=dict(zip(names[1:], q.maps, strict=True))))
        for i, row in enumerate(measured):
            baseline = locked.pop(row["origin"])
            if row.get("event_lead") != baseline.get("event_lead"):
                raise ValueError("R3 Projector and baseline event times differ")
            scores_var = var_scores.pop(controls._window_key(row))
            values = dict(baseline["scores"], target_history_var=float(np.mean(scores_var)),
                          target_stream=float(scores[i, 0].mean()))
            if q.family == "T04":
                values["direct_hgb"] = float((probability[i] - (row["event_lead"] is not None))**2)
                row["direct_hgb_probability"] = float(probability[i])
            selected = {policy: names[col[i] + 1] for policy, col in choices.items()}
            values.update((policy, float(scores[i, col[i] + 1].mean())) for policy, col in choices.items())
            result.append(dict(row, scores=values, choices=selected, target_history_var_seeds=scores_var,
                               candidate_scores_seeded=dict(zip(names, scores[i].tolist(), strict=True))))
        if locked:
            raise ValueError("unscored frozen window in the R3 query")
    if var_scores:
        raise ValueError("unmatched R3 target-history baseline windows")
    return result, layouts


def comparisons(table, config):
    rng = np.random.default_rng(config["bootstrap_seed"])
    paired = {}
    for family in ("T02", "T04"):
        arms = table[TRACK][family]
        compared = ["task_swap", "fixed_by_kind", "target_history_var"]
        if family == "T04":
            compared.append("direct_hgb")
        lead = np.asarray(arms["learned_rank"]["cluster_scores"])
        draws = rng.integers(0, len(lead), size=(5000, len(lead)))
        for name in compared:
            difference = lead - arms[name]["cluster_scores"]
            paired.setdefault(family, {})[f"learned_rank-{name}"] = dict(
                mean=float(difference.mean()), ci95=np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist())
    return paired


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config_path, raw_path, summary_path, replay_path, failure_path = (
        args.out.with_suffix(f".{ext}") for ext in ("config.json", "raw.json.gz", "summary.json", "replay.json", "failure.json"))
    if any(path.exists() for path in (config_path, raw_path, summary_path, replay_path, failure_path)):
        raise FileExistsError(args.out)
    parent, fit, _, _, checkpoint = load_checkpoint(args.source)
    locked, frozen, registry = load_registry(args.registry, checkpoint)
    cohort, archive, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    if (parents != parent["parents"] or parents != locked["parents"]
            or any(coverage._digest(coverage.ROOT / name) != digest
                   for name, digest in locked["historical_split_sha256"].items())
            or locked["cases"] != third_replicas(atlas_root, cohort["cases"], historical_tests=coverage_v2._historical_tests())):
        raise ValueError("the R3 sources or historical cohorts changed")
    var, direct, baselines = restore_controls(reference)
    source_files = dict.fromkeys((*parent["code_sha256"], "scripts/v2_benchmark_atlas_r3_scores.py",
                                  "scripts/v2_benchmark_atlas_r3_coverage.py", "scripts/v2_replay_atlas_context.py"))
    config = dict(parent, schema="prism-atlas-r3-projector-scoring-v1", r3_registry=registry, r3_models=checkpoint,
                  r3_baselines=baselines, scoring_plan=locked["primary"], scope=locked["scope"],
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  code_sha256={path: coverage._digest(coverage.ROOT / path) for path in source_files})
    coverage._write(config_path, config)
    digest = coverage._digest(config_path)
    print(config_path, digest, flush=True)
    timings = defaultdict(float)
    start = time.perf_counter()
    restored = {name: restore_model(state, config["dynamics_ridge"]) for name, state in fit["dynamics"].items()}
    models = {tuple(name.split(":")): model for name, model in restored.items()}
    rankers = {name: restore_ranker(state) for name, state in fit["rankers"].items()}
    climatology = controls.train_climatology(archive["rows"])
    rows, layouts, replays = [], [], []
    replay_counts = Counter()
    try:
        for case, saved in zip(locked["cases"], frozen["rows"], strict=True):
            by_query = defaultdict(list)
            for row in controls.baseline_rows([saved], climatology):
                by_query[row["query"]].append(row)
            result, layout = score_replica(atlas_root, case, saved, by_query, fit, models, rankers, var, direct, timings)
            rows.extend(result)
            layouts.extend(layout)
            by_query = {lay["query"]: lay for lay in layout}
            for row in result:
                if replay_counts[row["kind"]] < 2:
                    replay_counts[row["kind"]] += 1
                    replays.append(replay_case(atlas_root, case, row, by_query[row["query"]], config,
                                               restored, rankers["learned"], fit["fixed"]))
        scores = controls.summarize(rows)
        for family in ("T02", "T04"):
            arm = scores[TRACK][family]["target_stream"]
            admitted = frozen["coverage"][TRACK][family]
            if arm["eligible_windows"] != admitted["eligible_windows"] or arm["event_count"] != admitted["events"]:
                raise ValueError("R3 score coverage differs from the frozen registry")
        paired = comparisons(scores, config)
    except Exception:
        coverage._write(failure_path, dict(config_sha256=digest, error=traceback.format_exc(),
                                           elapsed_s=time.perf_counter() - start, timings_s=dict(timings)))
        raise
    with raw_path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(rows=rows, layouts=layouts), separators=(",", ":"), allow_nan=False).encode())
    coverage._write(replay_path, dict(config_sha256=digest, results=replays, failures=[]))
    coverage._write(summary_path, dict(config_sha256=digest, raw_sha256=coverage._digest(raw_path),
        replay_sha256=coverage._digest(replay_path), failures=[], elapsed_s=time.perf_counter() - start,
        timings_s=dict(timings), scores=scores, paired=paired))
    print(summary_path, coverage._digest(summary_path), f"{len(rows)} scored and {len(replays)} prefix replays", flush=True)

if __name__ == "__main__":
    main()
