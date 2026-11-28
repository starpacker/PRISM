"""Check whether a target-only passage correction transfers through the frozen Projector."""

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

from prism.v2.passage_training import transfer_scalar_refinement
from prism.v2.volatility_memory import VolatilityMemory
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_passage import load_r3_scores
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from scripts.v2_replay_atlas_context import EXPANDED_MODES, replay_case, restore_model, restore_ranker


VARIANTS = ("path_passage_a", "path_passage_b")
ROLLING_VARIANTS = ("rolling_a", "rolling_b")
POLICIES = ("target_stream", "fixed_by_kind", "learned_rank", "task_swap", "learned_stop",
            "fixed_matched_distance", "learned_matched_distance")


def load_scalar_trial(prefix, checkpoints):
    files = [prefix.with_suffix(f".{s}") for s in ("config.json", "fit.json", "summary.json", "raw.json.gz")]
    hashes = {str(path): coverage._digest(path) for path in files}
    config, fit, summary = (json.loads(path.read_bytes()) for path in files[:3])
    if (config["checkpoints"] != checkpoints or summary["failures"]
            or summary["config_sha256"] != hashes[str(files[0])] or summary["fit_sha256"] != hashes[str(files[1])]
            or summary["raw_sha256"] != hashes[str(files[3])] or summary["target_score_max_delta"] > 1e-10):
        raise ValueError("scalar passage fit or pre-existing matched scores changed")
    with gzip.open(files[3], "rt") as stream:
        rows = json.load(stream)["rows"]
    return fit, rows, hashes


def model_table(fitted, scalar, ridge, *, variants=VARIANTS):
    source = {tuple(key.split(":")): restore_model(state, ridge)
              for key, state in fitted["dynamics"].items() if key.startswith("distance:")}
    target = "distance", "target"
    base = source[target]
    models, states = {}, {}
    for name in variants:
        raw = scalar["dynamics"][name]
        refined = restore_model(dict(raw, decay=raw["decays"][0]), raw["ridge"])
        models[name] = {key: transfer_scalar_refinement(base, refined, model)
                        for key, model in source.items() if key != target}
        models[name][target] = refined
        counts = {key: fitted["dynamics"][key]["training_windows"] for key in fitted["dynamics"]
                  if key.startswith("distance:")}
        counts["distance:target"] = scalar["diagnostics"][name]["n_windows"]
        states[name] = trial.dynamics_artifact(models[name], counts, {})
    return models, states


def rolling_model_table(fitted, scalar, volatility_fits, ridge):
    models, states = model_table(fitted, scalar, ridge, variants=("path_passage_a",))
    base = models["path_passage_a"]
    saved = states["path_passage_a"]
    rolling_models, rolling_states = {}, {}
    for name, trained in zip(ROLLING_VARIANTS, volatility_fits, strict=True):
        if trained["dynamics"]["path_passage_a"] != scalar["dynamics"]["path_passage_a"]:
            raise ValueError("volatility was trained with a different scalar warm start")
        fit = trained["volatility"]
        initial = VolatilityMemory(base["distance", "target"], tuple(fit["rolling_volatility"]["coefficients"]),
                                   fit["reference_power"], True)
        routes = {key: initial if model is initial.base else initial.transfer_to(model) for key, model in base.items()}
        rolling_models[name] = routes
        rolling_states[name] = {":".join(key): dict(saved[":".join(key)],
            volatility=dict(coefficients=model.coefficients, reference_power=model.reference_power, rolling=model.rolling),
            persistent_scalars=model.cached_scalars) for key, model in routes.items()}
    return rolling_models, rolling_states


def load_matching_memory_probe(prefix):
    config, summary, raw = [prefix.with_suffix(f".{s}") for s in ("config.json", "summary.json", "raw.json.gz")]
    hashes = {str(p): coverage._digest(p) for p in (config, summary, raw)}
    stats = json.loads(summary.read_bytes())
    if (stats["failures"] or stats["config_sha256"] != hashes[str(config)] or stats["raw_sha256"] != hashes[str(raw)]
            or stats["full_history_score_max_delta"] > 1e-10):
        raise ValueError("the matched three-statistic HGB archive changed")
    with gzip.open(raw, "rt") as stream:
        rows = json.load(stream)["rows"]
    return rows, hashes


def pair_scalar_rolling(scalar_runs):
    left, right = scalar_runs
    a, b = ({controls._window_key(row): row for row in rows} for rows in (left, right))
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        raise ValueError("the two scalar volatility trials disagree on windows")
    matched = []
    for key, row in a.items():
        other = b[key]
        if row["event_lead"] != other["event_lead"]:
            raise ValueError("the two scalar volatility trials disagree on labels")
        matched.append(dict(row, seeded_cumulative={name: arm["seeded_cumulative"]["rolling_volatility"]
            for name, arm in zip(ROLLING_VARIANTS, (row, other), strict=True)}))
    return matched


def evaluate(atlas_root, cohort, archive, reference, scalar_rows, fitted, models, rankers, timings, *, probe_rows=()):
    reference = {controls._window_key(r): r for r in reference if r["family"] == "T04"}
    scalar = {controls._window_key(r): r for r in scalar_rows}
    probe = {controls._window_key(r): r for r in probe_rows}
    rows, layouts = [], []
    for case, labels in zip(cohort["cases"], archive["rows"], strict=True):
        if case["track"] == "train":
            continue
        tick = time.perf_counter()
        case_subset = dict(case, queries=[q for q in case["queries"] if q["family"] == "T04"])
        label_subset = dict(labels, queries=[q for q in labels["queries"] if q["family"] == "T04"])
        observed = trial.project_case(atlas_root, case_subset, label_subset, expanded_context=True)
        timings["real_geometry_s"] += time.perf_counter() - tick
        for q in observed.queries:
            if not q.starts:
                continue
            indices, target, context, features = trial.observed_inputs(observed, q)
            selected, swapped = trial.decisions(observed, q, indices, context, features, rankers, fitted["fixed"], timings)
            selected["target_stream"] = np.full(len(q.starts), -1)
            names = ["stop", *(c.name for c in q.candidates)]
            variants = {}
            for variant, operators in models.items():
                measured, scores = trial.measure(observed, q, operators, target, context, timings[variant],
                                                operator_conditioned=True)
                variants[variant] = scores
            layouts.append(dict(record={k: case[k] for k in trial.extension.KEY_FIELDS}, query=q.task.id,
                                task_sha256=q.task.hash, target_atoms=q.bound.atom_indices, swapped_query=swapped,
                                candidate_atoms={c.name: c.atoms for c in q.candidates},
                                candidate_mapping_sha256=dict(zip(names[1:], q.maps, strict=True))))
            for i, row in enumerate(measured):
                key = controls._window_key(row)
                earlier, target_only = reference.pop(key), scalar.pop(key)
                choice = {policy: names[selected[policy][i]+1] for policy in POLICIES}
                if (any(choice[p] != earlier["choices"][p] for p in POLICIES if p != "target_stream")
                        or row["event_lead"] != earlier["event_lead"] or row["event_lead"] != target_only["event_lead"]):
                    raise ValueError("unchanged Projector did not recover the registered route or risk label")
                values = {name: earlier["scores"][name] for name in (*POLICIES, "train_climatology",
                          "target_history_var", "direct_hgb")}
                if probe_rows:
                    same_statistics = probe.pop(key)
                    if (same_statistics["event_lead"] != row["event_lead"]
                            or abs(values["direct_hgb"] - same_statistics["scores"]["direct_hgb"]) > 1e-12):
                        raise ValueError("the three-statistic HGB archive does not match frozen laws or labels")
                    values["hgb_ema_rms3"] = same_statistics["scores"]["hgb_ema_rms3"]
                for variant in models:
                    # The scalar-only route must be exactly the standalone first-passage checkpoint.
                    actual = variants[variant][i, 0]
                    baseline = (np.asarray(target_only["seeded_cumulative"][variant])[:, -1]
                                - (row["event_lead"] is not None))**2
                    if not np.allclose(actual, baseline, rtol=0, atol=1e-12):
                        raise ValueError("the transferred target-only arm does not match the standalone scores")
                    for policy in POLICIES:
                        values[f"{variant}_{policy}"] = float(variants[variant][i, selected[policy][i] + 1].mean())
                rows.append(dict(row, choices=choice, scores=values, candidate_scores={
                    variant: dict(zip(names, v[i].tolist(), strict=True)) for variant, v in variants.items()}))
    if reference or scalar or probe:
        raise ValueError("the transfer experiment missed registered contact windows")
    return rows, layouts


def summarize(rows, *, variants=VARIANTS):
    scores = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    pairs = {}
    for track, groups in sorted(scores.items()):
        pairs[track] = {}
        for group, arms in sorted(groups.items()):
            pairs[track][group] = {}
            n = arms["target_stream"]["clusters"]
            draws = rng.integers(n, size=(5000, n))
            for variant in variants:
                comparisons = [(f"{variant}_{p}", p) for p in POLICIES]
                comparisons += [(f"{variant}_learned_rank", f"{variant}_{p}")
                                for p in ("fixed_by_kind", "task_swap", "target_stream", "learned_matched_distance")]
                comparisons += [(f"{variant}_{p}", other) for p in ("learned_rank", "fixed_by_kind")
                                for other in ("target_history_var", "direct_hgb")]
                if "hgb_ema_rms3" in arms:
                    comparisons += [(f"{variant}_{p}", "hgb_ema_rms3")
                                    for p in ("target_stream", "learned_rank", "fixed_by_kind", "learned_stop")]
                for arm, other in comparisons:
                    d = np.asarray(arms[arm]["cluster_scores"]) - arms[other]["cluster_scores"]
                    pairs[track][group][f"{arm}-{other}"] = dict(mean=float(d.mean()),
                        ci95=np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist())
    return dict(scores=scores, paired=pairs)


def replay(atlas_root, cohort, rows, layouts, states, config, ranker, fixed):
    def restore(state):
        base = restore_model(state, config["dynamics_ridge"])
        return VolatilityMemory(base, **state["volatility"]) if "volatility" in state else base

    models = {name: {key: restore(state) for key, state in v.items()}
              for name, v in states.items()}
    cases = {controls._case_key(case): case for case in cohort["cases"]}
    layout_index = {(*controls._case_key(layout["record"]), layout["query"]): layout for layout in layouts}
    counts, evidence = Counter(), []
    for row in rows:
        bucket = row["track"], row["kind"]
        if counts[bucket] >= 2:
            continue
        counts[bucket] += 1
        key = controls._case_key(row)
        for name in models:
            result = replay_case(atlas_root, cases[key], dict(row, candidate_scores_seeded=row["candidate_scores"][name]),
                                 layout_index[(*key, row["query"])], config, models[name], ranker, fixed)
            if set(result["arms"]) != set(EXPANDED_MODES):
                raise ValueError("projector replay did not check every predeclared deployment route")
            evidence.append(dict(result, variant=name))
    return evidence


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--r3-registry", type=Path, required=True)
    parser.add_argument("--r3-scores", type=Path, required=True)
    parser.add_argument("--passage", type=Path, required=True)
    parser.add_argument("--volatility", nargs=2, type=Path, metavar=("FIRST_FIT", "REPLICATE_FIT"))
    parser.add_argument("--memory-probe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{ext}") for name, ext in (("config", "config.json"),
        ("fit", "fit.json"), ("raw", "raw.json.gz"), ("summary", "summary.json"),
        ("replay", "replay.json"), ("failure", "failure.json"))}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    parent, fitted, _, raw, checkpoint = load_checkpoint(args.source)
    lock, labels, registry = load_registry(args.r3_registry, checkpoint)
    r3_rows, r3 = load_r3_scores(args.r3_scores, registry, checkpoint)
    parents_of_scalar = {**checkpoint, **registry, **r3}
    scalar, scalar_rows, passage = load_scalar_trial(args.passage, parents_of_scalar)
    checkpoints = {**parents_of_scalar, **passage}
    if bool(args.volatility) != bool(args.memory_probe):
        parser.error("--volatility and --memory-probe must be given together")
    variants, probe_rows, volatility_fits = VARIANTS, (), []
    if args.volatility:
        trials = [load_scalar_trial(prefix, checkpoints) for prefix in args.volatility]
        seeds = {json.loads(p.with_suffix(".config.json").read_bytes())["train"]["seed"] for p in args.volatility}
        if len(seeds) != len(ROLLING_VARIANTS):
            raise ValueError("volatility transfer needs distinct training seeds")
        volatility_fits = [fit for fit, _, _ in trials]
        scalar_rows = pair_scalar_rolling([rows for _, rows, _ in trials])
        probe_rows, probe = load_matching_memory_probe(args.memory_probe)
        checkpoints.update(probe)
        for _, _, hashes in trials:
            checkpoints.update(hashes)
        variants = ROLLING_VARIANTS
    cohort, archive, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    if parents != parent["parents"] or parents != lock["parents"]:
        raise ValueError("projector comparison windows changed")
    cohort["cases"] += lock["cases"]
    archive["rows"] += labels["rows"]
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    code = dict.fromkeys((*parent["code_sha256"], "scripts/v2_benchmark_atlas_passage_projector.py",
                          "prism/v2/passage_training.py", "prism/v2/volatility_memory.py", "scripts/v2_benchmark_atlas_passage.py",
                          "scripts/v2_benchmark_atlas_r3_scores.py"))
    config = dict(parent, schema="prism-atlas-t04-passage-projector-transfer-v2", checkpoints=checkpoints,
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={file: coverage._digest(coverage.ROOT / file) for file in code},
        metric="registered T04 5 ns strictly confirmed first passage Brier",
        comparison="apply raw target drift correction and target innovation ratio; keep all choices and auxiliary equations",
        transfer_variants=variants, transfer_policies=POLICIES)
    if volatility_fits:
        config["volatility_transfer"] = dict(training_seeds=sorted(seeds),
            mechanism="same target log-distance increment power and scale rule; convert reference between model coordinates",
            persistent_scalars=dict(target_only=3, target_and_auxiliary=5))
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    start = time.perf_counter()
    timings = defaultdict(float, {name: defaultdict(float) for name in variants})
    try:
        if volatility_fits:
            models, states = rolling_model_table(fitted, scalar, volatility_fits, parent["dynamics_ridge"])
        else:
            models, states = model_table(fitted, scalar, parent["dynamics_ridge"])
        rankers = {name: restore_ranker(value) for name, value in fitted["rankers"].items()}
        rows, layouts = evaluate(atlas_root, cohort, archive, [*raw["rows"], *r3_rows], scalar_rows,
                                 fitted, models, rankers, timings, probe_rows=probe_rows)
        stats = summarize(rows, variants=variants)
        coverage._write(paths["fit"], dict(config_sha256=digest, models=states, rankers=fitted["rankers"], fixed=fitted["fixed"]))
        restored = json.loads(paths["fit"].read_bytes())
        evidence = replay(atlas_root, cohort, rows, layouts, restored["models"], config,
                          restore_ranker(restored["rankers"]["learned"]), restored["fixed"])
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(rows=rows, layouts=layouts), separators=(",", ":"), allow_nan=False).encode())
    fit_hash = coverage._digest(paths["fit"])
    coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=evidence))
    coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
        replay_sha256=coverage._digest(paths["replay"]), elapsed_s=time.perf_counter() - start, failures=[],
        timings_s=dict(timings), **stats))
    print(paths["summary"], coverage._digest(paths["summary"]), f"{len(rows)} scored, {len(evidence)} variant-prefix replays")


if __name__ == "__main__":
    main()
