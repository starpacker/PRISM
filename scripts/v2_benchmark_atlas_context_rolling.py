"""Cross-fit ATLAS T04 candidate utilities under the frozen rolling dynamics recipe."""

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

from prism.v2.passage_training import refine_passage_model, transfer_scalar_refinement
from prism.v2.volatility_memory import fit_volatility_noise
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_contact_volatility as volatility
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_context_precision as precision
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_passage as passage
from scripts import v2_benchmark_atlas_passage_projector as deployment
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import BASE, MORE, load_checkpoint
from scripts.v2_replay_atlas_context import restore_model, restore_ranker


VARIANT = precision.VARIANT
TARGET = ("distance", "target")
WEIGHT, PASSAGE_SEED = passage.TRAIN_ARMS["path_passage_a"]
PASSAGE_OPTIONS = dict(path_leads=memory.LEADS, event_leads=passage.EVENT_LEADS,
                       log_threshold=np.log(coverage.CONTACT_NM), temperature=passage.TEMPERATURE,
                       event_weight=WEIGHT, pairs=passage.PAIRS, seed=PASSAGE_SEED, maxiter=passage.MAXITER)
VOLATILITY_OPTIONS = dict(path_leads=memory.LEADS, event_leads=passage.EVENT_LEADS,
                          log_threshold=np.log(coverage.CONTACT_NM), temperature=passage.TEMPERATURE,
                          pairs=volatility.PAIRS, seed=volatility.SEED, maxiter=volatility.MAXITER)


def project(atlas_root, case, archive, timings):
    tick = time.perf_counter()
    case = dict(case, queries=[q for q in case["queries"] if q["family"] == "T04"])
    archive = dict(archive, queries=[q for q in archive["queries"] if q["family"] == "T04"])
    projected = trial.project_case(atlas_root, case, archive, expanded_context=True)
    timings[f"{case['track']}_projection_s"] += time.perf_counter() - tick
    return projected, archive["queries"]


def refit(source, inputs, ridge):
    data, windows = passage.training_windows(inputs)
    warm = {tuple(key.split(":")): restore_model(state, ridge)
            for key, state in source.items() if key.startswith("distance:")}
    refined, passage_stats = refine_passage_model(warm[TARGET], *data, **PASSAGE_OPTIONS)
    arms, volatility_stats = fit_volatility_noise(refined, *data, **VOLATILITY_OPTIONS)
    rolling = arms["rolling_volatility"]
    base = {key: transfer_scalar_refinement(warm[TARGET], refined, model)
            for key, model in warm.items() if key != TARGET}
    base[TARGET] = refined
    models = {key: rolling if key == TARGET else rolling.transfer_to(model) for key, model in base.items()}
    counts = {name: state["training_windows"] for name, state in source.items() if name.startswith("distance:")}
    counts[":".join(TARGET)] = len(windows)
    states = trial.dynamics_artifact(base, counts, {})
    for key, model in models.items():
        states[":".join(key)].update(persistent_scalars=model.cached_scalars,
            volatility=dict(coefficients=model.coefficients, reference_power=model.reference_power, rolling=model.rolling))
    return models, dict(models=states, training_risk_windows=windows, passage=passage_stats, volatility=volatility_stats)


def crossfit(atlas_root, registered, config, checkpoint, expected, timings):
    training = [project(atlas_root, case, archive, timings) for case, archive in registered if case["track"] == "train"]
    folds = config["training_cluster_folds"]
    if folds != trial.fold_assignment([case.metadata for case, _ in training], folds=trial.FOLDS, seed=trial.FOLD_SEED):
        raise ValueError("frozen R1 group folds changed")
    expected = {controls._window_key(block["identities"][0])[:-1]: block for block in expected
                if block["identities"][0]["family"] == "T04"}
    records, scores, fits = [], [], {}
    for fold in sorted(set(folds.values())):
        fit_cases = [(case, archive) for case, archive in training if folds[case.metadata["cluster"]] != fold]
        hold = [case for case, _ in training if folds[case.metadata["cluster"]] == fold]
        tick = time.perf_counter()
        inputs = (({key: case.metadata[key] for key in trial.extension.KEY_FIELDS}, q.kind, q.task,
                   controls.encode(q.family, q.target), frozen["risk_windows"])
                  for case, archived in fit_cases for q, frozen in zip(case.queries, archived, strict=True))
        models, fits[str(fold)] = refit(checkpoint["fold_dynamics"][str(fold)], inputs, config["dynamics_ridge"])
        timings[f"fold_{fold}_fit_s"] += time.perf_counter() - tick
        fits[str(fold)]["held_clusters"] = sorted({case.metadata["cluster"] for case in hold})
        for case in hold:
            for q in case.queries:
                if not q.starts:
                    continue
                _, target, context, (static, full) = trial.observed_inputs(case, q)
                identities, sampled = trial.measure(case, q, models, target, context, timings,
                    operator_conditioned=True, sample_blocks=MORE // BASE)
                key = (*controls._case_key(case.metadata), q.task.id)
                old = expected.pop(key)
                names = [c.name for c in q.candidates]
                if (identities != old["identities"] or names != old["candidates"]
                        or not np.array_equal(static, old["static"]) or not np.array_equal(full, old["full"])):
                    raise ValueError("cross-fitted window, candidate or legal selector input changed")
                averages = sampled.mean(axis=-1)
                gains = averages[:, :1] - averages[:, 1:]
                records.append((case, q, identities, static, full, gains))
                scores.append(dict(fold=fold, identities=identities, candidates=["stop", *names],
                                   scores=sampled.tolist()))
        print(f"R1 fold {fold}: {sum(len(record[2]) for record in records)} cumulative candidate windows", flush=True)
    if expected:
        raise ValueError("unmatched R1 risk windows")
    tick = time.perf_counter()
    rankers, fixed, scales = trial.fit_utility(records)
    timings["ranker_fit_s"] += time.perf_counter() - tick
    return rankers, fixed, scales, scores, fits


def score_choices(atlas_root, registered, raw, rankers, fixed, timings):
    old = defaultdict(list)
    for row in raw["rows"]:
        old[(*controls._case_key(row), row["query"])].append(row)
    layouts = {(*controls._case_key(layout["record"]), layout["query"]): layout for layout in raw["layouts"]}
    rows = []
    for case, archive in registered:
        if case["track"] == "train":
            continue
        observed, _ = project(atlas_root, case, archive, timings)
        for q in observed.queries:
            if not q.starts:
                continue
            key = (*controls._case_key(case), q.task.id)
            archived, layout = old.pop(key), layouts[key]
            indices, _, context, features = trial.observed_inputs(observed, q)
            selected, swapped = trial.decisions(observed, q, indices, context, features, rankers, fixed, timings)
            if (q.starts != tuple(row["origin"] for row in archived) or swapped != layout["swapped_query"]
                    or q.task.hash != layout["task_sha256"] or list(q.bound.atom_indices) != layout["target_atoms"]
                    or dict(zip((c.name for c in q.candidates), q.maps, strict=True)) != layout["candidate_mapping_sha256"]):
                raise ValueError("development window or operator mapping changed")
            names = ["stop", *(c.name for c in q.candidates)]
            for i, row in enumerate(archived):
                decisions = {policy: names[selected[policy][i] + 1] for policy in deployment.POLICIES
                             if policy != "target_stream"}
                bank = row["candidate_scores"][VARIANT]
                values = {policy: float(np.mean(bank[name])) for policy, name in decisions.items()}
                values.update(target=float(np.mean(bank["stop"])), hgb_ema_rms3=row["scores"]["hgb_ema_rms3"],
                              frozen_learned=row["scores"][f"{VARIANT}_learned_rank"],
                              train_climatology=row["scores"]["train_climatology"],
                              target_history_var=row["scores"]["target_history_var"])
                fields = (*trial.extension.KEY_FIELDS, "query", "family", "kind", "origin", "event_lead")
                rows.append(dict({name: row[name] for name in fields}, choices=decisions, scores=values,
                                 candidate_scores={VARIANT: bank}))
    if old:
        raise ValueError("not every frozen development window was scored")
    return rows


def summarize(rows):
    table = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    pairs = {}
    for track, groups in table.items():
        scores = groups["T04"]
        n = scores["target"]["clusters"]
        draw = rng.integers(n, size=(5000, n))
        pairs[track] = {}
        for arm in ("learned_rank", "learned_stop", "fixed_by_kind"):
            for ref in ("target", "task_swap", "frozen_learned", "hgb_ema_rms3", "target_history_var"):
                diff = np.asarray(scores[arm]["cluster_scores"]) - scores[ref]["cluster_scores"]
                pairs[track][f"{arm}-{ref}"] = dict(mean=float(diff.mean()),
                                                    ci95=np.quantile(diff[draw].mean(axis=1), (.025, .975)).tolist())
        pairs[track]["learned_stop_choice_count"] = dict(Counter(r["choices"]["learned_stop"] for r in rows if r["track"] == track))
    return dict(scores=table, paired=pairs)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "selector", "r3-registry", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{suffix}") for name, suffix in (("config", "config.json"),
        ("fit", "fit.json"), ("raw", "raw.json.gz"), ("replay", "replay.json"), ("summary", "summary.json"),
        ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    cases, _, previous, parents = precision.load_protocol(args)
    registered = list(cases)
    config, checkpoint, _, training, _ = load_checkpoint(args.selector)
    _, deployment_fit, _, _, _ = load_checkpoint(args.source)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    files = (*config["code_sha256"], "scripts/v2_benchmark_atlas_context_rolling.py",
             "scripts/v2_benchmark_atlas_context_precision.py", "scripts/v2_benchmark_atlas_passage.py",
             "scripts/v2_benchmark_atlas_passage_projector.py", "scripts/v2_benchmark_atlas_contact_memory.py",
             "scripts/v2_benchmark_atlas_contact_volatility.py", "prism/v2/volatility_memory.py", "prism/v2/passage_training.py")
    config = dict(config, schema="prism-atlas-t04-rolling-utility-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files},
        rolling_utility=dict(train="five registered R1 complements", variant=VARIANT,
            passage=PASSAGE_OPTIONS, volatility=VOLATILITY_OPTIONS, paths_per_seed=MORE,
            comparison="same frozen deployment dynamics; reroute fixed candidate bank with newly fitted utilities"))
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    start, timings = time.perf_counter(), defaultdict(float)
    try:
        rankers, fixed, scales, utility, folds = crossfit(atlas_root, registered, config, checkpoint,
                                                         training["training"], timings)
        scores = score_choices(atlas_root, registered, previous, rankers, fixed, timings)
        coverage._write(paths["fit"], dict(config_sha256=digest, crossfit=folds, fixed=fixed, scales=scales,
            rankers=trial.ranker_artifact(rankers), models={VARIANT: deployment_fit["models"][VARIANT]}))
        saved = json.loads(paths["fit"].read_bytes())
        cohort = dict(cases=[case for case, _ in registered])
        replay = deployment.replay(atlas_root, cohort, scores, previous["layouts"], saved["models"], config,
                                  restore_ranker(saved["rankers"]["learned"]), saved["fixed"])
        fit_sha = coverage._digest(paths["fit"])
        coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_sha, failures=[], results=replay))
        with paths["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(training=utility, rows=scores), separators=(",", ":"), allow_nan=False).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_sha, failures=[],
            raw_sha256=coverage._digest(paths["raw"]), replay_sha256=coverage._digest(paths["replay"]),
            elapsed_s=time.perf_counter() - start, timings_s=dict(timings), **summarize(scores)))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    print(paths["summary"], coverage._digest(paths["summary"]), f"{len(scores)} registered T04 windows", flush=True)


if __name__ == "__main__":
    main()
