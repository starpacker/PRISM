"""Evaluate first-passage rollouts with an extra causal volatility state."""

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

from prism.v2.volatility_memory import VolatilityMemory, fit_volatility_noise
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_passage import EVENT_LEADS, TEMPERATURE, evaluate, load_r3_scores, replay, report, training_windows
from scripts.v2_benchmark_atlas_passage_projector import load_scalar_trial
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from scripts.v2_replay_atlas_context import restore_model


SEED = 20261210
PAIRS = 24
MAXITER = 40
ARMS = ("refit_constant", "prefix_volatility", "rolling_volatility")


def restored_models(state, diagnostic):
    result = {name: restore_model(dict(model, decay=model["decays"][0]), model["ridge"])
              for name, model in state.items()}
    for name in ("prefix_volatility", "rolling_volatility"):
        result[name] = VolatilityMemory(result["path_passage_a"], tuple(diagnostic[name]["coefficients"]),
                                        diagnostic["reference_power"], name == "rolling_volatility")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--r3-registry", type=Path, required=True)
    parser.add_argument("--r3-scores", type=Path, required=True)
    parser.add_argument("--passage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-seed", type=int, default=SEED, help="training innovations, with scoring seeds kept fixed")
    args = parser.parse_args()
    if args.fit_seed < 0:
        parser.error("--fit-seed must be nonnegative")
    paths = {name: args.out.with_suffix(f".{ext}") for name, ext in (("config", "config.json"),
        ("fit", "fit.json"), ("raw", "raw.json.gz"), ("summary", "summary.json"),
        ("replay", "replay.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    parent, _, _, prior, checkpoint = load_checkpoint(args.source)
    lock, saved, registry = load_registry(args.r3_registry, checkpoint)
    r3_rows, r3 = load_r3_scores(args.r3_scores, registry, checkpoint)
    scalar, scalar_rows, passage = load_scalar_trial(args.passage, {**checkpoint, **registry, **r3})
    cohort, archive, reference, parents = context.load_inputs()
    context.add_direct_comparator(reference, parents)
    if parent["parents"] != parents or lock["parents"] != parents:
        raise ValueError("volatility comparison cohort changed")
    cohort["cases"] += lock["cases"]
    archive["rows"] += saved["rows"]
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    code = dict.fromkeys((*parent["code_sha256"], "scripts/v2_benchmark_atlas_contact_volatility.py",
        "scripts/v2_benchmark_atlas_passage.py", "scripts/v2_benchmark_atlas_passage_projector.py",
        "scripts/v2_benchmark_atlas_contact_memory.py", "scripts/v2_benchmark_atlas_r3_scores.py",
        "prism/v2/passage_training.py", "prism/v2/volatility_memory.py", "prism/v2/state_dependent_noise.py"))
    config = dict(schema="prism-atlas-t04-volatility-memory-v1", parents=parents,
        checkpoints={**checkpoint, **registry, **r3, **passage}, code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={f: coverage._digest(coverage.ROOT / f) for f in code},
        stride_ns=parent["stride_ns"], W_ns=parent["W_ns"], prediction_ns=parent["prediction_ns"],
        rollout_seeds=parent["rollout_seeds"], samples=parent["samples"], persistent_scalars={
            "path_passage_a": 2, "refit_constant": 2, "prefix_volatility": 3, "rolling_volatility": 3},
        metric="frozen 5 ns strict T04 passage Brier and diagnostic distance CRPS",
        train=dict(track="only R1 risk windows", warm_start="path_passage_a", parameters="noise shift and power slope",
            reference_power="median normalized squared increment in training prefixes", memory_decay="same fixed decay as slow state",
            drift="original path-passage A", path_leads=memory.LEADS, event_leads=EVENT_LEADS,
            temperature=TEMPERATURE, independent_pairs=PAIRS, seed=args.fit_seed, maxiter=MAXITER),
        comparison="same training ensemble and drift; constant refit versus fixed prefix power versus rolling generated power")
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    timings = defaultdict(float)
    start = time.perf_counter()
    try:
        dynamics = {name: scalar["dynamics"][name] for name in ("target_stream", "path_passage_a")}
        state = dynamics["path_passage_a"]
        base = restore_model(dict(state, decay=state["decays"][0]), state["ridge"])
        data, training = training_windows(memory.contact_cases(atlas_root, cohort, archive, training=True, timings=timings))
        if Counter(r["kind"] for r in training) != {"formation": 831, "break": 489}:
            raise ValueError("the R1 registered risk sets differ")
        tick = time.perf_counter()
        fitted, trace = fit_volatility_noise(base, *data, log_threshold=np.log(coverage.CONTACT_NM),
            path_leads=memory.LEADS, event_leads=EVENT_LEADS, temperature=TEMPERATURE, pairs=PAIRS,
            seed=args.fit_seed, maxiter=MAXITER)
        timings["fit_volatility_arms_s"] = time.perf_counter() - tick
        print(trace, flush=True)
        dynamics["refit_constant"] = memory.serialized_state(fitted["refit_constant"])
        models = restored_models(dynamics, trace)
        rows, parity = evaluate(memory.contact_cases(atlas_root, cohort, archive, training=False, timings=timings),
                                [*prior["rows"], *r3_rows], models, timings)
        expected = {controls._window_key(row): row for row in scalar_rows}
        for row in rows:
            key = controls._window_key(row)
            if row["seeded_cumulative"]["path_passage_a"] != expected.pop(key)["seeded_cumulative"]["path_passage_a"]:
                raise ValueError("volatility baseline does not reproduce the standalone passage scores")
        if expected:
            raise ValueError("volatility scoring missed a passage window")
        comparisons = [(arm, other) for arm in ARMS for other in ("path_passage_a", "target_history_var", "direct_hgb")]
        comparisons += [("prefix_volatility", "refit_constant"), ("rolling_volatility", "refit_constant"),
                        ("rolling_volatility", "prefix_volatility")]
        stats = report(rows, names=tuple(models), comparisons=comparisons)
        coverage._write(paths["fit"], dict(config_sha256=digest, dynamics=dynamics, volatility=trace))
        saved = json.loads(paths["fit"].read_bytes())
        evidence = replay(atlas_root, cohort["cases"], rows, config, restored_models(saved["dynamics"], saved["volatility"]))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(training=training, rows=rows), separators=(",", ":"), allow_nan=False).encode())
    fit_hash = coverage._digest(paths["fit"])
    coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=evidence))
    coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
        replay_sha256=coverage._digest(paths["replay"]), elapsed_s=time.perf_counter() - start, failures=[],
        target_score_max_delta=parity, timings_s=dict(timings), **stats))
    print(paths["summary"], coverage._digest(paths["summary"]), f"{len(rows)} scored, {len(evidence)} prefixes replayed")


if __name__ == "__main__":
    main()
