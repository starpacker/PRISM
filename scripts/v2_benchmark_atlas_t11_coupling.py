"""Replay a stability-limited T11 scalar correction through the frozen Projector."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2.passage_training import mix_scalar_refinement, transfer_scalar_refinement
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_t11_memory as memory
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model, restore_ranker


CAP = .9999
FRACTIONS = (1., .75, .5, .25, 0.)
VARIANTS = ("onset_a", "onset_b")
TARGET = ("gyration", "target")


def spectral_radius(model):
    d = model.transition.mean.size
    coef = model.transition.coef
    drift = np.block([[np.eye(d)*model.decay, np.eye(d)*(1-model.decay)], [coef[:d].T, coef[d:2*d].T]])
    return float(np.max(np.abs(np.linalg.eigvals(drift))))


def stable_routes(base, source):
    audits = []
    for fraction in FRACTIONS:
        scalar = mix_scalar_refinement(base[TARGET], source, fraction)
        models = {TARGET: scalar}
        rejected = {}
        for key, model in base.items():
            if key == TARGET:
                continue
            try:
                models[key] = transfer_scalar_refinement(base[TARGET], scalar, model)
            except ValueError as exc:
                if str(exc) != "transferring the scalar refinement makes the coupled drift unstable":
                    raise
                rejected[":".join(key)] = str(exc)
        radii = {":".join(key): spectral_radius(model) for key, model in models.items()}
        audits.append(dict(fraction=fraction, radii=radii, unstable=rejected))
        if not rejected and max(radii.values()) <= CAP:
            return models, audits
    raise ValueError("no common correction satisfies the registered radius cap")


def reroute(shared, rankers, models, protocol, original, timings):
    case = shared.projected
    selection = joint.predict_choices(shared, rankers)
    rows = []
    for q in joint.batches(shared):
        if q.family != "T11":
            continue
        target, context, _, _ = joint.projection_inputs(case, q)
        seeds, blocks = joint.seeds_and_blocks(q.family, protocol)
        measured, bank = trial.measure(case, q, models, target, context, timings, seeds=seeds,
                                       sample_blocks=blocks, operator_conditioned=True)
        for i, row in enumerate(measured):
            old = original[controls._window_key(row)]
            chosen = joint.selection_for(q.family, selection[row["origin"]], shared.fixed)
            if chosen != old["choices"] or row["event_lead"] != old["event_lead"]:
                raise ValueError("coupled refinement changed a learned choice or evaluation label")
            by_seed = {arm: bank[i, index+1].tolist() for arm, index in chosen.items()}
            by_seed["target_history_var"] = old["seeded"]["target_history_var"]
            scores = {arm: float(np.mean(values)) for arm, values in by_seed.items()}
            scores.update((arm, old["scores"][arm]) for arm in ("persistence", "train_climatology", "target_history_var"))
            scores.update(warm_target=old["scores"]["target_stream"], warm_context=old["scores"]["from_T11"])
            rows.append(dict(old, choices=chosen, seeded=by_seed, scores=scores, candidate_scores=bank[i].tolist()))
    return rows


def report(rows, *, pure):
    records = [dict(r, scores=dict(r["scores"], full_scalar=pure[controls._window_key(r)]["full_scalar"])) for r in rows]
    scores = controls.summarize(records)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired = {}
    for track, families in scores.items():
        arms = families["T11"]
        n = arms["target_stream"]["clusters"]
        draws = rng.integers(n, size=(5000, n))
        paired[track] = {}
        for arm, against in (("from_T11", "target_stream"), ("from_T11", "from_T02"), ("from_T11", "from_T04"),
                             ("from_T11", "warm_context"), ("target_stream", "warm_target"),
                             ("target_stream", "full_scalar"), ("from_T11", "target_history_var")):
            diff = np.asarray(arms[arm]["cluster_scores"]) - arms[against]["cluster_scores"]
            paired[track][f"{arm}-{against}"] = dict(mean=float(diff.mean()),
                ci95=np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist())
    return dict(scores=scores, paired=paired)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("selector", "r3-registry", "protocol", "contact-reference", "source", "refinement", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    out = {key: args.out.with_suffix(f".{ext}") for key, ext in (("config", "config.json"), ("fit", "fit.json"),
           ("raw", "raw.json.gz"), ("replay", "replay.json"), ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in out.values()):
        raise FileExistsError(args.out)
    cases, protocol, _, registry, parents, _ = joint.load_inputs(args)
    _, prior, prior_hashes = memory.load_checkpoint(args, parents)
    pure_paths = {k: args.refinement.with_suffix(f".{k}.json"+(".gz" if k == "raw" else ""))
                  for k in ("config", "fit", "raw", "summary", "replay")}
    pure_config, pure_fit, pure_summary = (json.loads(pure_paths[k].read_bytes()) for k in ("config", "fit", "summary"))
    if (pure_config["parents"] != parents | prior_hashes or pure_summary["failures"]
            or any(pure_summary[k+"_sha256"] != coverage._digest(v) for k, v in pure_paths.items() if k != "summary")):
        raise ValueError("the T11 scalar correction and its parent changed")
    base_fit = json.loads(args.source.with_suffix(".fit.json").read_bytes())
    base = {tuple(key.split(":")): restore_model(value, controls.RIDGE) for key, value in base_fit["models"].items()
            if key.startswith("gyration:")}
    rankers = {key: restore_ranker(value) for key, value in base_fit["rankers"].items()}
    files = ("scripts/v2_benchmark_atlas_t11_coupling.py", "scripts/v2_benchmark_atlas_t11_memory.py",
             "scripts/v2_benchmark_atlas_multitask.py", "scripts/v2_benchmark_atlas_context.py",
             "prism/v2/passage_training.py", "prism/v2/context_projector.py")
    coverage._write(out["config"], dict(schema="prism-atlas-t11-stable-coupling-v1", parents=parents | prior_hashes | {
        str(v): coverage._digest(v) for v in pure_paths.values()}, code_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), code_sha256={k: coverage._digest(coverage.ROOT/k) for k in files},
        criterion=dict(grid=FRACTIONS, spectral_radius_max=CAP, choice="largest grid fraction admitted by every target and auxiliary route"),
        policy="frozen T11 and swapped choices; same normalized target correction for pure and coupled histories",
        variants=VARIANTS, seeds=protocol["seeds"], samples=protocol["rollout_samples"], metric=protocol["metric"], workers=args.workers))
    digest = coverage._digest(out["config"])
    print(out["config"], digest, flush=True)
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    start, timings = time.perf_counter(), defaultdict(float)
    try:
        trials = {name: stable_routes(base, restore_model(pure_fit["models"][f"gyration:{name}"], controls.RIDGE))
                  for name in VARIANTS}
        counts = {key: base_fit["models"][key]["training_windows"] for key in base_fit["models"] if key.startswith("gyration:")}
        saved = {name: dict(audit=audit, models=base_fit["models"] | trial.dynamics_artifact(routes, counts, {}))
                 for name, (routes, audit) in trials.items()}
        coverage._write(out["fit"], dict(config_sha256=digest, variants=saved, rankers=base_fit["rankers"], var=base_fit["var"]))
        with gzip.open(args.source.with_suffix(".raw.json.gz"), "rt") as f:
            original = json.load(f)
        layouts = {controls._case_key(row["record"]): row for row in original["layouts"]}
        with gzip.open(pure_paths["raw"], "rt") as f:
            pure = {controls._window_key(r): r for r in json.load(f)}
        rows = {name: [] for name in VARIANTS}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared, duration in pool.map(joint.project_case, ((root, case, local, protocol, reg) for case, local, reg in cases
                                                                 if case["track"] != "train")):
                timings["projection_worker_s"] += duration
                for name, (routes, _) in trials.items():
                    rows[name].extend(reroute(shared, rankers, routes, protocol, prior, timings))
        if any(len(v) != len(prior) or {controls._window_key(r) for r in v} != prior.keys() for v in rows.values()):
            raise ValueError("stable transfer did not cover all registered T11 windows")
        unaffected = [r for r in original["rows"] if r["family"] != "T11"]
        restored = json.loads(out["fit"].read_bytes())
        replay = {name: joint.replay(root, cases, unaffected+v, layouts, dict(restored, **restored["variants"][name]), protocol)
                  for name, v in rows.items()}
        states = {name: report(v, pure={key: {"full_scalar": row["scores"][name]} for key, row in pure.items()})
                  for name, v in rows.items()}
        coverage._write(out["replay"], dict(config_sha256=digest, fit_sha256=coverage._digest(out["fit"]),
                                              results=replay, failures=[]))
        with out["raw"].open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
        coverage._write(out["summary"], dict(config_sha256=digest, fit_sha256=coverage._digest(out["fit"]),
            raw_sha256=coverage._digest(out["raw"]), replay_sha256=coverage._digest(out["replay"]), failures=[],
            elapsed_s=time.perf_counter()-start, timings_s=dict(timings), tracks=registry, variants=states))
    except Exception:
        coverage._write(out["failure"], dict(config_sha256=digest, error=traceback.format_exc(),
                                                elapsed_s=time.perf_counter()-start, timings_s=dict(timings)))
        raise
    print(out["summary"], coverage._digest(out["summary"]), len(prior), "matched T11 origins for each seed", flush=True)


if __name__ == "__main__":
    main()
