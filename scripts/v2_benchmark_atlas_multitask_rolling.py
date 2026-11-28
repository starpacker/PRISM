"""Cross-fit the shared ATLAS selector with the registered T04 rolling memory."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2 import dynamics
from prism.v2.passage_training import transfer_scalar_refinement
from prism.v2.rollout_training import validate_scalar_base
from prism.v2.volatility_memory import VolatilityMemory
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model

TARGET = "distance:target"


def rebase_scalar(source, coordinate_system):
    """Express a physical scalar recurrence in a new normalization, retaining its paths."""
    validate_scalar_base(source)
    validate_scalar_base(coordinate_system)
    if source.observed_frames != coordinate_system.observed_frames or source.decay != coordinate_system.decay:
        raise ValueError("rebasing requires common history and decay")
    old, new = source.transition, coordinate_system.transition
    coef = old.coef.copy()
    intercept = (1 - coef[:-1, 0].sum()) * (old.mean - new.mean) + old.scale * coef[-1]
    coef[-1] = intercept / new.scale
    noise = old.noise * (old.scale / new.scale)
    return replace(coordinate_system, transition=replace(new, coef=coef, noise=noise))


def restore_route(state, ridge):
    model = restore_model(state, ridge)
    if "volatility" in state:
        volatility = state["volatility"]
        model = VolatilityMemory(model, tuple(volatility["coefficients"]), volatility["reference_power"],
                                 volatility["rolling"])
    return model


def bind_rolling(joint_states, rolling_scalar):
    """Transfer physical drift and innovation ratios to pool-specific coupled routes."""
    scalar = restore_route(rolling_scalar, controls.RIDGE)
    if not isinstance(scalar, VolatilityMemory) or not scalar.rolling:
        raise ValueError("a fitted rolling target is required")
    warm = restore_model(joint_states[TARGET], controls.RIDGE)
    rebased = rebase_scalar(scalar.base, warm)
    states = dict(joint_states)
    for name, state in joint_states.items():
        if not name.startswith("distance:") or name == TARGET:
            continue
        model = transfer_scalar_refinement(warm, rebased, restore_model(state, controls.RIDGE))
        route = scalar.transfer_to(model)
        saved = trial.dynamics_artifact({tuple(name.split(":")): model}, {name: state["training_windows"]}, {})[name]
        saved.update(volatility=dict(coefficients=route.coefficients, reference_power=route.reference_power,
                     rolling=route.rolling), persistent_scalars=route.cached_scalars)
        states[name] = saved
    states[TARGET] = rolling_scalar
    return states


def read_trial(prefix, schema):
    files = {k: prefix.with_suffix(f".{ext}") for k, ext in (("config", "config.json"), ("fit", "fit.json"),
             ("raw", "raw.json.gz"), ("replay", "replay.json"), ("summary", "summary.json"))}
    config, fit, summary = (json.loads(files[k].read_bytes()) for k in ("config", "fit", "summary"))
    hashes = {k: coverage._digest(p) for k, p in files.items()}
    if (config["schema"] != schema or summary["failures"] or fit["config_sha256"] != hashes["config"]
            or any(summary[k + "_sha256"] != hashes[k] for k in files if k != "summary")):
        raise ValueError(f"source archive changed: {prefix}")
    for name, digest in config["parents"].items():
        if coverage._digest(coverage.ROOT / name) != digest:
            raise ValueError(f"source provenance changed: {name}")
    with gzip.open(files["raw"], "rt") as stream:
        archive = json.load(stream)
    return config, fit, archive, {str(p): hashes[k] for k, p in files.items()}


def verify_fold(source, rolling, roles, fold, cases):
    held = sorted(cluster for cluster, f in roles.items() if f == fold)
    if held != source["held_clusters"] or held != rolling["held_clusters"]:
        raise ValueError("rolling and pool dynamics used different training complements")
    expected = {}
    for case, local, _ in cases:
        if case["track"] != "train" or roles[case["cluster"]] == fold:
            continue
        if case["replica"] != 1:
            raise ValueError("only R1 may contribute training labels")
        for description, measured in zip(case["queries"], local["queries"], strict=True):
            if description["family"] == "T04":
                for w in measured["risk_windows"]:
                    key = (*controls._case_key(case), measured["task_id"], w["start"])
                    expected[key] = w["event_lead"]
    evidence = rolling["training_risk_windows"]
    actual = {controls._window_key(row): row["event_lead"] for row in evidence}
    if expected != actual or len(actual) != len(evidence):
        raise ValueError("rolling target training differs from the original R1 complement")
    return dict(held_clusters=held, training_risk_windows=len(actual),
                fit_clusters=sorted(set(roles) - set(held)), training_events=sum(x is not None for x in actual.values()))


def crossfit(projected, folds, cases, original, rolling_fit, joint_banks, rolling_banks, protocol, timings):
    old = {controls._window_key(row): (b["fold"], b["candidates"], np.asarray(scores))
           for b in joint_banks for row, scores in zip(b["identities"], b["candidate_scores_seeded"], strict=True)}
    labels = {controls._window_key(row): (b["fold"], score[0])
              for b in rolling_banks for row, score in zip(b["identities"], b["scores"], strict=True)}
    records, rows, states = [], [], {}
    for fold in sorted(set(folds.values())):
        key = str(fold)
        source = original["folds"][key]
        rolling = rolling_fit["crossfit"][key]
        audit = verify_fold(source, rolling, folds, fold, cases)
        bound = bind_rolling(source["dynamics"], rolling["models"][TARGET])
        states[key] = dict(dynamics=bound, **audit)
        models = {tuple(name.split(":")): restore_route(v, controls.RIDGE) for name, v in bound.items()}
        for shared in projected:
            case = shared.projected
            if folds[case.metadata["cluster"]] != fold:
                continue
            for q in joint.batches(shared):
                target, values, static, full = joint.projection_inputs(case, q)
                seeds, blocks = joint.seeds_and_blocks(q.family, protocol, training=True)
                identities, scores = trial.measure(case, q, models, target, values, timings, seeds=seeds,
                                                   sample_blocks=blocks, operator_conditioned=True)
                names = [c.name for c in shared.bank]
                for identity, bank in zip(identities, scores, strict=True):
                    window = controls._window_key(identity)
                    orig_fold, candidates, warm_scores = old.pop(window)
                    if fold != orig_fold or candidates != names:
                        raise ValueError("matched training bank or fold changed")
                    if q.family == "T04":
                        local_fold, exact = labels[window]
                        if local_fold != fold or not np.array_equal(bank[0], exact):
                            raise ValueError("rolling target score differs from its independent held-fold baseline")
                    elif not np.array_equal(bank, warm_scores):
                        raise ValueError("unchanged family has different seeded utilities")
                means = scores.mean(axis=-1)
                records.append((case, q, identities, static, full, means[:, :1]-means[:, 1:]))
                rows.append(dict(fold=fold, candidates=names, identities=identities, candidate_scores_seeded=scores.tolist()))
        print(f"R1 fold {fold}, {sum(len(b['identities']) for b in rows)} cumulative task windows", flush=True)
    if old:
        raise ValueError("missing matched held-fold task windows")
    tick = time.perf_counter()
    rankers, _, scales = trial.fit_utility(records)
    specialists = {family: trial.fit_utility([r for r in records if r[1].family == family])[0]["learned"]
                   for family in joint.FAMILIES}
    timings["fit_rankers_s"] += time.perf_counter()-tick
    return rankers | specialists, scales, states, rows


def compare_rows(rows, prior_rows, earlier):
    for row in rows:
        key = controls._window_key(row)
        old = prior_rows.pop(key)
        family = row["family"]
        if row["trials"] != old["trials"] or row.get("event_lead") != old.get("event_lead"):
            raise ValueError("unpaired native task or label")
        bank = np.asarray(row["candidate_scores"])
        if family == "T04":
            exact = earlier[key]["candidate_scores"]["rolling_a"]["stop"]
            if not np.array_equal(bank[0], exact):
                raise ValueError("rolling target differs from its original development score")
        elif not np.array_equal(bank, old["candidate_scores"]):
            raise ValueError("unchanged development dynamics have different candidate scores")
        policy = f"from_{family}"
        frozen_index = old["choices"][policy]
        row["parent_choice"] = frozen_index
        row["scores"]["frozen_rank_same_dynamics"] = float(bank[frozen_index+1].mean())
        row["scores"]["warm_rank"] = old["scores"][policy]
        if family == "T04":
            row["scores"]["local_bank_rolling_rank"] = earlier[key]["scores"]["rolling_a_learned_rank"]
    return rows


def comparisons(rows, summary):
    paired = {}
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    for role, families in summary["scores"].items():
        for family in joint.FAMILIES:
            scores = families[family]
            policy = f"from_{family}"
            paired_group = paired.setdefault(role, {}).setdefault(family, {})
            base = np.asarray(scores[policy]["cluster_scores"])
            draws = rng.integers(len(base), size=(5000, len(base)))
            for other in ("frozen_rank_same_dynamics", "warm_rank", "local_bank_rolling_rank"):
                if other in scores:
                    delta = base - scores[other]["cluster_scores"]
                    paired_group[policy+"-"+other] = dict(mean=float(delta.mean()),
                        ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
            group = [r for r in rows if r["track"] == role and r["family"] == family]
            paired_group["reranked_windows"] = sum(r["parent_choice"] != r["choices"][policy] for r in group)
    return paired


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "protocol", "contact-reference", "source", "rolling", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    out = {k: args.out.with_suffix(f".{ext}") for k, ext in (("config", "config.json"), ("fit", "fit.json"),
           ("raw", "raw.json.gz"), ("replay", "replay.json"), ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in out.values()):
        raise FileExistsError(args.out)
    cases, protocol, folds, registry, parents, earlier = joint.load_inputs(args)
    parent, fit, raw, source_hashes = read_trial(args.source, "prism-atlas-matched-task-rollout-v1")
    roll, roll_fit, roll_raw, rolling_hashes = read_trial(args.rolling, "prism-atlas-t04-rolling-utility-v1")
    if (parent["parents"] != parents or parent["training_cluster_folds"] != folds
            or roll["training_cluster_folds"] != folds or not roll["rolling_utility"]
            or roll_fit["models"]["rolling_a"][TARGET] != json.loads(
                args.contact_reference.with_suffix(".fit.json").read_bytes())["models"]["rolling_a"][TARGET]):
        raise ValueError("source protocols do not share the registered folds and final target")
    files = (*parent["code_sha256"], "scripts/v2_benchmark_atlas_multitask_rolling.py", "prism/v2/passage_training.py",
             "prism/v2/rollout_training.py", "prism/v2/volatility_memory.py")
    cfg = dict(parent, schema="prism-atlas-multitask-rolling-utility-v1", parents=parents | source_hashes | rolling_hashes,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={s: coverage._digest(coverage.ROOT/s) for s in files}, workers=args.workers,
        correction="R1 scalar path+passage A and rolling-noise A. Convert affine recurrence to the pool normalization "
                   "and transfer the complete drift and raw innovation ratio into its T04 coupled routes. Reject instability.",
        ranker_comparison="retain registered matched R1 windows and physical features; new and frozen choices score the same bank",
        excluded_from_fit=["validation_replica", "validation_replica_3", "validation_protein", "confirmation"])
    coverage._write(out["config"], cfg)
    digest = coverage._digest(out["config"])
    tick = time.perf_counter()
    train, dev = defaultdict(float), defaultdict(float)
    print(out["config"], digest, flush=True)
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])

    def inputs(is_training):
        return ((root, case, local, protocol, reg) for case, local, reg in cases if (case["track"] == "train") == is_training)

    try:
        projected = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared, duration in pool.map(joint.project_case, inputs(True)):
                projected.append(shared)
                train["native_projection_worker_s"] += duration
        rankers, scales, states, training = crossfit(projected, folds, cases, fit, roll_fit, raw["training"],
                                                      roll_raw["training"], protocol, train)
        count = Counter(r["family"] for block in training for r in block["identities"])
        if count != {f: registry["train"]["common_origins"] for f in joint.FAMILIES}:
            raise ValueError("incomplete cross-fitting denominator")
        bound = bind_rolling(fit["models"], roll_fit["models"]["rolling_a"][TARGET])
        archived = dict(config_sha256=digest, folds=states, models=bound, var=fit["var"],
                        rankers=trial.ranker_artifact(rankers), climatology=fit["climatology"], utility_scales=scales)
        coverage._write(out["fit"], archived)
        models = {tuple(k.split(":")): restore_route(v, controls.RIDGE) for k, v in bound.items()}
        var = {k: dynamics.TokenDynamics(v["history"], *(np.asarray(v[n]) for n in ("mean", "scale", "coef", "noise")),
                                        ridge=v["ridge"]) for k, v in fit["var"].items()}
        climate = {k: np.asarray(v) for k,v in fit["climatology"].items()}
        prior = {controls._window_key(r): r for r in raw["rows"]}
        prior_layouts = {controls._case_key(layout["record"]): layout for layout in raw["layouts"]}
        rows, layouts = [], {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared, duration in pool.map(joint.project_case, inputs(False)):
                dev["native_projection_worker_s"] += duration
                key = controls._case_key(shared.projected.metadata)
                layout = layouts[key] = joint.case_layout(shared)
                if json.loads(json.dumps(layout)) != prior_layouts.pop(key):
                    raise ValueError("development candidate geometry differs from the frozen pool")
                scored = joint.evaluate_case(shared, models, var, rankers, climate, protocol, earlier, dev)
                rows.extend(compare_rows(scored, prior, earlier))
        if prior or prior_layouts:
            raise ValueError("development scoring missed source cases or windows")
        summary = joint.summarize(rows, layouts, registry)
        paired = comparisons(rows, summary)
        replay = joint.replay(root, cases, rows, layouts, json.loads(out["fit"].read_bytes()), protocol, model_loader=restore_route)
        fit_hash = coverage._digest(out["fit"])
        coverage._write(out["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=replay))
        with out["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(layouts=list(layouts.values()), rows=rows, training=training),
                                    allow_nan=False, separators=(",", ":")).encode())
        coverage._write(out["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(out["raw"]),
            replay_sha256=coverage._digest(out["replay"]), elapsed_s=time.perf_counter()-tick, failures=[], training=count,
            timings_s=dict(train=train, development=dev), reranking=paired, **summary))
    except Exception:
        coverage._write(out["failure"], dict(config_sha256=digest, elapsed_s=time.perf_counter()-tick, error=traceback.format_exc(),
                                             timings_s=dict(train=train, development=dev)))
        raise
    print(out["summary"], len(rows), "matched development task windows", flush=True)


if __name__ == "__main__":
    main()
