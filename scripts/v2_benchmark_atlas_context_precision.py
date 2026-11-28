"""Measure T04 candidate headroom at nested path counts on frozen development windows."""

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
from prism.v2.labels import label_future
from prism.v2.volatility_memory import VolatilityMemory
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import BASE, MORE, load_checkpoint, stability_counts
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from scripts.v2_replay_atlas_context import restore_model


VARIANT = "rolling_a"
POLICIES = ("learned_rank", "task_swap", "fixed_by_kind", "learned_stop")


def load_protocol(args):
    source, fit, summary, raw, digests = load_checkpoint(args.source)
    replay = args.source.with_suffix(".replay.json")
    digests[str(replay)] = coverage._digest(replay)
    if "volatility_transfer" not in source or summary["replay_sha256"] != digests[str(replay)]:
        raise ValueError("the parent must be the verified coupled volatility experiment")
    selector, _, _, _, checkpoint = load_checkpoint(args.selector)
    r3, r3_labels, registry = load_registry(args.r3_registry, checkpoint)
    cohort, labels, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    if (parents != source["parents"] or parents != selector["parents"] or parents != r3["parents"]
            or any(source["checkpoints"].get(key) != digest for key, digest in (checkpoint | registry).items())):
        raise ValueError("selector, cohort or R3 registration differs from the scored parent")
    cases = zip(cohort["cases"] + r3["cases"], labels["rows"] + r3_labels["rows"], strict=True)
    models = {tuple(key.split(":")): VolatilityMemory(restore_model(state, source["dynamics_ridge"]),
              **state["volatility"]) for key, state in fit["models"][VARIANT].items()}
    return cases, models, raw, parents | checkpoint | registry | digests


def measure(atlas_root, cases, models, raw, timings):
    previous = defaultdict(list)
    for row in raw["rows"]:
        previous[(*controls._case_key(row), row["query"])].append(row)
    layouts = {(*controls._case_key(layout["record"]), layout["query"]): layout for layout in raw["layouts"]}
    outcomes, diagnostics = [], defaultdict(Counter)
    max_delta = 0.0
    for case, labels in cases:
        if case["track"] == "train":
            continue
        tick = time.perf_counter()
        queries = dict(case, queries=[q for q in case["queries"] if q["family"] == "T04"])
        frozen = dict(labels, queries=[q for q in labels["queries"] if q["family"] == "T04"])
        observed = trial.project_case(atlas_root, queries, frozen, expanded_context=True)
        timings["real_geometry_s"] += time.perf_counter() - tick
        for q in observed.queries:
            if not q.starts:
                continue
            key = (*controls._case_key(case), q.task.id)
            source, layout = previous.pop(key), layouts.pop(key)
            names = ["stop", *(candidate.name for candidate in q.candidates)]
            typed = np.r_[-1, candidate_indices(q.candidates, "typed")]
            full = np.arange(-1, len(q.candidates))
            if (tuple(row["origin"] for row in source) != q.starts or q.task.hash != layout["task_sha256"]
                    or list(q.bound.atom_indices) != layout["target_atoms"]
                    or {c.name: list(c.atoms) for c in q.candidates} != layout["candidate_atoms"]
                    or dict(zip(names[1:], q.maps, strict=True)) != layout["candidate_mapping_sha256"]):
                raise ValueError("window sequence or atom mapping changed")
            _, target, context, _ = trial.observed_inputs(observed, q)
            labels = [label_future(q.task, q.target, origin) for origin in q.starts]
            if any(row["event_lead"] != (label.event_frame - label.start if label.event else None)
                   for row, label in zip(source, labels, strict=True)):
                raise ValueError("event confirmation changed")
            per_seed = {BASE: [], MORE: []}
            for stop, candidates in trial.physical_forecasts(
                [controls._window_key(row) for row in source], models, target, context, timings,
                family=q.family, model_group=q.model_group, steps=q.task.horizon_frames,
                candidates=q.candidates, operator_conditioned=True, sample_blocks=MORE // BASE,
            ):
                tick = time.perf_counter()
                paths = np.concatenate((stop, candidates), axis=1)
                for count, bank in per_seed.items():
                    bank.append(trial.score_ensembles(q.task, q.family, paths[:, :, :count], labels))
                timings["score_both_precisions_s"] += time.perf_counter() - tick

            scores = {count: np.stack(values, axis=-1) for count, values in per_seed.items()}
            registered = np.array([[row["candidate_scores"][VARIANT][name] for name in names] for row in source])
            delta = float(np.max(np.abs(registered - scores[BASE])))
            if delta > 1e-12:
                raise ValueError(f"the nested first block changed a registered candidate score by {delta}")
            max_delta = max(max_delta, delta)
            indices = np.arange(len(source))
            decisions = {policy: [names.index(row["choices"][policy]) for row in source] for policy in POLICIES}
            arms = {count: dict(target=bank[:, 0, :].mean(axis=-1),
                        same_seed_typed=bank[:, typed + 1, :].min(axis=1).mean(axis=-1),
                        held_seed_typed=trial.held_seed_oracle(bank, typed),
                        held_seed_full=trial.held_seed_oracle(bank, full),
                        **{policy: bank[indices, chosen].mean(axis=-1) for policy, chosen in decisions.items()})
                    for count, bank in scores.items()}
            for count, bank in scores.items():
                diagnostics[case["track"], count].update(stability_counts(bank, typed, fixed=-1))
            for i, row in enumerate(source):
                payload = {field: row[field] for field in (*trial.extension.KEY_FIELDS, "origin", "family", "query",
                                                            "kind", "event_lead", "choices")}
                values = dict(hgb_ema_rms3=row["scores"]["hgb_ema_rms3"])
                values.update((f"{key}_{count}", float(series[i]))
                              for count, selected in arms.items() for key, series in selected.items())
                outcomes.append(dict(payload, scores=values, candidate_scores_128=dict(zip(
                    names, scores[MORE][i].tolist(), strict=True))))
    if previous or layouts or not outcomes:
        raise ValueError("not all registered T04 windows and atom mappings were rescored")
    checks = {track: {str(count): dict(diagnostics[track, count]) for count in (BASE, MORE)}
              for track in sorted({r["track"] for r in outcomes})}
    return outcomes, checks, max_delta


def paired_statistics(table):
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    pairs = {}
    for track, groups in table.items():
        stats = groups["T04"]
        n = stats[f"target_{BASE}"]["clusters"]
        draws = rng.integers(n, size=(5000, n))
        pairs[track] = {}
        for count in (BASE, MORE):
            for arm, other in (("held_seed_typed", "target"), ("held_seed_full", "target"),
                               ("learned_rank", "target"), ("learned_rank", "task_swap")):
                left, right = f"{arm}_{count}", f"{other}_{count}"
                diff = np.asarray(stats[left]["cluster_scores"]) - stats[right]["cluster_scores"]
                pairs[track][f"{left}-{right}"] = dict(mean=float(diff.mean()),
                    ci95=np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist())
    return pairs


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "selector", "r3-registry", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    config, packed, summary, failure = (args.out.with_suffix(f".{part}") for part in
                                        ("config.json", "raw.json.gz", "summary.json", "failure.json"))
    if any(p.exists() for p in (config, packed, summary, failure)):
        raise FileExistsError(args.out)
    cases, models, raw, parents = load_protocol(args)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    files = ("scripts/v2_benchmark_atlas_context_precision.py", "scripts/v2_benchmark_atlas_context.py",
             "scripts/v2_benchmark_atlas_context_sampling.py", "prism/v2/volatility_memory.py")
    coverage._write(config, dict(schema="prism-atlas-t04-context-precision-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files}, rollout_seeds=trial.SEEDS,
        samples_per_seed=[BASE, MORE], variant=VARIANT, fit=False, role="development precision diagnostic",
        metric="registered T04 confirmed 5 ns Brier", bootstrap_seed=controls.BOOTSTRAP_SEED,
        held_seed_oracle="use the observed event and two innovation seeds to choose; score on the third",
        same_seed_oracle="use the observed event and the scoring seed to choose", ties="target first"))
    digest = coverage._digest(config)
    print(config, digest, flush=True)
    start = time.perf_counter()
    timings = defaultdict(float)
    try:
        rows, checks, delta = measure(atlas_root, cases, models, raw, timings)
        table = controls.summarize(rows)
        with packed.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as output:
            output.write(json.dumps(dict(rows=rows), separators=(",", ":"), allow_nan=False).encode())
        coverage._write(summary, dict(config_sha256=digest, raw_sha256=coverage._digest(packed),
            scores=table, paired=paired_statistics(table), stability=checks, nested_score_max_delta=delta,
            elapsed_s=time.perf_counter() - start, timings_s=dict(timings), failures=[]))
    except Exception:
        coverage._write(failure, dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    print(summary, coverage._digest(summary), f"{len(rows)} T04 windows")


if __name__ == "__main__":
    main()
