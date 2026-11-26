"""Evaluate validation-only phase-three comparisons at the protein level."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.analyze_atlas import paired_effect
from scripts.audit_data import dump


def locked_runs(paths):
    cohort_file = Path("data/splits/atlas_phase2_cohort.json")
    cohort_bytes = cohort_file.read_bytes()
    cohort = json.loads(cohort_bytes)["cohort"]
    manifest = Path("data/manifests/phase3_validation.jsonl").read_bytes()
    labels = Path("data/splits/atlas_phase2_tasks.json").read_bytes()
    split = defaultdict(set)
    for row in cohort:
        split[row["split"]].add(row["system"])
    results = {}
    for name, path in paths.items():
        run = json.loads(path.read_bytes())
        if (run["cohort_sha256"] != sha256(cohort_bytes).hexdigest()
                or run["manifest_sha256"] != sha256(manifest).hexdigest()
                or run["label_sha256"] != sha256(labels).hexdigest()
                or set(run["train_order"]) != split["train"]
                or set(run["validation_keys"]) != split["validation"]):
            raise ValueError(f"split mismatch: {path}")
        for row in run["rows"]:
            if row["system"] not in split["validation"] or 3*row["K"]*row["H"] > row["cap"]:
                raise ValueError(f"invalid candidate: {path}")
        results[name] = run
    return results


def score_groups(run):
    groups = defaultdict(dict)
    for r in run["rows"]:
        key = (r["system"], r["task"], r["cap"])
        group = groups[r["horizon_steps"], r["transition_systems"], r["ranking_systems"], r["method"]]
        if key in group:
            raise ValueError(f"duplicate score: {key}")
        group[key] = r["primary"]
    return groups


def by_task(left, right):
    return {
        family: paired_effect(
            {k: v for k, v in left.items() if k[1].startswith(family)},
            {k: v for k, v in right.items() if k[1].startswith(family)},
        )
        for family in ("Q1", "Q2", "Q3")
    }


def main():
    names = ("training_scale", "expanded_basis", "relative_rank", "rollout_fit", "rollout_relative")
    paths = {n: Path("results") / f"phase3_{n}.json" for n in names}
    runs = locked_runs(paths)
    all_scores = {n: score_groups(run) for n, run in runs.items()}
    baseline = all_scores["training_scale"]
    expected = [(4,4), (12,12), (24,4), (24,12), (24,24)]
    if sorted({k[1:3] for k in baseline}) != expected:
        raise ValueError("scale experiment is incomplete")
    for name, groups in all_scores.items():
        if any(len(scores) != 80 for scores in groups.values()):
            raise ValueError(f"incomplete score block: {name}")
    response = {}
    for step in (10, 50):
        sections = {}
        for name, groups in all_scores.items():
            comparisons = {}
            for transition, rank in sorted({k[1:3] for k in groups}):
                prefix = (step, transition, rank)
                current = groups[(*prefix, "joint")]
                arms = {arm: paired_effect(current, groups[(*prefix, arm)])
                        for arm in ("fixed","universal","space_only","time_only","no_closure","r1_search")}
                if name != "training_scale":
                    arms["vs_unmodified_24_24"] = paired_effect(current, baseline[step,24,24,"joint"])
                    arms["search_vs_unmodified_24_24_search"] = paired_effect(groups[(*prefix,"r1_search")],
                                                                                   baseline[step,24,24,"r1_search"])
                else:
                    arms["vs_4_4"] = paired_effect(current, baseline[step,4,4,"joint"])
                    if transition == 24:
                        arms["vs_24_4"] = paired_effect(current, baseline[step,24,4,"joint"])
                if name in ("relative_rank", "rollout_relative"):
                    arms["relative_vs_no_closure"] = paired_effect(groups[(*prefix,"relative_rank")],
                                                                     groups[(*prefix,"no_closure")])
                    arms["relative_vs_universal"] = paired_effect(groups[(*prefix,"relative_rank")],
                                                                  groups[(*prefix,"universal")])
                    arms["relative_vs_original_joint"] = paired_effect(groups[(*prefix,"relative_rank")],
                                                                        baseline[step,24,24,"joint"])
                    arms["relative_vs_r1_search"] = paired_effect(groups[(*prefix,"relative_rank")],
                                                                  groups[(*prefix,"r1_search")])
                    if name == "rollout_relative":
                        relative = groups[(*prefix, "relative_rank")]
                        arms["relative_vs_rollout_absolute_joint"] = paired_effect(relative, current)
                        arms["relative_vs_universal_by_task"] = by_task(relative, groups[(*prefix, "universal")])
                        arms["relative_vs_rank_only"] = paired_effect(
                            relative, all_scores["relative_rank"][(*prefix, "relative_rank")])
                comparisons[f"{transition}_{rank}"] = arms
            sections[name] = comparisons
        response[step] = sections
    dump(Path("results/phase3_analysis.json"), {
        "inputs": {n: sha256(p.read_bytes()).hexdigest() for n,p in paths.items()},
        "paired": response, "validation_proteins": len(runs["training_scale"]["validation_keys"]),
        "final_test_trajectory_access": False,
    })
    print("Scale, capacity, autoregressive fit, and ranking results verified for the frozen validation split.")


if __name__ == "__main__":
    main()
