"""Protein-paired summaries of the locked ATLAS experiments."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.audit_data import dump


def paired_effect(primary, benchmark, seeds=811731, draws=10000):
    by_system = defaultdict(list)
    for key in primary.keys() & benchmark.keys():
        if primary[key] is not None and benchmark[key] is not None:
            by_system[key[0]].append(primary[key] - benchmark[key])
    effects = {s: float(np.mean(values)) for s, values in sorted(by_system.items())}
    if not effects:
        return None
    observations = np.array(list(effects.values()))
    rng = np.random.default_rng(seeds)
    replicates = rng.choice(observations, (draws, len(observations)), replace=True).mean(axis=1)
    return {"mean_paired_delta": float(observations.mean()),
            "percentile_interval_95": np.quantile(replicates, [.025, .975]).tolist(),
            "proteins": len(effects), "finite_pairs": sum(map(len, by_system.values())),
            "candidate_pairs": len(primary.keys() & benchmark.keys()), "per_protein_delta": effects}


def summarize_m2(run):
    results = defaultdict(dict)
    for row in run["results"]:
        if "method" not in row or row["horizon_steps"] != 50:
            continue
        name = row["selected_for_task"]
        key = row["system"], name, row["K"], row["H"]
        results[row["method"]][key] = row["test_cross_task"][name]["primary"]

    def for_task(raw, name):
        return {key: value for key, value in raw.items() if key[1].startswith(name)}

    paired = {}
    for method in ("fixed", "universal", "vamp_cg"):
        paired[method] = {task: paired_effect(for_task(results["task_selected"], task), for_task(results[method], task))
                          for task in ("Q1", "Q2", "Q3")}
    return paired


def summarize_m3(run):
    by_method = defaultdict(dict)
    for row in run["heldout"]:
        index = row["system"], row["task"], row["max_coordinate_scalars"], row["horizon_steps"]
        by_method[row["method"]][index] = row["primary"]
    paired = {method: paired_effect(by_method["joint"], other)
              for method, other in by_method.items() if method != "joint"}
    joint = [r for r in run["heldout"] if r["method"] == "joint"]
    usage = sorted({(r["K"], r["H"]) for r in joint})
    return {"comparisons": paired, "configuration_pairs_used": usage,
            "n_joint_decisions": len(joint), "n_joint_finite_primary": sum(r["primary"] is not None for r in joint),
            "hard_budget_violations": sum(3 * r["K"] * r["H"] > r["max_coordinate_scalars"] for r in run["heldout"])}


def main():
    rows = {}
    for name, filename, analyze in (("m2", "M2_atlas_pilot.json", summarize_m2),
                                    ("m3", "M3_prism_atlas.json", summarize_m3)):
        path = Path("results") / filename
        if path.is_file():
            encoded = path.read_bytes()
            rows[name] = {"source_sha256": sha256(encoded).hexdigest(), "results": analyze(json.loads(encoded))}
    dump(Path("results/ATLAS_paired_analysis.json"), rows)


if __name__ == "__main__":
    main()
