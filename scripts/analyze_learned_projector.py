"""Summarize the phase-four rolls without treating tasks or seeds as independent proteins."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.audit_data import dump


def mean(values):
    values = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


def comparisons(table, mode, comparator, metric):
    proteins = defaultdict(list)
    for (seed, protein, task_id), row in table.items():
        a, b = row[mode].get(metric), row[comparator].get(metric)
        if a is not None and b is not None:
            proteins[protein].append(a-b)
    deltas = [mean(v) for v in proteins.values()]
    if not deltas:
        return {"mean": None, "interval": None, "proteins": 0, "pairs": 0}
    rng = np.random.default_rng(41815)
    draw = rng.choice(deltas, size=(5000, len(deltas)), replace=True)
    return {"mean": mean(deltas), "interval": np.quantile(draw.mean(1), [.025, .975]).tolist(),
            "proteins": len(deltas), "pairs": sum(map(len, proteins.values()))}


def blocks(table):
    example = next(iter(table.values()))
    names = list(example)
    report = {}
    for mode in names:
        rows = [group[mode] for group in table.values()]
        eligible = [r for r in rows if r["eligible_exact"]]
        report[mode] = {key: mean([r.get(key) for r in rows]) for key in
                        ("primary", "w1_normalized", "acf_rmse", "path_energy_normalized",
                         "event_brier", "score_seconds")}
        report[mode].update(rows=len(rows), finite=sum(r["primary"] is not None for r in rows),
                            event_finite=sum(r.get("event_brier") is not None for r in rows),
                            exact_eligible=len(eligible), exact_selected=sum(r["selected_exact"] for r in eligible),
                            state_scalars=rows[0]["state_scalars"], failed_paths=sum(r["failed_paths"] for r in rows))
    return {"models": report,
            "paired": {mode: {metric: comparisons(table, "projector", mode, metric)
                              for metric in ("primary", "w1_normalized", "event_brier")}
                       for mode in names if mode != "projector"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results/phase4_summary.json"))
    args = parser.parse_args()
    output = {}
    for fold in ("validation", "test", "replica"):
        table = defaultdict(dict)
        for folder in args.folders:
            payload = json.loads((folder / f"{fold}.json").read_bytes())
            for row in payload["rows"]:
                key = payload["fit"]["seed"], row["system"], row["task_id"]
                table[key][row["mode"]] = row
        summary = blocks(table)
        summary["breakdown"] = {}
        for op in ("distance", "torsion", "radius", "contact_fraction"):
            subset = {k: v for k, v in table.items() if v["projector"]["task"]["op"] == op}
            summary["breakdown"][op] = blocks(subset)
            summary["breakdown"][op]["oracle_mae"] = {
                m: mean([row[m]["readout_mae"] for row in subset.values()])
                for m in ("projector", "universal", "markov")}
        outside_dictionary = {k: v for k, v in table.items() if not v["projector"]["eligible_exact"]}
        summary["outside_dictionary"] = blocks(outside_dictionary)
        summary["change_query"] = {}
        for mode in ("projector", "universal"):
            protein_maps = defaultdict(set)
            for (seed, protein, _), row in table.items():
                signature = frozenset((x["op"], tuple(x["indices"])) for x in row[mode]["selected"])
                protein_maps[(seed, protein)].add(signature)
            summary["change_query"][mode] = mean([len(x) for x in protein_maps.values()])
        output[fold] = summary
    dump(args.output, output)


if __name__ == "__main__":
    main()
