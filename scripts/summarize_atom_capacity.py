"""Summarize seed-aligned development training curves."""

import json
import csv
from pathlib import Path
import tomllib
import numpy as np


def main():
    folder = Path("artifacts/atom_capacity")
    result = Path("results/atom_capacity")
    result.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads(Path("configs/atom_capacity.toml").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = []
    for setting in cfg["settings"]:
        for seed in cfg["seeds"]:
            path = folder / f"{setting['id']}_{seed}.json"
            fit = json.loads(path.read_text())
            assert fit["completed_steps"] == cfg["updates"]
            for point in fit["curve"]:
                for task, metric in point["tasks"].items():
                    row = dict(setting=setting["id"], seed=seed, step=point["step"], task=int(task),
                               validation_score=point["validation_score"], params=fit["parameters"],
                               fit_seconds=fit["seconds"], **metric)
                    rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (result / "curves.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for setting in cfg["settings"]:
        chosen = [r for r in rows if r["step"] == cfg["updates"] and r["setting"] == setting["id"]]
        distance = [r for r in chosen if r["task"] == 4]
        keys = ["params", "fit_seconds", "validation_score", "score", "zero_history_score",
                "distinct_atoms", "both_regions", "both_ca", "current_distance_mae_nm"]
        value = {k: float(np.mean([e[k] for e in distance])) for k in keys}
        value["seeds_distance"] = [r["score"] for r in distance]
        value["scores"] = {task: float(np.mean([r["score"] for r in chosen if r["task"] == task]))
                           for task in range(10)}
        summary.append({**setting, **value})
    (result / "summary.json").write_text(json.dumps({"code": protocol["code"], "steps": cfg["updates"],
              "procedure": "Mean of two paired seeds at the final step, on the fixed development subset.",
              "settings": summary}, indent=2) + "\n")
    for row in summary:
        print(row["id"], *(round(row[k], 5) for k in ["validation_score","score","current_distance_mae_nm",
              "distinct_atoms","both_regions","both_ca","zero_history_score","fit_seconds"]))


if __name__ == "__main__":
    main()
