"""Compare validation-chosen mappings under matched input-history scalar budgets."""
from collections import defaultdict
from pathlib import Path
import json
import statistics

from scripts.audit_data import dump


def analyze(raw):
    nested = defaultdict(dict)
    for row in raw["rows"]:
        experiment = row["mechanism"], row["trial"], row["split"]
        config = tuple(row["mapping"]), row["H"]
        nested[experiment].setdefault(config, {})[row["task"]] = row

    def risk(rows, key, tasks):
        if any(rows[key][i]["w1_normalized"] is None or rows[key][i]["acf_rmse"] is None for i in tasks):
            return float("inf")
        return statistics.mean((rows[key][i]["w1_normalized"] + rows[key][i]["acf_rmse"]) / 2
                               for i in tasks)

    evaluations = []
    for (mechanism, trial, split), val in sorted(nested.items()):
        if split != "validation":
            continue
        test = nested[mechanism, trial, "test"]
        for cap in (4, 8, 16, 32, 64):
            feasible = [key for key in val if len(key[0]) * key[1] <= cap]
            common = min(feasible, key=lambda key: (risk(val, key, range(4)), key))
            for task in range(4):
                def minimum(keys):
                    return min(keys, key=lambda key: (risk(val, key, [task]), key))
                first = minimum([key for key in feasible if key[1] == 1])
                choices = {
                    "universal": common,
                    "joint": minimum(feasible),
                    "space_only": first,
                    "time_only": minimum([key for key in feasible if key[0] == common[0]]),
                    "space_then_time": minimum([key for key in feasible if key[0] == first[0]]),
                }
                for method, key in choices.items():
                    errors = [risk(test, key, [j]) for j in range(4)]
                    evaluations.append(dict(mechanism=mechanism, trial=trial, cap=cap, selected_task=task,
                                            method=method, H=key[1], mapping=key[0],
                                            heldout_cross_task_risk=[v if v < float("inf") else None for v in errors],
                                            cpu_seconds=test[key][task]["cpu_seconds"]))
    return evaluations


if __name__ == "__main__":
    source = Path("results/M1_nonlinear.json")
    dump(Path("results/M1_nonlinear_choices.json"), analyze(json.loads(source.read_text())))
