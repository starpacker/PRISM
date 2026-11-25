"""Summarize paired effects and missingness for the fixed-map Q2 diagnosis."""
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_atlas import paired_effect
from scripts.audit_data import dump


def analyze(data):
    metrics = []
    for system in data["systems"]:
        rows = {(r["task"], r["K"], r["mode"], r["horizon"], r["map"]): r["diagnosis_R3"]
                for r in system["rows"]}
        for pick in system["validation_choices"]:
            key = tuple(pick[k] for k in ("task", "K", "mode", "horizon"))
            endpoint = rows[(*key, "endpoint_uniform")]
            uniform = rows[(*key, "uniform")]
            selected = rows.get((*key, pick["endpoint_choice"]))
            metrics.append(dict(system=system["system"], **pick,
                                uniform_primary=uniform["primary"], endpoint_primary=endpoint["primary"],
                                selected_primary=selected["primary"] if selected is not None else None,
                                uniform_mae_nm=uniform["direct_readout_mae_nm"],
                                endpoint_mae_nm=endpoint["direct_readout_mae_nm"]))
    results = {}
    for horizon in data["config"]["horizons_steps"]:
        cohort = [r for r in metrics if r["horizon"] == horizon]
        modes = {m: {(r["system"], r["task"], r["K"]): r for r in cohort if r["mode"] == m}
                 for m in ("h1", "ordered", "shuffled")}

        def index(mode, metric):
            return {key: row[metric] for key, row in modes[mode].items()}

        results[horizon] = dict(
            endpoint_minus_uniform_nm=paired_effect(index("h1", "endpoint_mae_nm"), index("h1", "uniform_mae_nm")),
            endpoint_minus_uniform_primary=paired_effect(index("h1", "endpoint_primary"), index("h1", "uniform_primary")),
            ordered_minus_h1=paired_effect(index("ordered", "endpoint_primary"), index("h1", "endpoint_primary")),
            ordered_minus_shuffled=paired_effect(index("ordered", "endpoint_primary"), index("shuffled", "endpoint_primary")),
            selected_minus_endpoint={mode: paired_effect(index(mode, "selected_primary"), index(mode, "endpoint_primary"))
                                     for mode in modes},
            validation_other_endpoint_maps_selected={
                mode: sum(row["endpoint_choice"] not in (None, "endpoint_uniform") for row in pairs.values())
                for mode, pairs in modes.items()},
            median_endpoint_mae_nm=float(np.median(list(index("h1", "endpoint_mae_nm").values()))),
            median_uniform_mae_nm=float(np.median(list(index("h1", "uniform_mae_nm").values()))),
        )
    return results


def main():
    source = Path("results/Q2_fixed_mapping_diagnosis.json").read_bytes()
    data = json.loads(source)
    out = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "n_systems": len(data["systems"]),
        "method": "Per-protein paired means with exploratory protein bootstrap. Negative favors first arm.",
        "by_horizon_steps": analyze(data),
    }
    dump(Path("results/Q2_fixed_mapping_analysis.json"), out)
    for horizon, rows in out["by_horizon_steps"].items():
        print(horizon, {k: round(v["mean_paired_delta"], 4) for k, v in rows.items()
                        if isinstance(v, dict) and "mean_paired_delta" in v})


if __name__ == "__main__":
    main()
