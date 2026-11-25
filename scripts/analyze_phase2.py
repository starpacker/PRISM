"""Verify phase-two split boundaries and summarize independently scored comparisons."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.analyze_atlas import paired_effect
from scripts.audit_data import dump


def read(path):
    return json.loads(Path(path).read_text())


def score_rows(rows, arms, field, baseline):
    groups = defaultdict(dict)
    for row in rows:
        if row["arm"] in arms:
            groups[row["arm"]][row["key"]] = row[field]
    if baseline not in groups:
        raise ValueError(f"missing comparison baseline: {baseline}")
    return {name: paired_effect(groups[name], groups[baseline]) for name in arms if name != baseline}


def streaming(source, scalar):
    by_horizon = {}
    for h in (10, 50):
        scores = defaultdict(dict)
        chosen = Counter()
        simple = {(row["system"], row["task"]): row["primary"] for row in scalar
                  if row["horizon_steps"] == h and row["H"] == 8}
        for row in source:
            if row["horizon_steps"] != h:
                continue
            key = row["system"], row["task"], row["K"]
            arm = row["chosen_ema"]
            e = row["diagnosis_R3"][arm]
            pooled = row["diagnosis_R3"]["ar_8"]
            if e["input_frames"] != pooled["input_frames"] or e["state_scalars"] * 4 != pooled["state_scalars"]:
                raise ValueError("expected matched initialization and fourfold history-state reduction")
            chosen[arm] += 1
            scores["ema"][key] = e["primary"]
            for control in ("ar_1", "ar_2", "ar_8"):
                scores[control][key] = row["diagnosis_R3"][control]["primary"]
            if simple:
                scores["scalar_ar_8"][key] = simple[key[:2]]
        by_horizon[h] = dict(
            ema_minus={arm: paired_effect(scores["ema"], r) for arm, r in scores.items() if arm != "ema"},
            chosen_decay_counts=dict(chosen),
        )
    return by_horizon


def characterize_gates(systems):
    output = {}
    for h in (10, 50):
        q = [dict(row, key=(s["system"], row["task"])) for s in systems for row in s["rows"]
             if row["horizon_steps"] == h]
        counts = Counter(row["proposal"] for row in q if row["arm"] == "gated_context")
        arms = {r["arm"] for r in q}
        output[h] = dict(
            mse_minus_ordered=score_rows(q, sorted(arms), "normalized_mse", "ordered_distance_history"),
            gate_choices=dict(counts),
        )
    return output


def moment(rows):
    out = {}
    for horizon in (10, 50):
        q = [dict(r, key=(r["system"], r["K"], r["H"])) for r in rows if r["horizon_steps"] == horizon]
        out[horizon] = {}
        for control in ("constant_moment", "affine_centroids"):
            out[horizon][control] = score_rows(
                q, ("dynamic_moment", control), "primary", control)["dynamic_moment"]
    return out


def main():
    phase = read("data/splits/atlas_phase2_cohort.json")
    cohort = defaultdict(set)
    for r in phase["cohort"]:
        cohort[r["split"]].add(r["system"])
    if {k: len(v) for k, v in cohort.items()} != {"train": 24, "validation": 8, "test": 8}:
        raise ValueError("cohort count differs from registration")
    if len({r["cluster"] for r in phase["cohort"]}) != 40:
        raise ValueError("phase-two cohort contains overlapping sequence groups")
    registry = Path("data/splits/atlas_phase2_tasks.json")
    r = json.loads(registry.read_bytes())
    if r["trajectory_access"] or set(r["systems"]) != set.union(*cohort.values()):
        raise ValueError("static task registry does not match the unopened cohort")
    paths = {
        "pilot_ema": "Q2_streaming_diagnosis.json", "validation_ema": "Q2_streaming_validation.json",
        "scalar": "Q2_scalar_reference_validation.json", "pilot_moment": "Q1_moment_rollout_diagnosis.json",
        "validation_moment": "Q1_moment_rollout_validation.json",
        "geometry": "Q1_gyration_readout_diagnosis.json", "gated_context": "Q2_context_gate_development.json",
        "ungated_context": "Q2_context_probe_development.json",
    }
    files = {key: Path("results") / file for key, file in paths.items()}
    raw = {key: json.loads(path.read_bytes()) for key, path in files.items()}
    for key in ("validation_ema", "scalar", "validation_moment"):
        records = raw[key].get("rows", raw[key].get("results"))
        if {r["system"] for r in records} != cohort["validation"]:
            raise ValueError(f"validation-only split check failed: {key}")
    for key in ("gated_context", "ungated_context"):
        if {r["system"] for r in raw[key]["systems"]} != cohort["train"]:
            raise ValueError(f"development-only split check failed: {key}")
    for key in ("pilot_ema", "pilot_moment", "geometry"):
        records = raw[key].get("rows", raw[key].get("results"))
        if len({r["system"] for r in records}) != 12:
            raise ValueError(f"incomplete retrospective panel: {key}")
    if max(r["observed_moment_nm"] for r in raw["geometry"]["rows"]) > 1e-12:
        raise ValueError("gyration decomposition failed numerically")
    summary = dict(
        sources={key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()},
        streaming_diagnosis=streaming(raw["pilot_ema"]["results"], []),
        streaming_validation=streaming(raw["validation_ema"]["results"], raw["scalar"]["rows"]),
        moment_diagnosis=moment(raw["pilot_moment"]["rows"]),
        moment_validation=moment(raw["validation_moment"]["rows"]),
        context_probe=characterize_gates(raw["gated_context"]["systems"]),
        splits=dict(train=24, validation=8, test_unopened=8),
    )
    dump(Path("results/PRISM_phase2_analysis.json"), summary)
    print("Phase-two evidence verified across 24 train, 8 validation, and 8 unopened test clusters.")


if __name__ == "__main__":
    main()
