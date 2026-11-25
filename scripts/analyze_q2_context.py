"""Evaluate train-residual context and past pooling against fixed endpoint controls."""
from hashlib import sha256
import json
from pathlib import Path

from scripts.analyze_atlas import paired_effect
from scripts.audit_data import dump


def main():
    source = Path("results/Q2_context_diagnosis.json").read_bytes()
    run = json.loads(source)
    by_arm = {}
    choice_counts = {}
    for system in run["systems"]:
        for record in system["rows"]:
            horizon = record["horizon"]
            key = system["system"], record["task"], record["K"]
            if record["map"] in ("endpoint_uniform", f"endpoint_learned_{horizon}"):
                name = "fixed" if record["map"] == "endpoint_uniform" else "learned"
                by_arm.setdefault((horizon, name, record["mode"]), {})[key] = record["diagnosis_R3"]["primary"]
        for choice in system["validation_choices"]:
            group = choice["horizon"], choice["mode"]
            token = choice["endpoint_choice"] or "undefined"
            counts = choice_counts.setdefault(group, {})
            counts[token] = counts.get(token, 0) + 1

    result = {}
    for h in run["config"]["horizons_steps"]:
        result[h] = dict(
            pooled_minus_ordered=paired_effect(by_arm[h, "fixed", "pooled"], by_arm[h, "fixed", "ordered"]),
            pooled_minus_h1=paired_effect(by_arm[h, "fixed", "pooled"], by_arm[h, "fixed", "h1"]),
            learned_minus_fixed={m: paired_effect(by_arm[h, "learned", m], by_arm[h, "fixed", m])
                                  for m in ("h1", "ordered", "shuffled", "pooled")},
            selected_on_validation={m: choice_counts[h, m] for m in ("h1", "ordered", "shuffled", "pooled")},
        )
    dump(Path("results/Q2_context_analysis.json"),
         dict(n_systems=len(run["systems"]), source_sha256=sha256(source).hexdigest(), by_horizon_steps=result))


if __name__ == "__main__":
    main()
