"""Reserve untouched sequence groups without opening their trajectory frames."""
import json
from pathlib import Path

from prism.instability_data import freeze_cohort
from scripts import run_atom_alignment as atom


REGISTRY = Path("data/splits/global_canonical.json")
EXPLORATION = (
    "mdcath_instability_cohort.json",
    "mdcath_projection_exploration_test.json",
    "mdcath_predictive_routing_test.json",
    "atom_alignment.json",
)
DESTINATION = Path("data/splits/relational_confirmation.json")


def main():
    sources = {f: json.loads((REGISTRY.parent / f).read_text()) for f in EXPLORATION}
    original, earlier_a, earlier_b, atom_run = sources.values()
    excluded = set(original["exclusions"])
    for cases in (*original["cohort"].values(), earlier_a["test"], earlier_b["test"], *atom_run["folds"].values()):
        excluded.update(r["cluster"] for r in cases)
    eligible = json.loads(REGISTRY.read_text())["systems"]
    selected = freeze_cohort(eligible, excluded, atom.ROOT, {"test": 120}, 26112691)["test"]
    entries = [{k: row[k] for k in ("system", "cluster", "seq_hash", "file", "n_residues")} for row in selected]
    if len({r["cluster"] for r in entries}) != 120 or ({r["cluster"] for r in entries} & excluded):
        raise ValueError("Confirmation domains must have independent and previously unused sequence groups")
    atom.save(DESTINATION, {
        "status": "reserved_sequences_only",
        "dataset": "mdCATH",
        "selection_seed": 26112691,
        "data_sha256": atom.sha(REGISTRY),
        "excluded_source_sha256": {f: atom.sha(REGISTRY.parent / f) for f in EXPLORATION},
        "input_frame_spacing_ns": 1,
        "history_ns": 2,
        "horizon_ns": 16,
        "origin_ns": atom.CFG["eval_starts"],
        "temperatures": atom.CFG["temperatures"],
        "replica": atom.CFG["test_replica"],
        "test": entries,
    })
    print(f"Reserved {len(entries)} independent domains: {atom.sha(DESTINATION)}")


if __name__ == "__main__":
    main()
