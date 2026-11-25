"""Materialize replica metadata and task records for the reserved validation fold only."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from prism.data import inspect_atlas
from prism.splits import purged_ranges
from scripts.audit_data import dump


def main():
    root = Path("data/splits")
    cohort = json.loads((root / "atlas_phase2_cohort.json").read_text())["cohort"]
    tasks = json.loads((root / "atlas_phase2_tasks.json").read_text())["systems"]
    cfg = tomllib.loads(Path("configs/local.toml").read_text())
    atlas = Path(cfg["paths"]["atlas"])
    stride = cfg["smoke"]["atlas_stride"]
    manifest = []
    registry = {}
    for row in cohort:
        if row["split"] != "validation":
            continue
        name = row["system"]
        path = atlas / name / f"{name}.pdb"
        if sha256(path.read_bytes()).hexdigest() != tasks[name]["reference_sha256"]:
            raise ValueError(f"reference mismatch: {name}")
        for replicate in (1, 2, 3):
            replica = inspect_atlas(path, replicate)
            record = asdict(replica)
            record["path"] = str(replica.path)
            record["topology"] = str(replica.topology)
            record["cluster"] = row["cluster"]
            record["cohort_split"] = "validation"
            record["fit_select_ranges"] = purged_ranges((replica.n_frames-1)//stride+1,
                                                        cfg["smoke"]["max_history"],
                                                        cfg["smoke"]["max_horizon_frames"])
            manifest.append(record)
        registry[f"ATLAS:{name}"] = {"tasks": tasks[name]["tasks"]}
    Path("data/manifests/phase2_validation.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in manifest))
    dump(root / "atlas_phase2_validation_tasks.json", registry)
    print(f"Registered {len(manifest)} replica records for {len(registry)} validation systems.")


if __name__ == "__main__":
    main()
