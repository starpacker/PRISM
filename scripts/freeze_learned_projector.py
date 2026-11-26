"""Freeze the task registry using saved topologies only."""
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from prism.learned_data import make_registry, split_cohort
from scripts.audit_data import dump


def main():
    phase2 = json.loads(Path("data/splits/atlas_phase2_cohort.json").read_bytes())
    global_file = Path("data/splits/global_canonical.json").read_bytes()
    rows = json.loads(global_file)["systems"]
    smoke = json.loads(Path("data/splits/smoke.json").read_bytes())
    keys = {(x["dataset"], x["system"]) for x in smoke}
    excluded = {r["cluster"] for r in phase2["cohort"]} | {
        r["cluster"] for r in rows if (r["dataset"], r["system"]) in keys}
    cfg = tomllib.loads(Path("configs/phase4.toml").read_text())
    atlas = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    cohort = split_cohort(rows, excluded, {fold: cfg[fold] for fold in ("train", "validation", "test")}, cfg["seed"])
    registry = make_registry(atlas, cohort, cfg["channels"], cfg["seed"])
    dump(Path("data/splits/atlas_phase4_registry.json"), {
        "global_sha256": sha256(global_file).hexdigest(), "config": cfg, "cohort": cohort, "systems": registry,
    })
    print({fold: len(items) for fold, items in cohort.items()})


if __name__ == "__main__":
    main()
