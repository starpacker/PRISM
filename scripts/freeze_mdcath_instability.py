"""Freeze mdCATH split and backbone metadata before reading dynamic frames."""
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from prism.instability_data import freeze_cohort
from scripts.audit_data import dump


def main():
    root = Path("data/splits")
    raw = (root/"global_canonical.json").read_bytes()
    phase2 = json.loads((root/"atlas_phase2_cohort.json").read_bytes())["cohort"]
    phase4 = json.loads((root/"atlas_phase4_registry.json").read_bytes())["cohort"]
    phase5 = json.loads((root/"atlas_phase5_pool.json").read_bytes())["cohort"]
    systems = json.loads(raw)["systems"]
    smoke = {(r["dataset"], r["system"]) for r in json.loads((root/"smoke.json").read_bytes())}
    excluded = {r["cluster"] for r in phase2}
    excluded.update(r["cluster"] for fold in phase4.values() for r in fold)
    excluded.update(r["cluster"] for fold in phase5.values() for r in fold)
    excluded.update(r["cluster"] for r in systems if (r["dataset"], r["system"]) in smoke)
    cfg = tomllib.loads(Path("configs/mdcath_instability.toml").read_text())
    dataset = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"])
    sizes = {fold: cfg[fold+"_domains"] for fold in ("train", "validation", "test")}
    cohort = freeze_cohort(systems, excluded, dataset, sizes, cfg["seed"])
    dump(root/"mdcath_instability_cohort.json", {"cohort":cohort,"config":cfg,"global_sha256":sha256(raw).hexdigest(),
                                               "exclusions":sorted(excluded)})
    print({k:len(v) for k,v in cohort.items()})


if __name__=="__main__":
    main()
