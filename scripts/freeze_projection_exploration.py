"""Freeze a fresh sequence-group-disjoint test set for projection exploration."""
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from prism.instability_data import freeze_cohort
from scripts.audit_data import dump
from scripts.train_mdcath_instability import protocol


def main():
    root = Path("data/splits")
    cohort, _, dataset, digest = protocol()
    raw = (root/"global_canonical.json").read_bytes()
    base = json.loads((root/"mdcath_instability_cohort.json").read_bytes())
    config = tomllib.loads(Path("configs/mdcath_projection_exploration.toml").read_text())
    excluded = set(base["exclusions"]) | {r["cluster"] for group in cohort.values() for r in group}
    test = freeze_cohort(json.loads(raw)["systems"], excluded, dataset,
                         {"test":config["test_domains"]}, config["test_seed"])["test"]
    dump(root/"mdcath_projection_exploration_test.json",{
        "test":test, "config":config, "global_sha256":sha256(raw).hexdigest(), "parent_sha256":digest,
        "scope":"static backbone metadata only; no trajectories opened",
    })
    print("Frozen",len(test),"fresh test groups.")


if __name__=="__main__":
    main()
