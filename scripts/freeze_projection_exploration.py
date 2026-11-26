"""Freeze a fresh sequence-group-disjoint test set for projection exploration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from prism.instability_data import freeze_cohort
from scripts.audit_data import dump
from scripts.train_mdcath_instability import protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictive", action="store_true")
    args=parser.parse_args()
    root = Path("data/splits")
    name = "mdcath_predictive_routing" if args.predictive else "mdcath_projection_exploration"
    cohort, _, dataset, digest = protocol()
    raw = (root/"global_canonical.json").read_bytes()
    base = json.loads((root/"mdcath_instability_cohort.json").read_bytes())
    config = tomllib.loads(Path(f"configs/{name}.toml").read_text())
    excluded = set(base["exclusions"]) | {r["cluster"] for group in cohort.values() for r in group}
    previous = None
    if args.predictive:
        prior_raw = (root/"mdcath_projection_exploration_test.json").read_bytes()
        excluded.update(r["cluster"] for r in json.loads(prior_raw)["test"])
        previous = sha256(prior_raw).hexdigest()
    test = freeze_cohort(json.loads(raw)["systems"], excluded, dataset,
                         {"test":config["test_domains"]}, config["test_seed"])["test"]
    payload = {
        "test":test, "config":config, "global_sha256":sha256(raw).hexdigest(), "parent_sha256":digest,
        "scope":"static backbone metadata only; no trajectories opened",
    }
    if args.predictive:
        payload["excluded_search_test_sha256"] = previous
    dump(root/f"{name}_test.json",payload)
    print("Frozen",len(test),"fresh test groups.")


if __name__=="__main__":
    main()
