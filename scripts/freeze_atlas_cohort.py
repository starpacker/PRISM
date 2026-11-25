"""Register a fresh, length-stratified ATLAS cohort from the audited topology split."""
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib

from prism.splits import stable_rank
from scripts.audit_data import dump


def choose_cohort(records, previously_seen, atlas_root, bins, quotas, seed):
    clusters = {r["cluster"] for r in records if (r["dataset"], r["system"]) in previously_seen}
    selected = []
    by_cluster = set(clusters)
    atlas = [r for r in records if r["dataset"] == "ATLAS"]
    for lo, hi in bins:
        for split, quota in quotas.items():
            pool = sorted((r for r in atlas if r["split"] == split and lo <= r["n_residues"] <= hi),
                          key=lambda r: stable_rank(seed, r["system"]))
            count = 0
            for row in pool:
                if row["cluster"] in by_cluster:
                    continue
                name = row["system"]
                path = atlas_root / name
                paths = [path / f"{name}.pdb", *(path / f"{name}_prod_R{i}_fit.xtc" for i in range(1, 4))]
                if not all(p.is_file() and p.stat().st_size > 0 for p in paths):
                    continue
                selected.append(dict(row, length_stratum=[lo, hi]))
                by_cluster.add(row["cluster"])
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f"not enough {split} systems for length stratum {(lo, hi)}")
    return selected


def main():
    split = Path("data/splits/global_canonical.json")
    previous = Path("data/splits/smoke.json")
    db = json.loads(split.read_text())["systems"]
    seen = {(r["dataset"], r["system"]) for r in json.loads(previous.read_text())}
    root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    bins = [(50, 89), (90, 129), (130, 179), (180, 259)]
    quotas = {"train": 6, "validation": 2, "test": 2}
    seed = 2915448
    cohort = choose_cohort(db, seen, root, bins, quotas, seed)
    dump(Path("data/splits/atlas_phase2_cohort.json"), dict(
        definition="One ATLAS system per cluster, excluding every M0–M3 smoke cluster",
        evidence="Only saved topologies and file existence checked. Trajectories closed.",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        global_split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
        excluded_smoke_split_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
        seed=seed, per_stratum=quotas, cohort=cohort,
    ))
    print(f"Froze {len(cohort)} distinct ATLAS clusters.")


if __name__ == "__main__":
    main()
