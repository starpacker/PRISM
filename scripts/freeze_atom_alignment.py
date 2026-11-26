"""Freeze source/sequence groups and prior-test exclusions before trajectory fitting."""
import hashlib
import json
from pathlib import Path
import tomllib

from prism.instability_data import freeze_cohort
from scripts.train_mdcath_instability import protocol


def main():
    cfg_file = Path("configs/atom_alignment.toml")
    cfg = tomllib.loads(cfg_file.read_text())
    cohort, _, root, _ = protocol()
    folder = Path("data/splits")
    files = ["global_canonical", "mdcath_instability_cohort", "mdcath_projection_exploration_test",
             "mdcath_predictive_routing_test"]
    raw = {f: (folder / (f + ".json")).read_bytes() for f in files}
    docs = {f: json.loads(b) for f, b in raw.items()}
    exclude = set(docs[files[1]]["exclusions"])
    for group in [*cohort.values(), *(docs[f]["test"] for f in files[2:])]:
        exclude.update(r["cluster"] for r in group)
    fresh = freeze_cohort(docs[files[0]]["systems"], exclude, root,
                          {"test": cfg["test_domains"]}, cfg["split_seed"])["test"]
    folds = {"train": cohort["train"][:cfg["train_domains"]],
             "validation": cohort["validation"][:cfg["validation_domains"]],
             "unseen_protein": fresh}
    folds["replica"] = folds["train"][:cfg["replica_domains"]]
    rows = {k: [{a: r[a] for a in ("system","cluster","file","n_residues","seq_hash")} for r in v]
            for k,v in folds.items()}
    sha = lambda b: hashlib.sha256(b).hexdigest()
    dst = folder / "atom_alignment.json"
    payload = dict(folds=rows, inputs={f: sha(b) for f,b in raw.items()}, config_sha=sha(cfg_file.read_bytes()))
    dst.write_text(json.dumps(payload,indent=2)+"\n")
    print({k:len(v) for k,v in rows.items()})


if __name__ == "__main__":
    main()
