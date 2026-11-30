"""H4c attribution: is the helix/strand divergence a contact-range effect or an SS-class effect?

Reads the frozen signature blob (per-residue residuals) and the reference PDBs only
(no coordinate frames). For each domain and kept residue, computes delta_r = mean residual
over 450 K replicas minus mean over 413 K at the primary cell, the residue's SS class, and
the mean sequence separation of its native edges. Pools residues and regresses
delta_r ~ is_helix + is_strand + native_sep, clustered-bootstrapped by domain.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro
from scripts.v4_h4_reorganization import spec, replica_table, analyze_pair, ss_classes, toml_mdcath

DEST = Path("results/v4/h4_reorganization")


def per_residue_meta(system, root):
    import h5py
    with h5py.File(Path(root) / f"mdcath_dataset_{system}.h5", "r") as f:
        g = data.md_group(f)
        records = data.mdcath_pdb_records(g)
        ca = np.asarray([i for i, l in enumerate(records) if l[12:16].strip() == "CA"])
        ref = np.asarray([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in records])[ca] * .1
        edges, _ = native_edges(ref)
        keep, inc = ro.residue_incidence(edges, len(ca))
        classes = ss_classes(records, ca, keep)
    sep = (edges[:, 1] - edges[:, 0]).astype(float)
    # mean native separation of each kept residue's edges (incidence>0)
    mean_sep = (inc > 0) @ sep / (inc > 0).sum(1)
    return keep, classes, mean_sep


def collect():
    s = spec()
    root = toml_mdcath()
    blob = json.loads(gzip.decompress((DEST / "signatures_v1.json.gz").read_bytes()))
    out = {}
    for split, doms in blob["splits"].items():
        dr, helix, strand, nsep, dom_id = [], [], [], [], []
        for di, d in enumerate(doms):
            if "failure" in d or d.get("n_residues_kept", 0) == 0:
                continue
            r = analyze_pair(d, (413, 450), "hard", s)
            if r is None:
                continue
            cell = r["cell"]
            tabs = {T: replica_table(d, T, "hard") for T in (413, 450)}
            sig = {}
            for T in (413, 450):
                rows = [tabs[T][rp][cell]["residual"] for rp in tabs[T]
                        if tabs[T][rp][cell]["n"] >= s["bins"]["min_frames_per_replica"]]
                sig[T] = np.asarray(rows).mean(0)
            delta = sig[450] - sig[413]
            _, classes, mean_sep = per_residue_meta(d["system"], root)
            dr.append(delta); helix.append(classes["H"].astype(float))
            strand.append(classes["E"].astype(float)); nsep.append(mean_sep)
            dom_id.append(np.full(len(delta), di))
        out[split] = {k: np.concatenate(v) for k, v in
                      dict(dr=dr, helix=helix, strand=strand, nsep=nsep, dom=dom_id).items()}
    return out


def fit(d, seed=20261130, draws=5000):
    X = np.column_stack([np.ones_like(d["dr"]), d["helix"], d["strand"], d["nsep"]])
    y = d["dr"]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    # domain-cluster bootstrap
    rng = np.random.default_rng(seed)
    doms = np.unique(d["dom"])
    idx_by = {u: np.flatnonzero(d["dom"] == u) for u in doms}
    coefs = []
    for _ in range(draws):
        pick = rng.choice(doms, len(doms))
        rows = np.concatenate([idx_by[u] for u in pick])
        coefs.append(np.linalg.lstsq(X[rows], y[rows], rcond=None)[0])
    coefs = np.asarray(coefs)
    ci = np.quantile(coefs, [.025, .975], axis=0)
    names = ["intercept", "is_helix", "is_strand", "native_sep"]
    return {n: dict(beta=float(b), ci=[float(ci[0, i]), float(ci[1, i])])
            for i, (n, b) in enumerate(zip(names, beta))}


def main():
    data_ = collect()
    result = {}
    for split, d in data_.items():
        # raw helix vs strand mean delta for reference
        hm = d["dr"][d["helix"] > 0].mean(); em = d["dr"][d["strand"] > 0].mean()
        result[split] = dict(n_residues=int(len(d["dr"])), n_domains=int(len(np.unique(d["dom"]))),
                             raw_delta_helix=float(hm), raw_delta_strand=float(em),
                             raw_helix_minus_strand=float(hm - em),
                             native_sep_helix=float(d["nsep"][d["helix"] > 0].mean()),
                             native_sep_strand=float(d["nsep"][d["strand"] > 0].mean()),
                             regression=fit(d))
    (DEST / "attribution_v1.json").write_text(json.dumps(result, indent=1))
    for split, r in result.items():
        print(split, "nres", r["n_residues"], "raw H-E", round(r["raw_helix_minus_strand"], 5),
              "sep H/E", round(r["native_sep_helix"], 1), round(r["native_sep_strand"], 1))
        for k, v in r["regression"].items():
            print("   ", k, round(v["beta"], 5), [round(x, 5) for x in v["ci"]])


if __name__ == "__main__":
    main()
