"""H4c robustness: is the helix/strand temperature effect confounded by contact degree
(burial)? Strands pack with more native contacts than surface helices, so "strand more
heat-stable" could be "high-degree residues more heat-stable". Add per-residue native-edge
count (degree) to the attribution regression, and report H-E within degree strata.

Reuses the frozen signature blob and reference PDBs only (no coordinate frames).
"""

import json
from pathlib import Path

import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro
from scripts.v4_h4_reorganization import spec, replica_table, analyze_pair, ss_classes, toml_mdcath

DEST = Path("results/v4/h4_reorganization")


def meta(system, root):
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
    mask = inc > 0
    mean_sep = mask @ sep / mask.sum(1)
    degree = mask.sum(1).astype(float)  # native-edge count per kept residue
    return classes, mean_sep, degree


def collect():
    s = spec()
    root = toml_mdcath()
    import gzip
    blob = json.loads(gzip.decompress((DEST / "signatures_v1.json.gz").read_bytes()))
    out = {}
    for split, doms in blob["splits"].items():
        cols = {k: [] for k in ("dr", "helix", "strand", "nsep", "deg", "dom")}
        for di, d in enumerate(doms):
            if "failure" in d or d.get("n_residues_kept", 0) == 0:
                continue
            r = analyze_pair(d, (413, 450), "hard", s)
            if r is None:
                continue
            cell = r["cell"]
            tabs = {T: replica_table(d, T, "hard") for T in (413, 450)}
            sig = {T: np.asarray([tabs[T][rp][cell]["residual"] for rp in tabs[T]
                                  if tabs[T][rp][cell]["n"] >= s["bins"]["min_frames_per_replica"]]).mean(0)
                   for T in (413, 450)}
            delta = sig[450] - sig[413]
            classes, mean_sep, degree = meta(d["system"], root)
            cols["dr"].append(delta); cols["helix"].append(classes["H"].astype(float))
            cols["strand"].append(classes["E"].astype(float)); cols["nsep"].append(mean_sep)
            cols["deg"].append(degree); cols["dom"].append(np.full(len(delta), di))
        out[split] = {k: np.concatenate(v) for k, v in cols.items()}
    return out


def fit(d, cols, seed=20261130, draws=5000):
    X = np.column_stack([np.ones_like(d["dr"])] + [d[c] for c in cols])
    y = d["dr"]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    doms = np.unique(d["dom"])
    idx = {u: np.flatnonzero(d["dom"] == u) for u in doms}
    cf = []
    for _ in range(draws):
        rows = np.concatenate([idx[u] for u in rng.choice(doms, len(doms))])
        cf.append(np.linalg.lstsq(X[rows], y[rows], rcond=None)[0])
    cf = np.asarray(cf); ci = np.quantile(cf, [.025, .975], axis=0)
    names = ["intercept"] + cols
    return {n: dict(beta=float(beta[i]), ci=[float(ci[0, i]), float(ci[1, i])]) for i, n in enumerate(names)}


def strata(d):
    """H-E of delta_r within terciles of contact degree (pooled residues)."""
    deg = d["deg"]; q = np.quantile(deg, [1 / 3, 2 / 3])
    out = {}
    for name, lo, hi in [("low", -np.inf, q[0]), ("mid", q[0], q[1]), ("high", q[1], np.inf)]:
        m = (deg > lo) & (deg <= hi) if name != "low" else deg <= q[0]
        h = d["dr"][m & (d["helix"] > 0)]; e = d["dr"][m & (d["strand"] > 0)]
        out[name] = dict(deg_range=[float(deg[m].min()), float(deg[m].max())], n_h=int(len(h)), n_e=int(len(e)),
                         helix=float(h.mean()), strand=float(e.mean()), h_minus_e=float(h.mean() - e.mean()))
    return out


def main():
    data_ = collect()
    result = {}
    for split, d in data_.items():
        result[split] = dict(
            n_residues=int(len(d["dr"])), n_domains=int(len(np.unique(d["dom"]))),
            deg_helix=float(d["deg"][d["helix"] > 0].mean()), deg_strand=float(d["deg"][d["strand"] > 0].mean()),
            regression_with_degree=fit(d, ["helix", "strand", "nsep", "deg"]),
            degree_strata=strata(d))
    (DEST / "attribution_degree_v1.json").write_text(json.dumps(result, indent=1))
    for split, r in result.items():
        print(split, "deg H/E %.1f/%.1f" % (r["deg_helix"], r["deg_strand"]))
        for k, v in r["regression_with_degree"].items():
            print("   ", k, round(v["beta"], 5), [round(x, 5) for x in v["ci"]])
        for name, v in r["degree_strata"].items():
            print("    stratum", name, "deg", v["deg_range"], "H-E %.5f" % v["h_minus_e"], "(nH %d nE %d)" % (v["n_h"], v["n_e"]))


if __name__ == "__main__":
    main()
