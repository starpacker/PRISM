"""H4c generality across structural classes.

Is the ~2x helix-vs-strand heat sensitivity a property of the SS class itself, or only a
relative effect inside mixed alpha/beta domains? Classify each domain by the reference-DSSP
composition of its kept residues (mainly-alpha, mainly-beta, mixed), then for each class
fit per-domain temperature slopes of the absolute per-class native retention
q_c = mean_q + residual_c at the highest common Q bin across 348/379/413/450 K.
Slopes are computed per class separately (a domain needs only that class present), so
all-alpha and all-beta domains contribute. Reads the frozen signature blob and reference
PDBs only (no coordinate frames). Class thresholds are fixed here before running.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro
from scripts.v4_h4_reorganization import ss_classes, toml_mdcath

DEST = Path("results/v4/h4_reorganization")
TEMPS = [348, 379, 413, 450]
MIN_FRAMES, MIN_REPS = 10, 3
MIN_CLASS_RES = 3          # same rule as H4c (>=3 residues in a class)
MAJOR, MINOR = 0.30, 0.10  # mainly-X: X fraction >= 0.30 and other < 0.10; mixed: both >= 0.15
MIXED = 0.15


def composition(system, root):
    import h5py
    with h5py.File(Path(root) / f"mdcath_dataset_{system}.h5", "r") as f:
        g = data.md_group(f)
        records = data.mdcath_pdb_records(g)
        ca = np.asarray([i for i, l in enumerate(records) if l[12:16].strip() == "CA"])
        ref = np.asarray([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in records])[ca] * .1
        edges, _ = native_edges(ref)
        keep, _ = ro.residue_incidence(edges, len(ca))
        c = ss_classes(records, ca, keep)
    n = len(c["H"])
    return dict(n=n, nH=int(c["H"].sum()), nE=int(c["E"].sum()),
                fH=float(c["H"].mean()) if n else 0., fE=float(c["E"].mean()) if n else 0.)


def label(c):
    if c["fH"] >= MAJOR and c["fE"] < MINOR:
        return "mainly_alpha"
    if c["fE"] >= MAJOR and c["fH"] < MINOR:
        return "mainly_beta"
    if c["fH"] >= MIXED and c["fE"] >= MIXED:
        return "mixed"
    return "other"


def class_curve(d, T, cls):
    """Per bin: q_cls averaged over eligible replicas, or None."""
    reps = d["temps"].get(str(T), {})
    out = []
    for bn in range(4):
        rows = [r["hard"][bn] for r in reps.values()
                if r["hard"][bn]["n"] >= MIN_FRAMES and r["hard"][bn].get(cls) is not None
                and "mean_q" in r["hard"][bn]]
        out.append((float(np.mean([x["mean_q"] for x in rows])),
                    float(np.mean([x["mean_q"] + x[cls] for x in rows]))) if len(rows) >= MIN_REPS else None)
    return out


def bootstrap(v, draws=10000, seed=20261130):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None, [None, None]
    m = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(1)
    return float(v.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def slopes(doms, comp, cls, group):
    """Per-domain slope of q_cls vs T at the per-domain highest bin eligible at all temps."""
    rows = []
    for d in doms:
        c = comp.get(d["system"])
        if c is None or label(c) not in group or c["n" + cls] < MIN_CLASS_RES:
            continue
        cs = {T: class_curve(d, T, cls) for T in TEMPS}
        common = [bn for bn in range(4) if all(cs[T][bn] is not None for T in TEMPS)]
        if not common:
            continue
        bn = max(common)  # coverage-only rule: highest common bin
        q = [cs[T][bn][1] for T in TEMPS]
        mq = [cs[T][bn][0] for T in TEMPS]
        rows.append(dict(system=d["system"], bin=bn, slope=float(np.polyfit(TEMPS, q, 1)[0]),
                         mq_slope=float(np.polyfit(TEMPS, mq, 1)[0])))
    return rows


def _comp(job):
    system, root = job
    try:
        return system, composition(system, root)
    except Exception as e:  # recorded, not hidden
        return system, dict(failure=repr(e))


def main():
    from multiprocessing import Pool
    blob = json.loads(gzip.decompress((DEST / "signatures_v1.json.gz").read_bytes()))
    root = toml_mdcath()
    out = dict(thresholds=dict(major=MAJOR, minor=MINOR, mixed=MIXED, min_class_res=MIN_CLASS_RES),
               note="slope of q_class (absolute) and of residual_class = q_class - mean_q (Q-matched) vs T; per-domain highest bin common to 348-450 K",
               splits={})
    for split, doms in blob["splits"].items():
        doms = [d for d in doms if "failure" not in d and d.get("n_residues_kept", 0) > 0]
        with Pool(48) as p:
            comp = dict(p.map(_comp, [(d["system"], root) for d in doms]))
        fails = [s for s, c in comp.items() if "failure" in c]
        comp = {s: c for s, c in comp.items() if "failure" not in c}
        counts = {}
        for c in comp.values():
            counts[label(c)] = counts.get(label(c), 0) + 1
        res = dict(class_counts=counts, composition_failures=fails, groups={})
        for gname, group in [("mainly_alpha", {"mainly_alpha"}), ("mainly_beta", {"mainly_beta"}),
                             ("mixed", {"mixed"}), ("all", {"mainly_alpha", "mainly_beta", "mixed", "other"})]:
            g = {}
            for cls in ("H", "E"):
                rows = slopes(doms, comp, cls, group)
                if not rows:
                    continue
                s = [r["slope"] for r in rows]; rs = [r["slope"] - r["mq_slope"] for r in rows]
                g[cls] = dict(n=len(rows), q_slope=bootstrap(s), resid_slope=bootstrap(rs),
                              meanQ_slope=bootstrap([r["mq_slope"] for r in rows])[0])
            res["groups"][gname] = g
        out["splits"][split] = res
    (DEST / "composition_v1.json").write_text(json.dumps(out, indent=1))
    for split, r in out["splits"].items():
        print(split, r["class_counts"], "fail", len(r["composition_failures"]))
        for gname, g in r["groups"].items():
            for cls, v in g.items():
                print("  %-13s %s n=%3d q/K %.2e %s | resid/K %.2e %s | Q/K %.1e" % (
                    gname, cls, v["n"], v["q_slope"][0], [round(x, 6) for x in v["q_slope"][1]],
                    v["resid_slope"][0], [round(x, 6) for x in v["resid_slope"][1]], v["meanQ_slope"]))


if __name__ == "__main__":
    main()
