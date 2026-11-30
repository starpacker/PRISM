"""H4c monotonic check: does the helix/strand divergence strengthen across the full
temperature ladder (348/379/413/450 K), not just the 413->450 step?

Per domain, at a fixed Q bin where all four temperatures are eligible (>=3 reps, >=10
frames), compute H-E = mean residual over helix residues minus over strand residues at
each temperature, then fit a per-domain slope of (H-E) vs temperature. Aggregate slopes
across domains with a domain bootstrap. Reads the frozen signature blob only.
"""

import gzip
import json
from pathlib import Path

import numpy as np

DEST = Path("results/v4/h4_reorganization")
TEMPS = [348, 379, 413, 450]
MIN_FRAMES, MIN_REPS = 10, 3


def he_at(reps_mode, bn):
    """Mean over eligible replicas of (H residual - E residual) in bin bn, or None."""
    vals = [r[bn]["H"] - r[bn]["E"] for r in reps_mode.values()
            if r[bn]["n"] >= MIN_FRAMES and r[bn].get("H") is not None and r[bn].get("E") is not None]
    return float(np.mean(vals)) if len(vals) >= MIN_REPS else None


def best_common_bin(doms):
    """Bin with the most domains eligible at all four temperatures."""
    counts = np.zeros(4, int)
    for d in doms:
        if "failure" in d or d.get("n_residues_kept", 0) == 0:
            continue
        for bn in range(4):
            if all(he_at({r: v["hard"] for r, v in d["temps"].get(str(T), {}).items()}, bn) is not None
                   for T in TEMPS):
                counts[bn] += 1
    return int(np.argmax(counts)), counts.tolist()


def slopes(doms, bn):
    rows = []
    for d in doms:
        if "failure" in d or d.get("n_residues_kept", 0) == 0:
            continue
        he = [he_at({r: v["hard"] for r, v in d["temps"].get(str(T), {}).items()}, bn) for T in TEMPS]
        if any(x is None for x in he):
            continue
        slope = np.polyfit(TEMPS, he, 1)[0]
        rows.append((d["system"], slope, he))
    return rows


def bootstrap(values, draws=10000, seed=20261130):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    m = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return float(values.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    blob = json.loads(gzip.decompress((DEST / "signatures_v1.json.gz").read_bytes()))
    out = {}
    for split, doms in blob["splits"].items():
        bn, counts = best_common_bin(doms)
        rows = slopes(doms, bn)
        sl = [s for _, s, _ in rows]
        mean_slope, ci = bootstrap(sl)
        he_by_T = {T: bootstrap([he[i] for _, _, he in rows]) for i, T in enumerate(TEMPS)}
        out[split] = dict(bin=bn, bin_counts=counts, n_domains=len(rows),
                          mean_slope_per_K=mean_slope, slope_ci=ci,
                          frac_negative=float(np.mean(np.asarray(sl) < 0)),
                          he_by_temperature={str(T): dict(mean=v[0], ci=v[1]) for T, v in he_by_T.items()})
    (DEST / "temperature_trend_v1.json").write_text(json.dumps(out, indent=1))
    for split, r in out.items():
        print(split, "bin", r["bin"], "n", r["n_domains"], "slope/K %.2e" % r["mean_slope_per_K"],
              [round(x, 7) for x in r["slope_ci"]], "neg frac %.2f" % r["frac_negative"])
        print("   H-E by T:", {T: round(v["mean"], 4) for T, v in r["he_by_temperature"].items()})


if __name__ == "__main__":
    main()
