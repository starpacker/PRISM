"""H4c order view: reconstruct q_H(Q) and q_E(Q) along the global unfolding coordinate Q
and test whether helix native structure is lost *earlier relative to Q* as temperature rises,
while strand loss tracks Q. Reads the frozen signature blob only (no frames).

Per domain and temperature, at each Q bin, q_class = mean over eligible replicas of
(mean_q + residual_class). The bin's own mean_q is the x-coordinate (removes the within-bin
Q-mismatch confound). We summarise each curve by the helix/strand gap g = q_E - q_H at a
common Q bin and track g and the two curves across the temperature ladder.
"""

import gzip
import json
from pathlib import Path

import numpy as np

DEST = Path("results/v4/h4_reorganization")
TEMPS = [348, 379, 413, 450]
MIN_FRAMES, MIN_REPS = 10, 3


def domain_curve(d, T):
    """Per bin: (mean_q, q_H, q_E) averaged over eligible replicas, or None."""
    reps = d["temps"].get(str(T), {})
    out = []
    for bn in range(4):
        rows = [r["hard"][bn] for r in reps.values()
                if r["hard"][bn]["n"] >= MIN_FRAMES and r["hard"][bn].get("H") is not None
                and r["hard"][bn].get("E") is not None and "mean_q" in r["hard"][bn]]
        if len(rows) >= MIN_REPS:
            mq = np.mean([x["mean_q"] for x in rows])
            out.append((float(mq), float(np.mean([x["mean_q"] + x["H"] for x in rows])),
                        float(np.mean([x["mean_q"] + x["E"] for x in rows]))))
        else:
            out.append(None)
    return out


def bootstrap(values, draws=10000, seed=20261130):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    m = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return float(values.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    blob = json.loads(gzip.decompress((DEST / "signatures_v1.json.gz").read_bytes()))
    out = {}
    for split, doms in blob["splits"].items():
        # choose the common bin where all four temps are eligible in the most domains
        counts = np.zeros(4, int)
        curves = {}
        for d in doms:
            if "failure" in d or d.get("n_residues_kept", 0) == 0:
                continue
            cs = {T: domain_curve(d, T) for T in TEMPS}
            curves[d["system"]] = cs
            for bn in range(4):
                if all(cs[T][bn] is not None for T in TEMPS):
                    counts[bn] += 1
        bn = int(np.argmax(counts))
        # per temperature: q_H, q_E, gap g=q_E-q_H, and the actual mean_q at this bin
        qH = {T: [] for T in TEMPS}; qE = {T: [] for T in TEMPS}
        gap = {T: [] for T in TEMPS}; mq = {T: [] for T in TEMPS}
        # per-domain slope of gap vs T, and slope of q_H vs T, q_E vs T
        slope_gap, slope_qH, slope_qE = [], [], []
        for sysid, cs in curves.items():
            if any(cs[T][bn] is None for T in TEMPS):
                continue
            gseq, hseq, eseq, mseq = [], [], [], []
            for T in TEMPS:
                m, h, e = cs[T][bn]
                qH[T].append(h); qE[T].append(e); gap[T].append(e - h); mq[T].append(m)
                gseq.append(e - h); hseq.append(h); eseq.append(e); mseq.append(m)
            slope_gap.append(np.polyfit(TEMPS, gseq, 1)[0])
            slope_qH.append(np.polyfit(TEMPS, hseq, 1)[0])
            slope_qE.append(np.polyfit(TEMPS, eseq, 1)[0])
        out[split] = dict(
            bin=bn, bin_counts=counts.tolist(), n_domains=len(slope_gap),
            per_temperature={str(T): dict(mean_q=bootstrap(mq[T])[0], q_helix=bootstrap(qH[T])[0],
                                          q_strand=bootstrap(qE[T])[0], gap=bootstrap(gap[T])) for T in TEMPS},
            slope_gap_per_K=dict(zip(("mean", "ci"), bootstrap(slope_gap))),
            slope_qH_per_K=dict(zip(("mean", "ci"), bootstrap(slope_qH))),
            slope_qE_per_K=dict(zip(("mean", "ci"), bootstrap(slope_qE))),
            frac_gap_increasing=float(np.mean(np.asarray(slope_gap) > 0)))
    (DEST / "loss_order_v1.json").write_text(json.dumps(out, indent=1))
    for split, r in out.items():
        print(split, "bin", r["bin"], "n", r["n_domains"])
        for T in TEMPS:
            p = r["per_temperature"][str(T)]
            print("   T%d meanQ %.3f  q_H %.3f  q_E %.3f  gap %.3f" % (T, p["mean_q"], p["q_helix"], p["q_strand"], p["gap"][0]))
        print("   slope gap/K %.2e %s | q_H/K %.2e %s | q_E/K %.2e %s | gap-up frac %.2f" % (
            r["slope_gap_per_K"]["mean"], [round(x, 7) for x in r["slope_gap_per_K"]["ci"]],
            r["slope_qH_per_K"]["mean"], [round(x, 7) for x in r["slope_qH_per_K"]["ci"]],
            r["slope_qE_per_K"]["mean"], [round(x, 7) for x in r["slope_qE_per_K"]["ci"]],
            r["frac_gap_increasing"]))


if __name__ == "__main__":
    main()
