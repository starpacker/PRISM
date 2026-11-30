"""H4 rate-scaling transfer v2: held-out 320 K, gap-fraction gate (spec_v2.json)."""
import gzip, json
from hashlib import sha256
from time import perf_counter
import numpy as np
from scripts.v4_h4_rate_transfer import (DEST, RAW, TRAIN_H, EVAL_H, windows, fit, predict, qscore,
                                         per_cluster, scaled, choose_s, boot)

TARGET, SOURCES = 320, (348, 379, 450)


def main():
    blob = json.loads(gzip.decompress(RAW.read_bytes()))
    tr, va = blob["splits"]["train"], blob["splits"]["validation"]
    t0 = perf_counter()
    base = fit(*windows(tr, 413, TRAIN_H)[:2])
    s_fit = {413: 1.0}
    for T in SOURCES:
        s_fit[T] = choose_s(base, *windows(tr, T, EVAL_H))
    Ts = np.asarray(sorted(s_fit)); b, a = np.polyfit(1 / Ts, np.log([s_fit[T] for T in Ts]), 1)
    s_ext = float(np.exp(a + b / TARGET))
    s_or = choose_s(base, *windows(tr, TARGET, EVAL_H))
    parts = [windows(tr, T, TRAIN_H, with_T=True)[:2] for T in (348, 379, 413, 450)]
    r2 = fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    o2 = fit(*windows(tr, TARGET, TRAIN_H)[:2])
    fit_s = perf_counter() - t0
    Xv, yv, cv, hv = windows(va, TARGET, EVAL_H)
    arms = dict(R0_no_scaling=predict(base, Xv), R1_arrhenius=predict(base, scaled(Xv, s_ext)),
                R2_temperature_feature=predict(r2, np.column_stack([Xv, np.full(len(Xv), float(TARGET))])),
                O1_scaling_oracle=predict(base, scaled(Xv, s_or)), O2_in_temperature=predict(o2, Xv))
    pc = {k: per_cluster(qscore(p, yv), cv, hv) for k, p in arms.items()}
    common = sorted(set.intersection(*[set(v) for v in pc.values()]))
    R0, R1, R2, O1, O2 = (np.asarray([pc[k][c] for c in common]) for k in arms)
    rng = np.random.default_rng(20261130); idx = rng.integers(0, len(common), (10000, len(common)))
    gc = (R0 - R1)[idx].mean(1) / (R0 - O2)[idx].mean(1)
    res = dict(spec_sha256=sha256((DEST / "spec_v2.json").read_bytes()).hexdigest(), fit_wall_s=fit_s,
               n_clusters=len(common), n_windows=int(len(yv)), s_fit={str(k): v for k, v in s_fit.items()},
               Ea_over_R_K=float(-b), s320_extrapolated=s_ext, s320_oracle=s_or,
               mean={k: float(np.mean(list(pc[k][c] for c in common))) for k in arms},
               headroom_R0_minus_O2=boot(R0 - O2), rel_headroom=float((R0 - O2).mean() / O2.mean()),
               R1_vs_R0=boot(R0 - R1), R1_vs_R2=boot(R2 - R1), O1_vs_O2=boot(O1 - O2),
               gap_closed=float((R0 - R1).mean() / (R0 - O2).mean()),
               gap_closed_ci=[float(np.quantile(gc, .025)), float(np.quantile(gc, .975))],
               oracle_gap_closed=float((R0 - O1).mean() / (R0 - O2).mean()),
               scaling_sufficiency=float((O1 - O2).mean() / O2.mean()))
    if not res["headroom_R0_minus_O2"][1][0] > 0:
        res["decision"] = "INSUFFICIENT"
    else:
        res["decision"] = "GO" if res["gap_closed_ci"][0] >= .5 and res["R1_vs_R2"][1][0] > 0 else "NO_GO"
    (DEST / "result_v2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
