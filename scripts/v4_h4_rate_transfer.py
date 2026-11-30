"""H4 rate-scaling transfer (results/v4/h4_rate_transfer/spec_v1.json).

collect: per-trajectory Q series at all five temperatures (read-only frames).
score:   frozen arms R0/R1/R2 and oracles O1/O2 on 450 K validation clusters.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro
from scripts.v4_h4_reorganization import toml_mdcath

DEST = Path("results/v4/h4_rate_transfer")
RAW = DEST / "series_v1.json.gz"
TEMPS = [320, 348, 379, 413, 450]
QS = np.round(np.arange(.1, .91, .1), 2)
TRAIN_H = [2, 5, 10, 20, 35, 50, 75, 100, 150, 200]
EVAL_H = [10, 50]
GRID = np.exp(np.linspace(np.log(.05), np.log(20), 61))


def read_one(job):
    root, rec = job
    t0 = perf_counter()
    out = dict(cluster=rec["cluster"], system=rec["system"])
    try:
        import h5py
        with h5py.File(Path(root) / f"mdcath_dataset_{rec['system']}.h5", "r") as f:
            g = data.md_group(f)
            records = data.mdcath_pdb_records(g)
            ca = np.asarray([i for i, l in enumerate(records) if l[12:16].strip() == "CA"])
            ref = np.asarray([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in records])[ca] * .1
            edges, lengths = native_edges(ref)
            if len(edges) < 10:
                return {**out, "failure": "too_few_native_edges"}, perf_counter() - t0
            out["Q"] = {}
            for T in TEMPS:
                for r in range(5):
                    if str(r) not in g[str(T)]:
                        continue
                    xyz = g[str(T)][str(r)]["coords"][:, ca, :] * .1
                    out["Q"][f"{T}_{r}"] = np.round(ro.formed(xyz, edges, lengths).mean(1), 5).tolist()
    except Exception as exc:  # noqa: BLE001
        return {**out, "failure": f"{type(exc).__name__}: {exc}"}, perf_counter() - t0
    return out, perf_counter() - t0


def collect():
    roster = json.loads(Path("results/v4/h4_reorganization/roster_v1.json").read_bytes())
    root = toml_mdcath()
    out, cost = {"splits": {}}, {}
    for split in ("train", "validation"):
        t = perf_counter()
        with ProcessPoolExecutor(64) as ex:
            res = list(ex.map(read_one, [(root, rec) for rec in roster[split]]))
        out["splits"][split] = [r for r, _ in res]
        cost[split] = dict(wall_s=perf_counter() - t, worker_s=sum(d for _, d in res), n=len(res),
                           failures=[[r["system"], r["failure"]] for r, _ in res if "failure" in r])
    RAW.write_bytes(gzip.compress(json.dumps(out).encode()))
    (DEST / "coverage_v1.json").write_text(json.dumps(dict(cost=cost, raw_sha256=sha256(RAW.read_bytes()).hexdigest()), indent=1))
    print({k: (v["n"], len(v["failures"]), round(v["wall_s"])) for k, v in cost.items()})


def windows(doms, T, horizons, with_T=False):
    X, y, cl, hh = [], [], [], []
    for d in doms:
        if "failure" in d:
            continue
        for key, q in d["Q"].items():
            if int(key.split("_")[0]) != T:
                continue
            q = np.asarray(q)
            for t in range(9, len(q), 10):
                lag = q[t - 9:t + 1][::-1]
                f = [lag[0], lag[1], lag[2], lag[4], lag[9], lag.mean()]
                for h in horizons:
                    if t + h < len(q):
                        X.append(f + [h] + ([T] if with_T else [])); y.append(q[t + h] - q[t])
                        cl.append(d["cluster"]); hh.append(h)
    return np.asarray(X), np.asarray(y), np.asarray(cl), np.asarray(hh)


def fit(X, y):
    """Serial over quantiles in the main process; HGB itself is OpenMP-parallel.
    (A fork pool crashed: libgomp is already initialized in the parent by predict.)"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y = np.ascontiguousarray(X, np.float32), np.asarray(y, np.float32)
    return [HistGradientBoostingRegressor(loss="quantile", quantile=float(a), max_iter=300,
                                          learning_rate=.05, random_state=0).fit(X, y) for a in QS]


def predict(models, X):
    return np.sort(np.column_stack([m.predict(X) for m in models]), axis=1)


def qscore(pred, y):
    u = y[:, None] - pred
    return 2 * np.mean(np.maximum(QS * u, (QS - 1) * u), axis=1)


def per_cluster(s, cl, hh):
    """Cluster-equal score per horizon, then mean over EVAL_H; returns {cluster: score}."""
    out = {}
    for c in np.unique(cl):
        m = cl == c
        vals = [s[m & (hh == h)].mean() for h in EVAL_H if (m & (hh == h)).any()]
        if len(vals) == len(EVAL_H):
            out[c] = float(np.mean(vals))
    return out


def scaled(X, s):
    Z = X.copy(); Z[:, 6] = X[:, 6] * s
    return Z


def choose_s(models, X, y, cl, hh):
    best = min(GRID, key=lambda s: np.mean(list(per_cluster(qscore(predict(models, scaled(X, s)), y), cl, hh).values())))
    return float(best)


def boot(d, draws=10000, seed=20261130):
    d = np.asarray(d)
    m = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1)
    return float(d.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def score():
    blob = json.loads(gzip.decompress(RAW.read_bytes()))
    tr, va = blob["splits"]["train"], blob["splits"]["validation"]
    t0 = perf_counter()
    base = fit(*windows(tr, 413, TRAIN_H)[:2])
    s_fit = {413: 1.0}
    for T in (320, 348, 379):
        s_fit[T] = choose_s(base, *windows(tr, T, EVAL_H))
    Ts = np.asarray(sorted(s_fit)); ls = np.log([s_fit[T] for T in Ts])
    b, a = np.polyfit(1 / Ts, ls, 1)
    s450 = float(np.exp(a + b / 450))
    s_oracle = choose_s(base, *windows(tr, 450, EVAL_H))
    # R2: temperature as feature, 320-413 K
    parts = [windows(tr, T, TRAIN_H, with_T=True)[:2] for T in (320, 348, 379, 413)]
    r2 = fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    o2 = fit(*windows(tr, 450, TRAIN_H)[:2])
    fit_s = perf_counter() - t0
    Xv, yv, cv, hv = windows(va, 450, EVAL_H)
    XvT = np.column_stack([Xv, np.full(len(Xv), 450.)])
    arms = dict(R0_no_scaling=predict(base, Xv), R1_arrhenius=predict(base, scaled(Xv, s450)),
                R2_temperature_feature=predict(r2, XvT), O1_scaling_oracle=predict(base, scaled(Xv, s_oracle)),
                O2_in_temperature=predict(o2, Xv))
    pc = {k: per_cluster(qscore(p, yv), cv, hv) for k, p in arms.items()}
    common = sorted(set.intersection(*[set(v) for v in pc.values()]))
    S = {k: np.asarray([v[c] for c in common]) for k, v in pc.items()}
    per_h = {k: {str(h): float(np.mean([qscore(p, yv)[(cv == c) & (hv == h)].mean() for c in common])) for h in EVAL_H}
             for k, p in arms.items()}
    R0, R1, R2, O1, O2 = (S[k] for k in arms)
    res = dict(spec_sha256=sha256((DEST / "spec_v1.json").read_bytes()).hexdigest(), raw_sha256=sha256(RAW.read_bytes()).hexdigest(),
               fit_wall_s=fit_s, n_clusters=len(common), n_windows=int(len(yv)),
               s_fit={str(k): v for k, v in s_fit.items()}, arrhenius=dict(a=float(a), b=float(b), Ea_over_R_K=float(-b)),
               s450_extrapolated=s450, s450_oracle=s_oracle,
               mean={k: float(v.mean()) for k, v in S.items()}, per_horizon=per_h,
               R1_vs_R0=boot(R0 - R1), R1_vs_R2=boot(R2 - R1), O1_vs_O2=boot(O1 - O2),
               rel_R1_vs_R0=float((R0 - R1).mean() / R0.mean()), rel_R1_vs_R2=float((R2 - R1).mean() / R2.mean()),
               gap_closed=float((R0 - R1).mean() / (R0 - O2).mean()), scaling_sufficiency=float((O1 - O2).mean() / O2.mean()),
               rel_R2_vs_O2=float((R2 - O2).mean() / O2.mean()), rel_R1_vs_O2=float((R1 - O2).mean() / O2.mean()))
    ok = lambda d, r: r >= .05 and d[1][0] > 0
    res["decision"] = "GO" if ok(res["R1_vs_R0"], res["rel_R1_vs_R0"]) and ok(res["R1_vs_R2"], res["rel_R1_vs_R2"]) else "NO_GO"
    (DEST / "result_v1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("spec_sha256", "raw_sha256")}, indent=1))


if __name__ == "__main__":
    ap = ArgumentParser(); ap.add_argument("stage", choices=["collect", "score"])
    collect() if ap.parse_args().stage == "collect" else score()
