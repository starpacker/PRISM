"""H4c predictive admission (results/v4/h4_predictive/spec_v1.json).

collect: per trajectory, per-frame Q, q_H, q_E, q_A, q_B (read-only frames).
score:   frozen arms A0/A1/A2, quantile HGB, discovery (GroupKFold on train) and
         replication (train -> validation), paired cluster bootstrap gate.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro
from scripts.v4_h4_reorganization import ss_classes, toml_mdcath

DEST = Path("results/v4/h4_predictive")
SPEC = json.loads((DEST / "spec_v1.json").read_bytes())
RAW = DEST / "series_v1.json.gz"
QS = np.round(np.arange(.1, .91, .1), 2)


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
            keep, inc = ro.residue_incidence(edges, len(ca))
            if len(keep) == 0:
                return {**out, "failure": "empty_signature"}, perf_counter() - t0
            cl = ss_classes(records, ca, keep)
            if cl is None:
                return {**out, "failure": "dssp_atoms_missing"}, perf_counter() - t0
            rng = np.random.default_rng(int(sha256(rec["system"].encode()).hexdigest()[:8], 16))
            perm = rng.permutation(len(keep))
            nH, nE = int(cl["H"].sum()), int(cl["E"].sum())
            A = np.zeros(len(keep), bool); A[perm[:nH]] = True
            B = np.zeros(len(keep), bool); B[perm[nH:nH + nE]] = True
            groups = dict(H=cl["H"], E=cl["E"], A=A, B=B)
            out.update(nH=nH, nE=nE, n_kept=int(len(keep)), traj={})
            for T in SPEC["temperatures_K"]:
                for r in SPEC["replicas"]:
                    if str(r) not in g[str(T)]:
                        continue
                    xyz = g[str(T)][str(r)]["coords"][:, ca, :] * .1
                    st = ro.formed(xyz, edges, lengths)
                    q, resid, _ = ro.frame_observables(st, edges, inc)
                    qi = resid + q[:, None]
                    row = dict(Q=np.round(q, 5).tolist())
                    for k, m in groups.items():
                        row[k] = np.round(qi[:, m].mean(1), 5).tolist() if m.any() else None
                    out["traj"][f"{T}_{r}"] = row
    except Exception as exc:  # noqa: BLE001
        return {**out, "failure": f"{type(exc).__name__}: {exc}"}, perf_counter() - t0
    return out, perf_counter() - t0


def collect(workers=64):
    roster = json.loads(Path("results/v4/h4_reorganization/roster_v1.json").read_bytes())
    root = toml_mdcath()
    out, cost = {"splits": {}}, {}
    for split in ("train", "validation"):
        t = perf_counter()
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(read_one, [(root, rec) for rec in roster[split]]))
        out["splits"][split] = [r for r, _ in res]
        cost[split] = dict(wall_s=perf_counter() - t, worker_s=sum(d for _, d in res), n=len(res),
                           failures=[[r["system"], r["failure"]] for r, _ in res if "failure" in r])
    RAW.write_bytes(gzip.compress(json.dumps(out).encode()))
    (DEST / "coverage_v1.json").write_text(json.dumps(dict(cost=cost, raw_sha256=sha256(RAW.read_bytes()).hexdigest()), indent=1))
    print({k: (v["n"], len(v["failures"]), round(v["wall_s"])) for k, v in cost.items()})


def windows(doms):
    """Rows per horizon: features per arm, target, cluster id, temperature, mixed flag."""
    hist = 10
    out = {h: dict(A0=[], A1=[], A2=[], y=[], cl=[], T=[], mixed=[]) for h in (10, 50)}
    for d in doms:
        if "failure" in d:
            continue
        mixed = d["nH"] / d["n_kept"] >= .15 and d["nE"] / d["n_kept"] >= .15
        for key, tr in d["traj"].items():
            T = int(key.split("_")[0])
            Q = np.asarray(tr["Q"])
            nan = np.full(len(Q), np.nan)
            g = {k: (np.asarray(tr[k]) if tr[k] is not None else nan) for k in "HEAB"}
            for t in range(hist - 1, len(Q), 10):
                lagsQ = Q[t - hist + 1:t + 1][::-1]
                a0 = list(lagsQ) + [lagsQ.mean(), T]
                ex = lambda a, b: [g[a][t], g[a][t - 4], g[a][t - 9], g[b][t], g[b][t - 4], g[b][t - 9]]
                for h in (10, 50):
                    if t + h >= len(Q):
                        continue
                    o = out[h]
                    o["A0"].append(a0); o["A1"].append(a0 + ex("H", "E")); o["A2"].append(a0 + ex("A", "B"))
                    o["y"].append(Q[t + h] - Q[t]); o["cl"].append(d["cluster"]); o["T"].append(T); o["mixed"].append(mixed)
    return {h: {k: np.asarray(v) for k, v in o.items()} for h, o in out.items()}


def fit_predict(Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingRegressor
    preds = []
    for a in QS:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=float(a), max_iter=300,
                                          learning_rate=.05, random_state=0)
        preds.append(m.fit(Xtr, ytr).predict(Xte))
    return np.sort(np.column_stack(preds), axis=1)  # monotone quantiles


def qscore(pred, y):
    u = y[:, None] - pred
    return 2 * np.mean(np.maximum(QS * u, (QS - 1) * u), axis=1)


def _job(args):
    arm, h, Xtr, ytr, Xte = args
    return arm, h, fit_predict(Xtr, ytr, Xte)


def per_cluster(score, cl, mask=None):
    m = np.ones(len(cl), bool) if mask is None else mask
    u = np.unique(cl[m])
    return u, np.asarray([score[m & (cl == c)].mean() for c in u])


def boot(diff, draws=10000, seed=20261130):
    rng = np.random.default_rng(seed)
    m = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(1)
    return float(diff.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def score():
    import os
    from sklearn.model_selection import GroupKFold
    from concurrent.futures import ProcessPoolExecutor as PE
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    blob = json.loads(gzip.decompress(RAW.read_bytes()))
    W = {s: windows(doms) for s, doms in blob["splits"].items()}
    t0 = perf_counter()
    jobs, index = [], []
    for h in (10, 50):
        tr, va = W["train"][h], W["validation"][h]
        folds = list(GroupKFold(5).split(tr["A0"], tr["y"], tr["cl"]))
        for arm in ("A0", "A1", "A2"):
            for k, (i, j) in enumerate(folds):
                jobs.append((arm, h, tr[arm][i], tr["y"][i], tr[arm][j])); index.append(("disc", arm, h, j))
            jobs.append((arm, h, tr[arm], tr["y"], va[arm])); index.append(("rep", arm, h, None))
    preds = {}
    with PE(36) as ex:
        for (proto, arm, h, j), (_, _, p) in zip(index, ex.map(_job, jobs)):
            n = len(W["train"][h]["y"]) if proto == "disc" else len(W["validation"][h]["y"])
            buf = preds.setdefault((proto, arm, h), np.full((n, len(QS)), np.nan))
            buf[slice(None) if j is None else j] = p
    fit_s = perf_counter() - t0
    result = dict(spec_sha256=sha256((DEST / "spec_v1.json").read_bytes()).hexdigest(),
                  raw_sha256=sha256(RAW.read_bytes()).hexdigest(), fit_wall_s=fit_s,
                  n_windows={s: {h: int(len(W[s][h]["y"])) for h in (10, 50)} for s in W}, protocols={})
    for proto, split in (("disc", "train"), ("rep", "validation")):
        r = {}
        for subset in ("all", "mixed", "413", "450"):
            sc, clusters = {}, None
            for arm in ("A0", "A1", "A2"):
                per_h = []
                for h in (10, 50):
                    w = W[split][h]
                    mask = dict(all=None, mixed=w["mixed"], **{"413": w["T"] == 413, "450": w["T"] == 450})[subset]
                    u, v = per_cluster(qscore(preds[(proto, arm, h)], w["y"]), w["cl"], mask)
                    per_h.append(dict(zip(u, v)))
                common = sorted(set(per_h[0]) & set(per_h[1]))
                sc[arm] = {h: np.asarray([per_h[i][c] for c in common]) for i, h in enumerate((10, 50))}
                sc[arm]["primary"] = (sc[arm][10] + sc[arm][50]) / 2
                clusters = len(common)
            entry = dict(n_clusters=clusters)
            for key in ("primary", 10, 50):
                a0, a1, a2 = sc["A0"][key], sc["A1"][key], sc["A2"][key]
                entry[str(key)] = dict(A0=float(a0.mean()), A1=float(a1.mean()), A2=float(a2.mean()),
                                       gain_A1=boot(a0 - a1), rel_A1=float((a0 - a1).mean() / a0.mean()),
                                       gain_A2=boot(a0 - a2), region_A1_vs_A2=boot(a2 - a1))
            r[subset] = entry
        p = r["all"]["primary"]
        r["gate"] = dict(vs_target=p["rel_A1"] >= .05 and p["gain_A1"][1][0] > 0,
                         vs_random=p["region_A1_vs_A2"][1][0] > 0)
        result["protocols"][proto] = r
    g = [result["protocols"][k]["gate"] for k in ("disc", "rep")]
    result["decision"] = ("ADMIT" if all(x["vs_target"] and x["vs_random"] for x in g)
                          else "NOT_SELECTIVE" if all(x["vs_target"] for x in g) else "REJECT")
    (DEST / "result_v1.json").write_text(json.dumps(result, indent=1))
    print("fit", round(fit_s), "s", result["n_windows"], result["decision"])
    for proto, r in result["protocols"].items():
        for subset in ("all", "mixed", "413", "450"):
            e = r[subset]
            for key in ("primary", "10", "50"):
                x = e[key]
                print(proto, subset, key, "n", e["n_clusters"], "A0 %.5f A1 %.5f A2 %.5f" % (x["A0"], x["A1"], x["A2"]),
                      "rel %.3f" % x["rel_A1"], "gainA1", [round(v, 5) for v in x["gain_A1"][1]],
                      "A2-A1", [round(v, 5) for v in x["region_A1_vs_A2"][1]])


def main():
    ap = ArgumentParser()
    ap.add_argument("stage", choices=["collect", "score"])
    a = ap.parse_args()
    collect() if a.stage == "collect" else score()


if __name__ == "__main__":
    main()
