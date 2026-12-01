"""T03 non-local local instability (results/v4/t03_local/spec_v1.json)."""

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

DEST = Path("results/v4/t03_local")
RAW = DEST / "series_v1.json.gz"
QS = np.round(np.arange(.1, .91, .1), 2)
ARMS = ("L0", "L1", "L2", "L3")


def longest_helix(keep, helix):
    """Longest contiguous run of consecutive residue indices that are kept and helix."""
    idx = keep[helix]
    best, cur = [], []
    for i in idx:
        cur = cur + [i] if cur and i == cur[-1] + 1 else [i]
        if len(cur) > len(best):
            best = cur
    return np.asarray(best)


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
            keep, _ = ro.residue_incidence(edges, len(ca))
            cl = ss_classes(records, ca, keep) if len(keep) else None
            if cl is None:
                return {**out, "failure": "no_ss"}, perf_counter() - t0
            seg = longest_helix(keep, cl["H"])
            if len(seg) < 6:
                return {**out, "ineligible": "no_helix_segment_ge6"}, perf_counter() - t0
            inseg = np.isin(edges, seg)
            S = inseg.any(1)
            nbr = np.setdiff1d(np.unique(edges[S]), seg)
            N = ~S & np.isin(edges, nbr).any(1)
            pool = np.flatnonzero(~S & ~N)
            rng = np.random.default_rng(int(sha256(rec["system"].encode()).hexdigest()[:8], 16))
            R = np.zeros(len(edges), bool)
            R[rng.choice(pool, min(N.sum(), len(pool)), replace=False)] = True
            G = ~S
            sets = dict(S=S, N=N, R=R, G=G)
            out.update(seg=[int(seg[0]), int(seg[-1])], counts={k: int(v.sum()) for k, v in sets.items()}, traj={})
            for T in (413, 450):
                for r in range(5):
                    if str(r) not in g[str(T)]:
                        continue
                    st = ro.formed(g[str(T)][str(r)]["coords"][:, ca, :] * .1, edges, lengths)
                    out["traj"][f"{T}_{r}"] = {k: (np.round(st[:, m].mean(1), 5).tolist() if m.any() else None)
                                               for k, m in sets.items()}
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
        cost[split] = dict(wall_s=perf_counter() - t, n=len(res),
                           failures=[[r["system"], r["failure"]] for r, _ in res if "failure" in r],
                           ineligible=sum("ineligible" in r for r, _ in res))
    RAW.write_bytes(gzip.compress(json.dumps(out).encode()))
    (DEST / "coverage_v1.json").write_text(json.dumps(dict(cost=cost, raw_sha256=sha256(RAW.read_bytes()).hexdigest()), indent=1))
    print({k: (v["n"], len(v["failures"]), v["ineligible"], round(v["wall_s"])) for k, v in cost.items()})


def windows(doms):
    out = {h: dict(**{a: [] for a in ARMS}, y=[], cl=[]) for h in (10, 50)}
    for d in doms:
        if "traj" not in d:
            continue
        for key, tr in d["traj"].items():
            T = int(key.split("_")[0])
            q = {k: (np.asarray(v) if v is not None else None) for k, v in tr.items()}
            S = q["S"]
            for t in range(9, len(S), 10):
                lag = S[t - 9:t + 1][::-1]
                l0 = list(lag) + [lag.mean(), T]
                ex = lambda k: [np.nan] * 3 if q[k] is None else [q[k][t], q[k][t - 4], q[k][t - 9]]
                for h in (10, 50):
                    if t + h < len(S):
                        o = out[h]
                        o["L0"].append(l0); o["L1"].append(l0 + ex("N")); o["L2"].append(l0 + ex("R"))
                        o["L3"].append(l0 + ex("G")); o["y"].append(S[t + h] - S[t]); o["cl"].append(d["cluster"])
    return {h: {k: np.asarray(v) for k, v in o.items()} for h, o in out.items()}


def fit_predict(Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingRegressor
    Xtr, Xte, ytr = (np.asarray(a, np.float32) for a in (Xtr, Xte, ytr))
    return np.sort(np.column_stack([HistGradientBoostingRegressor(
        loss="quantile", quantile=float(a), max_iter=300, learning_rate=.05, random_state=0).fit(Xtr, ytr).predict(Xte)
        for a in QS]), axis=1)


def qscore(pred, y):
    u = y[:, None] - pred
    return 2 * np.mean(np.maximum(QS * u, (QS - 1) * u), axis=1)


def boot(d, draws=10000, seed=20261130):
    m = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1)
    return float(d.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def score():
    from sklearn.model_selection import GroupKFold
    blob = json.loads(gzip.decompress(RAW.read_bytes()))
    W = {s: windows(d) for s, d in blob["splits"].items()}
    t0 = perf_counter()
    preds = {}
    for h in (10, 50):
        tr, va = W["train"][h], W["validation"][h]
        folds = list(GroupKFold(5).split(tr["L0"], tr["y"], tr["cl"]))
        for a in ARMS:
            buf = np.full((len(tr["y"]), len(QS)), np.nan)
            for i, j in folds:
                buf[j] = fit_predict(tr[a][i], tr["y"][i], tr[a][j])
            preds[("disc", a, h)] = buf
            preds[("rep", a, h)] = fit_predict(tr[a], tr["y"], va[a])
            print("fit", h, a, round(perf_counter() - t0), flush=True)
    res = dict(spec_sha256=sha256((DEST / "spec_v1.json").read_bytes()).hexdigest(), raw_sha256=sha256(RAW.read_bytes()).hexdigest(),
               fit_wall_s=perf_counter() - t0, n_windows={s: {h: int(len(W[s][h]["y"])) for h in (10, 50)} for s in W}, protocols={})
    for proto, split in (("disc", "train"), ("rep", "validation")):
        sc = {}
        for a in ARMS:
            per = []
            for h in (10, 50):
                w = W[split][h]; s = qscore(preds[(proto, a, h)], w["y"])
                per.append({c: s[w["cl"] == c].mean() for c in np.unique(w["cl"])})
            common = sorted(set(per[0]) & set(per[1]))
            sc[a] = {"10": np.asarray([per[0][c] for c in common]), "50": np.asarray([per[1][c] for c in common])}
            sc[a]["primary"] = (sc[a]["10"] + sc[a]["50"]) / 2
        r = dict(n_clusters=len(common))
        for key in ("primary", "10", "50"):
            L0 = sc["L0"][key]
            r[key] = {a: float(sc[a][key].mean()) for a in ARMS}
            for a in ("L1", "L2", "L3"):
                r[key][f"gain_{a}"] = boot(L0 - sc[a][key]); r[key][f"rel_{a}"] = float((L0 - sc[a][key]).mean() / L0.mean())
            r[key]["L2_minus_L1"] = boot(sc["L2"][key] - sc["L1"][key])
            r[key]["L2_minus_L3"] = boot(sc["L2"][key] - sc["L3"][key])
        res["protocols"][proto] = r
    dec = {}
    for a in ("L1", "L3"):
        passes = all(res["protocols"][p]["primary"][f"rel_{a}"] >= .05 and res["protocols"][p]["primary"][f"gain_{a}"][1][0] > 0
                     for p in ("disc", "rep"))
        sel = all(res["protocols"][p]["primary"]["L2_minus_L1"][1][0] > 0 for p in ("disc", "rep"))
        dec[a] = ("ADMIT" if sel or a == "L3" else "NOT_SELECTIVE") if passes else "REJECT"
    res["decision"] = dec
    (DEST / "result_v1.json").write_text(json.dumps(res, indent=1))
    for p, r in res["protocols"].items():
        for key in ("primary", "10", "50"):
            x = r[key]
            print(p, key, "n", r["n_clusters"], " ".join("%s %.5f" % (a, x[a]) for a in ARMS),
                  "| rel L1 %.3f L2 %.3f L3 %.3f" % (x["rel_L1"], x["rel_L2"], x["rel_L3"]),
                  "| gainL1", [round(v, 5) for v in x["gain_L1"][1]], "L2-L1", [round(v, 5) for v in x["L2_minus_L1"][1]])
    print(dec)


if __name__ == "__main__":
    ap = ArgumentParser(); ap.add_argument("stage", choices=["collect", "score"])
    collect() if ap.parse_args().stage == "collect" else score()
