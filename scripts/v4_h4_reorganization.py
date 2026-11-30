"""H4: thermal reorganization of the partially unfolded ensemble at matched Q.

Reads the frozen spec, builds the roster from split membership only, reads C-alpha
frames read-only, stores per bin/replica signatures, then runs the frozen statistics.
Raw per-replica aggregates go to a gzip blob (gitignored); summary JSON is committed.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tomllib
from time import perf_counter

import mdtraj as md
import numpy as np

from prism import data
from prism.v3.t15_native_contacts import native_edges
from prism.v4 import reorganization as ro

DEST = Path("results/v4/h4_reorganization")
SPEC = DEST / "spec_v1.json"
RAW = DEST / "signatures_v1.json.gz"
COVERAGE = DEST / "coverage_v1.json"
RESULT = DEST / "result_v1.json"


def spec():
    s = json.loads(SPEC.read_bytes())
    if "Frozen before any mdCATH coordinate frame" not in s["status"]:
        raise ValueError("spec not frozen")
    return s


def roster(s, split, n):
    systems = json.loads(Path(s["cohort"]["split_file"]).read_bytes())["systems"]
    by_cluster = {}
    for rec in systems:
        if rec["dataset"] == "mdCATH" and rec["split"] == split:
            by_cluster.setdefault(rec["cluster"], []).append(rec["system"])
    chosen = [(c, sorted(v)[0]) for c, v in by_cluster.items()]
    chosen.sort(key=lambda cv: sha256(cv[0].encode()).hexdigest())
    return [{"cluster": c, "system": sys} for c, sys in chosen[:n]]


def read_one(job):
    s, root, rec = job
    start = perf_counter()
    path = Path(root) / f"mdcath_dataset_{rec['system']}.h5"
    edges_spec = s["bins"]
    q_edges = np.asarray(edges_spec["Q_edges"])
    out = {"cluster": rec["cluster"], "system": rec["system"]}
    try:
        import h5py
        with h5py.File(path, "r") as f:
            g = data.md_group(f)
            records = data.mdcath_pdb_records(g)
            ca = np.asarray([i for i, l in enumerate(records) if l[12:16].strip() == "CA"])
            ref = np.asarray([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in records])[ca] * .1
            edges, lengths = native_edges(ref)
            if len(edges) < 10:
                return {**out, "failure": "too_few_native_edges"}, perf_counter() - start
            keep, inc = ro.residue_incidence(edges, len(ca))
            sep = (edges[:, 1] - edges[:, 0]).astype(float)
            # SS classes from reference backbone DSSP on named N/CA/C/O
            classes = ss_classes(records, ca, keep)
            temps = s["cohort"]["temperatures_K"]
            per = {"n_residues_kept": int(len(keep)), "n_edges": int(len(edges)),
                   "mean_native_sep": float(sep.mean()), "temps": {}}
            for T in temps:
                reps = {}
                for r in s["cohort"]["replicas"]:
                    if str(r) not in g[str(T)]:
                        continue
                    xyz = g[str(T)][str(r)]["coords"][:, ca, :] * .1
                    for tol in (False, True):
                        st = ro.formed(xyz, edges, lengths, tolerant=tol)
                        q, resid, co = ro.frame_observables(st, edges, inc)
                        agg = ro.bin_aggregates(q, resid, co, q_edges, classes)
                        reps.setdefault(r, {})["tol" if tol else "hard"] = [
                            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items()}
                            for row in agg]
                per["temps"][T] = reps
            out.update(per)
    except Exception as exc:  # noqa: BLE001 - record and continue, do not crash the cohort
        return {**out, "failure": f"{type(exc).__name__}: {exc}"}, perf_counter() - start
    return out, perf_counter() - start


def ss_classes(records, ca, keep):
    """Reference DSSP H/E per kept residue, from named backbone atoms."""
    keys = data.md_residue_keys(records)
    rows = {}
    for i, line in enumerate(records):
        rows.setdefault(keys[i], {})[line[12:16].strip()] = i
    take, top, order = [], md.Topology(), []
    chain = top.add_chain()
    for key in dict.fromkeys(keys):
        a = rows[key]
        try:
            o = a.get("O", a.get("OT1"))
            sel = [a["N"], a["CA"], a["C"], o]
        except KeyError:
            return None
        if o is None:
            return None
        res = top.add_residue("ALA", chain)
        for nm, el in zip(("N", "CA", "C", "O"),
                          (md.element.nitrogen, md.element.carbon, md.element.carbon, md.element.oxygen)):
            top.add_atom(nm, el, res)
        take.append(sel)
        order.append(a["CA"])
    take = np.asarray(take)
    coords = np.asarray([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in records]) * .1
    code = md.compute_dssp(md.Trajectory(coords[None, take.ravel()], top), simplified=True)[0]
    ca_to_res = {int(c): i for i, c in enumerate(order)}
    kept_codes = np.asarray([code[ca_to_res[int(ca[k])]] for k in keep])
    return {"H": kept_codes == "H", "E": kept_codes == "E"}


def collect(split, n, workers):
    s = spec()
    root = toml_mdcath()
    rost = roster(s, split, n)
    jobs = [(s, root, rec) for rec in rost]
    rows, elapsed = [], 0.
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for row, dt in ex.map(read_one, jobs):
            rows.append(row)
            elapsed += dt
    return rows, elapsed


def toml_mdcath():
    with open("configs/local.toml", "rb") as fh:
        return tomllib.load(fh)["paths"]["mdcath"]


def replica_table(dom, T, mode):
    reps = dom["temps"].get(str(T), dom["temps"].get(T, {}))
    return {int(r): v[mode] for r, v in reps.items()}


def analyze_pair(dom, pair, mode, s, bin_override=None):
    b_cfg = s["bins"]
    tabs = {T: replica_table(dom, T, mode) for T in pair}
    if any(len(t) < b_cfg["min_replicas_per_temperature"] for t in tabs.values()):
        return None
    counts = {T: np.asarray([[row["n"] for row in tabs[T][r]] for r in sorted(tabs[T])]) for T in pair}
    cell = ro.choose_cell(counts, b_cfg["min_frames_per_replica"], b_cfg["min_replicas_per_temperature"])
    elig = ro.eligible_bins(counts, b_cfg["min_frames_per_replica"], b_cfg["min_replicas_per_temperature"])
    if bin_override is not None:
        cell = bin_override if bin_override in elig else None
    if cell is None:
        return None
    rows = {T: [tabs[T][r][cell] for r in sorted(tabs[T]) if tabs[T][r][cell]["n"] >= b_cfg["min_frames_per_replica"]]
            for T in pair}
    sig = {T: np.asarray([row["residual"] for row in rows[T]]) for T in pair}
    out = ro.between_minus_within(sig[pair[0]], sig[pair[1]])
    p, nperm = ro.permutation_p(sig[pair[0]], sig[pair[1]])
    mq = {T: float(np.mean([row["mean_q"] for row in rows[T]])) for T in pair}
    co = {T: float(np.nanmean([row["co"] for row in rows[T]])) for T in pair}
    he = {}
    for T in pair:
        h = [row.get("H") for row in rows[T]]
        e = [row.get("E") for row in rows[T]]
        he[T] = (float(np.mean(h)) - float(np.mean(e))) if all(x is not None for x in h + e) else None
    diff_map = (sig[pair[1]].mean(0) - sig[pair[0]].mean(0)).tolist()
    return dict(cell=int(cell), eligible=elig, n_reps=[len(rows[T]) for T in pair], perm_p=p, n_perm=nperm,
                q_mismatch=abs(mq[pair[1]] - mq[pair[0]]), mean_q=[mq[T] for T in pair],
                delta_co=co[pair[1]] - co[pair[0]],
                delta_he=(he[pair[1]] - he[pair[0]]) if None not in he.values() else None,
                diff_map=diff_map, **out)


def usable(d):
    """Amendment 1: an empty residual signature (no residue with >= 3 native edges) is a failure."""
    return "failure" not in d and d.get("n_residues_kept", 0) > 0


def summarize(doms, pair, mode, s):
    res = [(d["system"], analyze_pair(d, pair, mode, s)) for d in doms if usable(d)]
    res = [(k, r) for k, r in res if r is not None]
    if len(res) < 5:
        return dict(n_eligible=len(res), status="INSUFFICIENT")
    from scipy.stats import wilcoxon
    D = np.asarray([r["D"] for _, r in res])
    between = np.asarray([r["between"] for _, r in res])
    mD, ci = ro.bootstrap_mean(D)
    co = np.asarray([r["delta_co"] for _, r in res])
    he = np.asarray([r["delta_he"] for _, r in res if r["delta_he"] is not None])
    mis = np.asarray([r["q_mismatch"] for _, r in res])
    slope, intercept = np.polyfit(mis, D, 1)
    low = D[mis < .01]
    rel = np.asarray([r["R"] for _, r in res if r["R"] is not None])
    return dict(
        n_eligible=len(res), mean_D=mD, ci_D=ci, wilcoxon_p=float(wilcoxon(D).pvalue),
        frac_D_positive=float((D > 0).mean()), frac_perm_p_lt_05=float(np.mean([r["perm_p"] < .05 for _, r in res])),
        median_R=float(np.median(rel)), fraction_explained=float(D.mean() / between.mean()),
        delta_co=dict(zip(("mean", "ci"), ro.bootstrap_mean(co))), n_co=len(co),
        delta_he=dict(zip(("mean", "ci"), ro.bootstrap_mean(he))) if len(he) >= 5 else None, n_he=len(he),
        mismatch=dict(slope=float(slope), intercept=float(intercept), n_low=int(len(low)),
                      low_mean_ci=ro.bootstrap_mean(low) if len(low) >= 5 else None),
        cells=np.bincount([r["cell"] for _, r in res], minlength=4).tolist(),
        per_domain={k: {x: r[x] for x in ("D", "R", "perm_p", "cell", "q_mismatch", "delta_co", "delta_he", "n_reps")}
                    for k, r in res})


def adjacent_bins(doms, pair, mode, s):
    out = {}
    for b in range(len(s["bins"]["Q_edges"]) - 1):
        D = [r["D"] for d in doms if usable(d)
             for r in [analyze_pair(d, pair, mode, s, bin_override=b)] if r is not None]
        out[b] = dict(n=len(D), **(dict(zip(("mean", "ci"), ro.bootstrap_mean(D))) if len(D) >= 5 else {}))
    return out


def run_analysis():
    s = spec()
    blob = json.loads(gzip.decompress(RAW.read_bytes()))
    pairs = [tuple(s["pairs"]["primary"])] + [tuple(p) for p in s["pairs"]["secondary"]]
    result = {"spec_sha256": sha256(SPEC.read_bytes()).hexdigest(),
              "raw_sha256": sha256(RAW.read_bytes()).hexdigest(), "splits": {}}
    for split, doms in blob["splits"].items():
        sr = {"n_read": len(doms), "n_failed": sum(not usable(d) for d in doms),
              "failures": [[d["system"], d.get("failure", "empty_signature")] for d in doms if not usable(d)]}
        for mode in ("hard", "tol"):
            for pair in pairs:
                key = f"{mode}_{pair[0]}_{pair[1]}"
                sr[key] = summarize(doms, pair, mode, s)
                if pair == pairs[0]:
                    sr[key]["adjacent_bins"] = adjacent_bins(doms, pair, mode, s)
        result["splits"][split] = sr
    RESULT.write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = ArgumentParser()
    ap.add_argument("stage", choices=["roster", "collect", "analyze"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    s = spec()
    sizes = {"train": 400, "validation": 300}
    if a.stage == "roster":
        r = {k: roster(s, k, n) for k, n in sizes.items()}
        (DEST / "roster_v1.json").write_text(json.dumps(r, indent=1))
        print({k: len(v) for k, v in r.items()})
    elif a.stage == "collect":
        out, cost = {"splits": {}}, {}
        for split, n in sizes.items():
            t = perf_counter()
            rows, cpu = collect(split, a.limit or n, a.workers)
            out["splits"][split] = rows
            cost[split] = dict(wall_s=perf_counter() - t, worker_s=cpu, n=len(rows))
        RAW.write_bytes(gzip.compress(json.dumps(out).encode()))
        COVERAGE.write_text(json.dumps(dict(cost=cost, raw_sha256=sha256(RAW.read_bytes()).hexdigest()), indent=1))
        print(cost)
    else:
        r = run_analysis()
        for split, sr in r["splits"].items():
            for k, v in sr.items():
                if isinstance(v, dict) and "mean_D" in v:
                    print(split, k, v["n_eligible"], round(v["mean_D"], 6), [round(x, 6) for x in v["ci_D"]],
                          "co", round(v["delta_co"]["mean"], 4), [round(x, 4) for x in v["delta_co"]["ci"]])


if __name__ == "__main__":
    main()
