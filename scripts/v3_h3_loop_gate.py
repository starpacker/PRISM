"""H3 loop displacement after core alignment: static oracle and gap gate on 120 ATLAS R1 training clusters."""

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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from prism import data
from prism.v3 import task_admission as ta
from scripts import v3_g4_gap_gate as g4

SPEC = Path("results/v3/task_admission_v1/h3_loop_spec_v1.json")
CONFIG = Path("results/benchmark/atlas_v3_auxiliary_opportunity_v2/config.json")
DEST = Path("results/v3/task_admission_v1")
RAW, ORACLE, GAP = DEST / "h3_loop_windows.json.gz", DEST / "h3_loop_oracle.json", DEST / "h3_loop_gap.json"
ORIGINS = list(range(300, 9501, 400))
HORIZON, HISTORY, MIN_LOOP, END_MARGIN, MAX_LOOPS = 50, 3, 6, 5, 2


def check_spec():
    spec = json.loads(SPEC.read_bytes())
    if "Frozen before any ATLAS frame" not in spec["status"] or spec["contract_digest"] != ta.Contract().digest():
        raise ValueError("H3 spec or contract changed")
    return spec


def loops_of(dssp):
    """Maximal coil runs of at least MIN_LOOP residues with core on both sides and away from the chain ends."""
    n, out, i = len(dssp), [], 0
    while i < n:
        if dssp[i] in "HE":
            i += 1
            continue
        j = i
        while j < n and dssp[j] not in "HE":
            j += 1
        if (j - i >= MIN_LOOP and i > 0 and j < n and i >= END_MARGIN and n - j >= END_MARGIN
                and dssp[i - 1] in "HE" and dssp[j] in "HE"):
            out.append((i, j - 1))
        i = j
    return sorted(out, key=lambda r: (-(r[1] - r[0]), r[0]))[:MAX_LOOPS]


def farthest(points, candidates, first, k=4):
    chosen = [first]
    while len(chosen) < k and len(chosen) < len(candidates):
        d = np.min(np.linalg.norm(points[candidates][:, None] - points[chosen][None], axis=-1), axis=1)
        d[np.isin(candidates, chosen)] = -1.
        chosen.append(int(candidates[int(np.argmax(d))]))
    return chosen


def kabsch(moving, fixed):
    """Rotation and translation taking each frame of moving (F, N, 3) onto fixed (N, 3), equal weights."""
    mc, fc = moving.mean(1, keepdims=True), fixed.mean(0)
    h = np.einsum("fni,nj->fij", moving - mc, fixed - fc)
    u, _, vt = np.linalg.svd(h)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= sign[:, None]
    return u @ vt, mc, fc


def collect_one(job):
    system, root = job
    pdb = Path(root) / system / f"{system}.pdb"
    replica = data.inspect_atlas(pdb, 1)
    reference = md.load_pdb(str(pdb))
    ca = reference.topology.select("name CA")
    dssp = "".join(md.compute_dssp(reference, simplified=True)[0])
    if len(ca) != len(dssp):
        return [], dict(system=system, excluded="C-alpha and residue counts differ")
    core = np.array([i for i, c in enumerate(dssp) if c in "HE"])
    loops = loops_of(dssp)
    if len(core) < 12 or not loops:
        return [], dict(system=system, excluded="no eligible loop or too small a core")
    ref = reference.xyz[0, ca].astype(float)
    needed = sorted({o + k for o in ORIGINS if o + HORIZON < replica.n_frames for k in (*range(1 - HISTORY, 1), HORIZON)})
    if not needed:
        return [], dict(system=system, excluded="trajectory too short")
    frames = data.read_sample(replica, np.asarray(needed)).xyz_nm.astype(float)[:, ca]
    slot = {f: i for i, f in enumerate(needed)}
    rot, mc, fc = kabsch(frames[:, core], ref[core])
    aligned = np.einsum("fni,fij->fnj", frames - mc, rot) + fc
    rows = []
    for a, b in loops:
        loop = np.arange(a, b + 1)
        centre = ref[loop].mean(0)
        dist = np.linalg.norm(ref[core] - centre, axis=1)
        close = core[np.argsort(dist, kind="stable")]
        near_pool = close[dist[np.argsort(dist, kind="stable")] <= 1.5]
        if len(near_pool) < 4:
            continue
        near = farthest(ref, near_pool, int(near_pool[0]))
        far_pool = core[np.argsort(-dist, kind="stable")[:40]]
        far = farthest(ref, far_pool, int(far_pool[0]))
        static = [float(np.log(b - a + 1)), float(np.log(len(core))), float(np.linalg.norm(centre - ref[core].mean(0)))]
        centroid = aligned[:, loop].mean(1)
        disp = np.linalg.norm(centroid - centre, axis=1)
        for o in ORIGINS:
            if o + HORIZON >= replica.n_frames:
                continue
            idx = [slot[o + k] for k in range(1 - HISTORY, 1)]
            last = idx[-1]
            rows.append(dict(system=system, cluster=f"ATLAS:{system}", origin=o, loop=[a, b], static=static,
                             disp=disp[idx].tolist(), y=float(disp[slot[o + HORIZON]]),
                             near=np.linalg.norm(aligned[idx][:, near] - centroid[idx][:, None], axis=-1).T.tolist(),
                             far=np.linalg.norm(aligned[idx][:, far] - centroid[idx][:, None], axis=-1).T.tolist(),
                             vector=(centroid[last] - centre).tolist()))
    return rows, None


def collect(workers):
    check_spec()
    if RAW.exists():
        raise FileExistsError(RAW)
    root = tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"]
    systems = [r["system"] for r in json.loads(CONFIG.read_bytes())["train"]]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(collect_one, [(s, root) for s in systems], chunksize=2))
    rows = [r for block, _ in results for r in block]
    with gzip.open(RAW, "wt") as stream:
        json.dump(dict(commit=g4.expansion.io.support.git("rev-parse", "HEAD"),
                       spec_sha256=sha256(SPEC.read_bytes()).hexdigest(), systems=len(systems),
                       skipped=[s for _, s in results if s], rows=rows, wall_s=perf_counter() - start), stream)
    print(len(rows), "windows", len({r["cluster"] for r in rows}), "clusters", sum(s is not None for _, s in results), "skipped")


def lco(x, y, clusters, contract):
    names = np.unique(clusters)
    fold_of = dict(zip(names, np.random.default_rng(contract.seed).permutation(len(names)) % g4.FOLDS))
    fold = np.array([fold_of[c] for c in clusters])
    nll, pred = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in range(g4.FOLDS):
        train, held = fold != k, fold == k
        model = HistGradientBoostingRegressor(**g4.MODEL).fit(x[train], y[train])
        inner = cross_val_predict(HistGradientBoostingRegressor(**g4.MODEL), x[train], y[train],
                                  groups=clusters[train], cv=GroupKFold(3))
        variance = max(float(np.mean((y[train] - inner) ** 2)), 1e-8)
        pred[held] = model.predict(x[held])
        nll[held] = g4.nll(y[held], pred[held], variance)
    return nll, pred


def load():
    check_spec()
    with gzip.open(RAW, "rt") as stream:
        doc = json.load(stream)
    if doc["spec_sha256"] != sha256(SPEC.read_bytes()).hexdigest():
        raise ValueError("H3 windows were collected under a different spec")
    return doc, doc["rows"]


def oracle():
    doc, rows = load()
    contract = ta.Contract()
    clusters = np.array([r["cluster"] for r in rows])
    static = np.array([[*r["static"], r["origin"] / 10000.] for r in rows])
    y = np.array([r["disp"][-1] for r in rows])
    near = np.array([[r["near"][k][-1] for k in range(4)] for r in rows])
    far = np.array([[r["far"][k][-1] for k in range(4)] for r in rows])
    vector = np.array([r["vector"] for r in rows])
    arms = {"nearest_anchor": np.column_stack((static, near[:, :1])), "near4": np.column_stack((static, near)),
            "near4_far4": np.column_stack((static, near, far)), "vector_ceiling": np.column_stack((static, vector))}
    out = {}
    for name, x in arms.items():
        _, pred = lco(x, y, clusters, contract)
        out[name] = dict(r2=float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
                         rmse_nm=float(np.sqrt(np.mean((y - pred) ** 2))))
    ORACLE.write_text(json.dumps(dict(commit=g4.expansion.io.support.git("rev-parse", "HEAD"), windows=len(rows),
                                      clusters=len(set(clusters)), displacement_mean_nm=float(y.mean()),
                                      displacement_sd_nm=float(y.std()), arms=out), indent=2) + "\n")
    print(json.dumps(out, indent=1))


def gap():
    doc, rows = load()
    contract = ta.Contract()
    clusters = np.array([r["cluster"] for r in rows])
    y = np.array([r["y"] for r in rows])
    static = np.array([[*r["static"], r["origin"] / 10000.] for r in rows])
    disp = np.array([r["disp"] for r in rows])
    near = np.array([[v for k in range(4) for v in r["near"][k]] for r in rows])
    target = np.column_stack((static, disp))
    full = np.column_stack((target, near))
    nll_t, _ = lco(target, y, clusters, contract)
    nll_f, _ = lco(full, y, clusters, contract)
    # a loop moving at least 0.3 nm from the reference at the horizon counts as an event window
    coverage = dict(clusters=len(set(clusters)), event_clusters=len(set(clusters[y >= 0.3])))
    result = ta.gate_gap(nll_t, nll_f, clusters, contract)
    status = ta.decide(coverage, dict(contract=contract, budget=None, gap=result, gain=None, region=None, retention=None))
    GAP.write_text(json.dumps(dict(
        task="H3 loop displacement after core alignment, 5 ns horizon, 120 ATLAS R1 training clusters",
        commit=g4.expansion.io.support.git("rev-parse", "HEAD"), windows=len(rows), coverage=coverage,
        event_note="event windows are those with displacement >= 0.3 nm at the horizon; this threshold is used only for the coverage count",
        mean_nll=dict(target=float(nll_t.mean()), full=float(nll_f.mean())), gap=result, status=list(status),
        not_run=["budget", "gain", "region", "retention"]), indent=2) + "\n")
    print(status, coverage, result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "oracle", "gap"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    collect(args.workers) if args.stage == "collect" else dict(oracle=oracle, gap=gap)[args.stage]()


if __name__ == "__main__":
    main()
