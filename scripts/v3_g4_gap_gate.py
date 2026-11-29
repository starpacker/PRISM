"""MDCATH-G4 gap gate: does a registered full contact-history summary beat the pair's own target history?"""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from prism import data
from prism.v3 import task_admission as ta
from scripts import v3_g4_static_eligibility as static
from scripts import v3_mdcath_t16_expansion as expansion

SPEC = Path("results/v3/task_admission_v1/g4_label_spec_v1.json")
DEST = Path("results/v3/task_admission_v1")
RAW, OUT = DEST / "g4_windows.json.gz", DEST / "g4_gap_gate.json"
ORIGINS, HORIZON, HISTORY, TEMPERATURE, CUTOFF = (2, 52, 102, 152, 202), 20, 3, 450, 0.8
MODEL = dict(max_iter=80, learning_rate=.08, max_leaf_nodes=7, min_samples_leaf=60, l2_regularization=3.,
             early_stopping=False, random_state=20261130)
FOLDS, MAX_PAIRS = 8, 2


def check_spec():
    spec = json.loads(SPEC.read_bytes())
    if "Frozen before any G4 trajectory frame was read" not in spec["status"] or spec["contract_digest"] != ta.Contract().digest():
        raise ValueError("G4 spec or contract changed")
    return spec


def pair_edges(reference, address_index):
    """Eligible segment pairs and their native edges, as residue-index arrays. Raises ValueError on insertion codes."""
    segments = static.segments(reference["reference_regular"])
    where = {}
    for k, (chain, a, b) in enumerate(segments):
        for r in range(a, b + 1):
            where[(chain, r)] = k
    pairs, internal = defaultdict(list), defaultdict(list)
    for left, right in reference["native_edge_addresses"]:
        i, j = where.get(static.residue(left)), where.get(static.residue(right))
        edge = (address_index[left], address_index[right])
        if i is None or j is None:
            continue
        if i == j:
            internal[i].append(edge)
        else:
            pairs[tuple(sorted((i, j)))].append(edge)
    eligible = {k: np.asarray(v) for k, v in pairs.items() if len(v) >= static.MIN_EDGES}
    return segments, eligible, {k: np.asarray(v) for k, v in internal.items()}


def retained(xyz, edges):
    if not len(edges):
        return np.full(len(xyz), np.nan)
    d = np.linalg.norm(xyz[:, edges[:, 0]] - xyz[:, edges[:, 1]], axis=-1)
    return (d < CUTOFF).mean(axis=1)


def collect_one(job):
    track, entry, reference, root, replicas = job
    path = Path(root) / entry["file"]
    ca_atoms = np.asarray(entry["backbone"])[:, 1]
    with h5py.File(path, "r") as handle:
        group = data.md_group(handle)
        records = data.mdcath_pdb_records(group)
        keys = data.md_residue_keys(records)
        names = [":".join(keys[j]) for j in ca_atoms]
        address_index = {n: i for i, n in enumerate(names)}
        try:
            segments, eligible, internal = pair_edges(reference, address_index)
        except ValueError:
            return [], dict(system=entry["system"], excluded="insertion-coded residue address")
        if not eligible:
            return [], dict(system=entry["system"], excluded="no eligible pair")
        ref = np.asarray([[float(line[i:i + 8]) for i in (30, 38, 46)] for line in records]) * .1
        ca_ref = ref[ca_atoms]
        chosen = sorted(eligible, key=lambda k: (-len(eligible[k]), k))[:MAX_PAIRS]
        every = np.concatenate(list(eligible.values()))
        rows = []
        for replica in replicas:
            coords = group[str(TEMPERATURE)][str(replica)]["coords"]
            origins = [o for o in ORIGINS if o + HORIZON < len(coords)]
            needed = sorted({o + k for o in origins for k in (*range(1 - HISTORY, 1), HORIZON)})
            frames = {f: i for i, f in enumerate(needed)}
            ca = coords[needed].astype(np.float32)[:, ca_atoms, :] * .1
            for key in chosen:
                edges = eligible[key]
                length = np.linalg.norm(ca_ref[edges[:, 0]] - ca_ref[edges[:, 1]], axis=-1)
                terciles = np.digitize(length, np.quantile(length, [1 / 3, 2 / 3]))
                others = [eligible[k] for k in eligible if k != key]
                others = np.concatenate(others) if others else np.empty((0, 2), dtype=int)
                series = dict(pair=retained(ca, edges),
                              seg1=retained(ca, internal.get(key[0], np.empty((0, 2), dtype=int))),
                              seg2=retained(ca, internal.get(key[1], np.empty((0, 2), dtype=int))),
                              total=retained(ca, every), others=retained(ca, others),
                              **{f"t{t}": retained(ca, edges[terciles == t]) for t in range(3)})
                static_vec = [float(np.log(len(edges))),
                              float(segments[key[0]][2] - segments[key[0]][1] + 1),
                              float(segments[key[1]][2] - segments[key[1]][1] + 1), float(length.mean())]
                for o in origins:
                    idx = [frames[o + k] for k in range(1 - HISTORY, 1)]
                    rows.append(dict(track=track, cluster=entry["cluster"], system=entry["system"], replica=replica,
                                     origin=o, pair=list(key), edges=len(edges), static=static_vec,
                                     y=float(series["pair"][frames[o + HORIZON]]),
                                     history={k: v[idx].tolist() for k, v in series.items()}))
    return rows, None


def collect(workers):
    check_spec()
    if RAW.exists():
        raise FileExistsError(RAW)
    cfg, root = expansion.registered()
    references = {p["identity"]: p["reference"] for p in expansion.io.READZ(expansion.TRAIN)["rows"]}
    jobs = [(track, entry, references[entry["system"]], str(root), cfg["replicas"][track])
            for track in ("fit", "calibration") for entry in cfg["roster"][track]]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(collect_one, jobs, chunksize=4))
    rows = [r for block, _ in results for r in block]
    skipped = [s for _, s in results if s]
    document = dict(commit=expansion.io.support.git("rev-parse", "HEAD"), spec_sha256=sha256(SPEC.read_bytes()).hexdigest(),
                    groups=len(jobs), skipped=skipped, rows=rows, wall_s=perf_counter() - start)
    with gzip.open(RAW, "wt") as stream:
        json.dump(document, stream)
    print(len(rows), "windows", len({r["cluster"] for r in rows}), "clusters", len(skipped), "skipped")


def design(rows, full):
    target = np.array([[*r["history"]["pair"], *r["static"], np.log1p(r["origin"]) / 5.] for r in rows])
    if not full:
        return target
    extra = np.array([[v for name in ("seg1", "seg2", "total", "others", "t0", "t1", "t2") for v in r["history"][name]]
                      for r in rows])
    return np.column_stack((target, extra, np.isnan(extra[:, ::HISTORY]).astype(float)))


def nll(y, mu, variance):
    return 0.5 * np.log(2 * np.pi * variance) + (y - mu) ** 2 / (2 * variance)


def score():
    spec = check_spec()
    with gzip.open(RAW, "rt") as stream:
        doc = json.load(stream)
    if doc["spec_sha256"] != sha256(SPEC.read_bytes()).hexdigest():
        raise ValueError("G4 windows were collected under a different spec")
    rows = [r for r in doc["rows"] if np.isfinite(r["y"])]
    contract = ta.Contract()
    clusters = np.array([r["cluster"] for r in rows])
    y = np.array([r["y"] for r in rows])
    x = {"target": design(rows, False), "full": design(rows, True)}
    names = np.unique(clusters)
    order = np.random.default_rng(contract.seed).permutation(len(names))
    fold = np.array([dict(zip(names, order % FOLDS))[c] for c in clusters])
    loss = {arm: np.full(len(rows), np.nan) for arm in x}
    start = perf_counter()
    for k in range(FOLDS):
        train, held = fold != k, fold == k
        for arm, matrix in x.items():
            model = HistGradientBoostingRegressor(**MODEL).fit(matrix[train], y[train])
            inner = cross_val_predict(HistGradientBoostingRegressor(**MODEL), matrix[train], y[train],
                                      groups=clusters[train], cv=GroupKFold(3))
            variance = max(float(np.mean((y[train] - inner) ** 2)), 1e-6)
            loss[arm][held] = nll(y[held], np.clip(model.predict(matrix[held]), 0., 1.), variance)
    event = y <= 0.75
    coverage = dict(clusters=len(set(clusters)), event_clusters=len(set(clusters[event])))
    gap = ta.gate_gap(loss["target"], loss["full"], clusters, contract)
    status = ta.decide(coverage, dict(contract=contract, budget=None, gap=gap, gain=None, region=None, retention=None))
    OUT.write_text(json.dumps(dict(
        task="MDCATH-G4 retained inter-segment contacts, 450 K, 20 ns horizon, fit + calibration groups",
        commit=expansion.io.support.git("rev-parse", "HEAD"), spec_sha256=doc["spec_sha256"], windows=len(rows),
        coverage=coverage, skipped_groups=len(doc["skipped"]), event_windows=int(event.sum()),
        label_mean=float(y.mean()), mean_nll={a: float(np.mean(v)) for a, v in loss.items()}, gap=gap,
        status=list(status), not_run=["budget", "gain", "region", "retention"], wall_s=perf_counter() - start,
        caveat="The full arm is a registered summary family, so a failed gap does not bound every possible layout."),
        indent=2) + "\n")
    print(status, coverage, gap)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    collect(args.workers) if args.stage == "collect" else score()


if __name__ == "__main__":
    main()
