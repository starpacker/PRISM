"""H3 loop v2: add reference anchor distances to the oracle and the gap gate."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tomllib

import mdtraj as md
import numpy as np

from prism.v3 import task_admission as ta
from scripts import v3_g4_gap_gate as g4
from scripts import v3_h3_loop_gate as v1

SPEC = Path("results/v3/task_admission_v1/h3_loop_spec_v2.json")
ORACLE, GAP = (v1.DEST / n for n in ("h3_loop_oracle_v2.json", "h3_loop_gap_v2.json"))


def check_spec():
    spec = json.loads(SPEC.read_bytes())
    if spec["version"] != 2 or spec["contract_digest"] != ta.Contract().digest():
        raise ValueError("H3 v2 spec or contract changed")


def reference_one(job):
    """Loop to (near reference distances, far reference distances), by the v1 static rules."""
    system, root = job
    reference = md.load_pdb(str(Path(root) / system / f"{system}.pdb"))
    ca = reference.topology.select("name CA")
    dssp = "".join(md.compute_dssp(reference, simplified=True)[0])
    core = np.array([i for i, c in enumerate(dssp) if c in "HE"])
    ref = reference.xyz[0, ca].astype(float)
    out = {}
    for a, b in v1.loops_of(dssp):
        centre = ref[np.arange(a, b + 1)].mean(0)
        dist = np.linalg.norm(ref[core] - centre, axis=1)
        order = np.argsort(dist, kind="stable")
        pool = core[order][dist[order] <= 1.5]
        if len(pool) < 4:
            continue
        near = v1.farthest(ref, pool, int(pool[0]))
        far_pool = core[np.argsort(-dist, kind="stable")[:40]]
        far = v1.farthest(ref, far_pool, int(far_pool[0]))
        out[(a, b)] = (np.linalg.norm(ref[near] - centre, axis=1), np.linalg.norm(ref[far] - centre, axis=1))
    return system, out


def references(rows):
    root = tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"]
    systems = sorted({r["system"] for r in rows})
    with ProcessPoolExecutor(max_workers=16) as pool:
        return dict(pool.map(reference_one, [(s, root) for s in systems], chunksize=4))


def features(rows, refs):
    near_ref, far_ref = [], []
    for r in rows:
        key = tuple(r["loop"])
        if key not in refs[r["system"]]:
            raise ValueError(f"loop {r['system']} {key} is not reproduced from the static rules")
        near_ref.append(refs[r["system"]][key][0])
        far_ref.append(refs[r["system"]][key][1])
    near_ref, far_ref = np.array(near_ref), np.array(far_ref)
    near = np.array([r["near"] for r in rows])
    far = np.array([r["far"] for r in rows])
    stale = np.median(np.abs(near[:, :, -1] - near_ref))
    if stale >= 0.3:
        raise ValueError(f"stored near distances do not match the reference ones (median gap {stale:.3f} nm)")
    return near_ref, far_ref, near - near_ref[:, :, None], far - far_ref[:, :, None], float(stale)


def oracle():
    check_spec()
    doc, rows = v1.load()
    contract = ta.Contract()
    near_ref, far_ref, near_d, far_d, stale = features(rows, references(rows))
    clusters = np.array([r["cluster"] for r in rows])
    static = np.array([[*r["static"], r["origin"] / 10000.] for r in rows])
    y = np.array([r["disp"][-1] for r in rows])
    vector = np.array([r["vector"] for r in rows])
    arms = {"near4_diff": np.column_stack((static, near_ref, near_d[:, :, -1])),
            "near4_far4_diff": np.column_stack((static, near_ref, far_ref, near_d[:, :, -1], far_d[:, :, -1])),
            "vector_ceiling": np.column_stack((static, vector))}
    out = {}
    for name, x in arms.items():
        _, pred = v1.lco(x, y, clusters, contract)
        out[name] = dict(r2=float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
                         rmse_nm=float(np.sqrt(np.mean((y - pred) ** 2))))
    ORACLE.write_text(json.dumps(dict(commit=g4.expansion.io.support.git("rev-parse", "HEAD"), windows=len(rows),
                                      spec_sha256=sha256(SPEC.read_bytes()).hexdigest(), median_reference_gap_nm=stale,
                                      arms=out), indent=2) + "\n")
    print(json.dumps(out, indent=1))


def gap():
    check_spec()
    doc, rows = v1.load()
    contract = ta.Contract()
    near_ref, _, near_d, _, stale = features(rows, references(rows))
    clusters = np.array([r["cluster"] for r in rows])
    y = np.array([r["y"] for r in rows])
    static = np.array([[*r["static"], r["origin"] / 10000.] for r in rows])
    disp = np.array([r["disp"] for r in rows])
    target = np.column_stack((static, near_ref, disp))
    full = np.column_stack((target, near_d.reshape(len(rows), -1)))
    nll_t, _ = v1.lco(target, y, clusters, contract)
    nll_f, _ = v1.lco(full, y, clusters, contract)
    coverage = dict(clusters=len(set(clusters)), event_clusters=len(set(clusters[y >= 0.3])))
    result = ta.gate_gap(nll_t, nll_f, clusters, contract)
    status = ta.decide(coverage, dict(contract=contract, budget=None, gap=result, gain=None, region=None, retention=None))
    GAP.write_text(json.dumps(dict(
        task="H3 loop displacement v2 (reference anchor distances in both arms)",
        commit=g4.expansion.io.support.git("rev-parse", "HEAD"), spec_sha256=sha256(SPEC.read_bytes()).hexdigest(),
        windows=len(rows), coverage=coverage, mean_nll=dict(target=float(nll_t.mean()), full=float(nll_f.mean())),
        gap=result, status=list(status), not_run=["budget", "gain", "region", "retention"]), indent=2) + "\n")
    print(status, coverage, result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle", "gap"))
    dict(oracle=oracle, gap=gap)[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
