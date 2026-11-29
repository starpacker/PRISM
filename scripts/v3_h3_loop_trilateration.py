"""H3 loop v3: deterministic trilateration of the aligned loop displacement from named anchor distances."""

import json
from hashlib import sha256
from pathlib import Path
import tomllib

import mdtraj as md
import numpy as np

from prism.v3 import task_admission as ta
from scripts import v3_g4_gap_gate as g4
from scripts import v3_h3_loop_gate as v1

SPEC = Path("results/v3/task_admission_v1/h3_loop_spec_v3.json")
OUT = v1.DEST / "h3_loop_trilateration.json"


def anchor_geometry(system, root):
    """Unit vectors from each anchor to the reference loop centroid, per loop, by the v1 static rules."""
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
        vec = lambda ids: (centre - ref[ids]) / np.linalg.norm(centre - ref[ids], axis=1, keepdims=True)
        out[(a, b)] = (vec(near), vec(far), np.linalg.norm(ref[near] - centre, axis=1), np.linalg.norm(ref[far] - centre, axis=1))
    return out


def solve(unit, delta):
    """Least-squares displacement vector from unit directions (K,3) and distance changes (K,)."""
    solution, *_ = np.linalg.lstsq(unit, delta, rcond=None)
    return solution, float(np.linalg.cond(unit))


def main():
    spec = json.loads(SPEC.read_bytes())
    if spec["version"] != 3 or spec["contract_digest"] != ta.Contract().digest():
        raise ValueError("H3 v3 spec or contract changed")
    doc, rows = v1.load()
    contract = ta.Contract()
    root = tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"]
    geometry = {s: anchor_geometry(s, root) for s in sorted({r["system"] for r in rows})}
    est4, est8, truth, cond4, cond8, clusters = [], [], [], [], [], []
    for r in rows:
        unit4, unit_far, ref_near, ref_far = geometry[r["system"]][tuple(r["loop"])]
        delta_near = np.array([v[-1] for v in r["near"]]) - ref_near
        delta_far = np.array([v[-1] for v in r["far"]]) - ref_far
        d4, c4 = solve(unit4, delta_near)
        d8, c8 = solve(np.vstack((unit4, unit_far)), np.concatenate((delta_near, delta_far)))
        est4.append(np.linalg.norm(d4)); est8.append(np.linalg.norm(d8)); truth.append(r["disp"][-1])
        cond4.append(c4); cond8.append(c8); clusters.append(r["cluster"])
    est4, est8, truth, clusters = map(np.array, (est4, est8, truth, clusters))
    result = {}
    for name, est in (("near4", est4), ("near4_far4", est8)):
        r2 = 1 - np.sum((truth - est) ** 2) / np.sum((truth - truth.mean()) ** 2)
        # cluster-bootstrap interval for the squared error ratio, windows resampled by cluster
        names = np.unique(clusters)
        rng = np.random.default_rng(contract.seed)
        groups = [np.flatnonzero(clusters == n) for n in names]
        boots = []
        for _ in range(contract.n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(names), len(names))])
            boots.append(1 - np.sum((truth[idx] - est[idx]) ** 2) / np.sum((truth[idx] - truth[idx].mean()) ** 2))
        low, high = np.quantile(boots, [contract.alpha / 2, 1 - contract.alpha / 2])
        result[name] = dict(r2=float(r2), r2_low=float(low), r2_high=float(high),
                            pearson=float(np.corrcoef(truth, est)[0, 1]), rmse_nm=float(np.sqrt(np.mean((truth - est) ** 2))))
    result["near4"]["median_condition"] = float(np.median(cond4))
    result["near4_far4"]["median_condition"] = float(np.median(cond8))
    OUT.write_text(json.dumps(dict(commit=g4.expansion.io.support.git("rev-parse", "HEAD"), spec_sha256=sha256(SPEC.read_bytes()).hexdigest(),
                                   windows=len(rows), clusters=len(set(clusters)), arms=result), indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
