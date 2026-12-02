"""Read-only C-alpha cache for the local DESRES fast-folding set (/liuyutian/folddata).

Source: one PDB per frame under <root>/<traj>/complex/<traj>_frame<i>.pdb (MDAnalysis writer).
Frame index i is the time index; the DESRES stride for these sets is 200 ps (checked here
against the CLN025 preprocessed file names, e.g. frame100000 <-> 18000200 ps on a sibling
copy). Writes float16 nm C-alpha arrays per trajectory to data/derived/fastfolding_ca/
(gitignored), plus an audit JSON: frame counts, missing indices, residue count, max
adjacent-frame C-alpha displacement percentiles (continuity check). Never writes to the source.
"""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOTS = [Path("/liuyutian/folddata/FastFolding"), Path("/liuyutian/folddata/AtomicLevelCharacterization")]
OUT = Path("data/derived/fastfolding_ca")
AUDIT = Path("results/v5/fastfolding_audit_v1.json")
CHUNK = 4000


def ca_of(path):
    xyz = []
    with open(path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return xyz


def read_chunk(job):
    d, name, lo, hi, nres = job
    arr = np.full((hi - lo, nres, 3), np.nan, np.float32)
    missing = []
    for i in range(lo, hi):
        p = d / "complex" / f"{name}_frame{i}.pdb"
        try:
            x = ca_of(p)
            if len(x) != nres:
                missing.append(i); continue
            arr[i - lo] = x
        except FileNotFoundError:
            missing.append(i)
    return lo, (arr * .1).astype(np.float16), missing


def frame_count(d, name):
    n = 0
    with os.scandir(d / "complex") as it:
        for e in it:
            if e.name.endswith(".pdb"):
                n += 1
    return n


def main(workers=128):
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads(AUDIT.read_bytes()) if AUDIT.exists() else {}
    trajs = sorted([d for r in ROOTS for d in r.iterdir() if d.is_dir()], key=lambda p: p.name)
    only = set(sys.argv[1:])
    with ProcessPoolExecutor(workers) as ex:
        for d in trajs:
            name = d.name
            if (only and name not in only) or (OUT / f"{name}.npy").exists():
                continue
            t = perf_counter()
            ref = ca_of(d / f"{name}_ref.pdb")
            nres = len(ref)
            n = frame_count(d, name)
            jobs = [(d, name, lo, min(lo + CHUNK, n), nres) for lo in range(0, n, CHUNK)]
            arr = np.empty((n, nres, 3), np.float16)
            missing = []
            for lo, a, m in ex.map(read_chunk, jobs):
                arr[lo:lo + len(a)] = a; missing += m
            np.save(OUT / f"{name}.npy", arr)
            step = np.linalg.norm(np.diff(arr[::1].astype(np.float32), axis=0), axis=-1).max(1)
            audit[name] = dict(source=str(d), n_frames=n, n_residues=nres, n_missing=len(missing),
                               missing_head=missing[:20], ref_ca_nm=(np.asarray(ref) * .1).round(4).tolist(),
                               max_step_nm_p50_p99_max=[float(np.nanpercentile(step, 50)), float(np.nanpercentile(step, 99)),
                                                        float(np.nanmax(step))],
                               n_steps_gt_1nm=int((step > 1.).sum()), wall_s=perf_counter() - t,
                               npy_sha256=sha256((OUT / f"{name}.npy").read_bytes()).hexdigest())
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            AUDIT.write_text(json.dumps(audit, indent=1))
            print(name, n, nres, len(missing), audit[name]["max_step_nm_p50_p99_max"], audit[name]["n_steps_gt_1nm"],
                  round(perf_counter() - t), flush=True)


if __name__ == "__main__":
    main()
