"""Index phase-five ATLAS windows using only XTC boundary times."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tomllib

import mdtraj as md
import numpy as np

from scripts.audit_data import dump


def xtc_metadata(path):
    with md.open(str(path)) as handle:
        count = len(handle)
        xyz, first, steps, _ = handle.read(2)
        handle.seek(count - 1)
        _, last, last_step, _ = handle.read(1)
    dt_ps = float(first[1] - first[0])
    if (dt_ps <= 0 or last_step[0] - steps[0] != (steps[1] - steps[0]) * (count - 1)
            or not np.isclose(last[0] - first[0], dt_ps * (count - 1), atol=.01, rtol=0)):
        raise ValueError(f"inconsistent clock at boundaries: {path}")
    return count, float(first[0])/1000, dt_ps, int(xyz.shape[1])


def main():
    pool = Path("data/splits/atlas_phase5_pool.json").read_bytes()
    cohort = json.loads(pool)["cohort"]
    atlas = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    selections = [("train", cohort["train"], (1, 2)), ("validation", cohort["validation"], (3,)),
                  ("test", cohort["test"], (3,)), ("replica", cohort["train"][80:104], (3,))]
    jobs = [(fold, row, replica) for fold, rows, replicas in selections
            for row in rows for replica in replicas]

    def index(job):
        fold, row, replicate = job
        system = row["system"]
        xtc = atlas / system / f"{system}_prod_R{replicate}_fit.xtc"
        n, origin, dt_ps, n_atoms = xtc_metadata(xtc)
        stride = round(100/dt_ps)
        if stride < 1 or not np.isclose(stride*dt_ps, 100):
            raise ValueError(f"100 ps grid not represented by {xtc}")
        h = 8
        future = 160
        sampled_frames_per_window = h + future
        size = sampled_frames_per_window * stride
        starts = list(range(0, n - (sampled_frames_per_window - 1)*stride, size))
        if not starts:
            raise ValueError(f"no complete window: {xtc}")
        return {
            "partition": fold, "system": system, "cluster": row["cluster"], "replica": replicate,
            "trajectory": str(xtc.relative_to(atlas)), "topology": f"{system}/{system}.pdb",
            "frames": n, "atoms": n_atoms, "native_dt_ns": dt_ps/1000, "first_time_ns": origin,
            "last_time_ns": origin+(n-1)*dt_ps/1000, "stride_native_frames": stride,
            "history_frames": h, "future_frames": future, "start_native_frames": starts,
        }

    with ThreadPoolExecutor(max_workers=24) as workers:
        rows = list(workers.map(index, jobs))
    out = Path("data/manifests/atlas_phase5_windows.json")
    dump(out, {"pool_sha256": sha256(pool).hexdigest(), "observation_grid_ns": .1,
               "lead_times_ns": [1, 2, 4, 8, 12, 16], "complete_window_ns": 16.7,
               "boundary_check": "read first two and last native frames only",
               "labels": "none; metadata/index for geometric pretraining and trajectory evaluation", "rows": rows})
    for fold, _, _ in selections:
        part = [r for r in rows if r["partition"] == fold]
        print(fold, len({r["system"] for r in part}), len(part), sum(len(r["start_native_frames"]) for r in part))


if __name__ == "__main__":
    main()
