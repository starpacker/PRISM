"""Fit VAR21 and finite EMA dynamics on the same predeclared nested training windows."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2 import dynamics
from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_register_atlas_cluster_scaling as registration

SETTINGS = ((30, "equal_cluster"), (60, "equal_total"), (60, "equal_cluster"),
            (120, "equal_total"), (120, "equal_cluster"))
RECIPE = (Path("scripts/v2_fit_atlas_cluster_scaling.py"), Path("prism/v2/dynamics.py"), Path("prism/v2/streaming_memory.py"),
          Path("scripts/v2_benchmark_atlas_controls.py"), Path("prism/v2/operators.py"))


def group_of(family, kind):
    return kind if family == "T02" else {"T04":"distance", "T11":"gyration"}[family]


def subset_schedule(system, group, frames, n_queries, limit):
    all_starts = np.arange(0, frames-21, controls.FIT_HOP)
    if n_queries < 1 or len(all_starts) < limit:
        raise ValueError("incomplete training projection for the preregistered exposure")
    key = int.from_bytes(sha256(f"{registration.SEED}|{system}|{group}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(key)
    offset = rng.integers(n_queries)
    positions = rng.permutation(len(all_starts))[:limit]
    return all_starts[positions], (positions+offset) % n_queries, len(all_starts)


def extract(root, case, protocol):
    started = time.perf_counter()
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("training requires a registered R1 trajectory")
    series = defaultdict(list)
    for family, kind, task, scale, theta in kernel.projections(root, case, protocol):
        if kind != "break":
            series[group_of(family,kind)].append((task.id, controls.encode(family, theta/scale)))
    if set(series) != set(registration.GROUPS):
        raise ValueError("a registered physical group is missing")
    geometries, schedule = {}, {}
    for group, entries in series.items():
        entries.sort(key=lambda q:q[0])
        traces = np.stack([s for _,s in entries])
        starts, tasks, possible = subset_schedule(case["system"], group, traces.shape[1], len(entries),
                                                  registration.budget(30,group,"equal_cluster"))
        geometries[group] = traces[tasks[:,None],starts[:,None]+np.arange(22)]
        schedule[group] = dict(query_ids=[q for q,_ in entries], selected_starts=starts.tolist(),
            selected_query_indices=tasks.tolist(), possible_starts=possible, sampled_frames=traces.shape[1])
    return geometries, dict(system=case["system"], cluster=case["cluster"], index=case["index"],
                            elapsed_s=time.perf_counter()-started, groups=schedule)


def pack(model, is_ema):
    transition = model.transition if is_ema else model
    state = dict(history=transition.history, ridge=transition.ridge,
                 **{k:getattr(transition,k).tolist() for k in ("mean","scale","coef","noise")})
    if is_ema:
        state.update(observed_frames=model.observed_frames,decay=model.decay)
    return state


def restore(record, is_ema):
    t = dynamics.TokenDynamics(record["history"], *(np.asarray(record[k]) for k in ("mean","scale","coef","noise")), record["ridge"])
    return StreamingMemory(t,record["observed_frames"],record["decay"]) if is_ema else t


def arm_name(n, exposure, model):
    regime = "shared" if n == 30 else exposure
    return f"{model}_{n}_{regime}"


def fit_all(data):
    parameters, durations, count = {},{},{}
    for size,exposure in SETTINGS:
        for group in registration.GROUPS:
            limit = registration.budget(size,group,exposure)
            pooled = np.concatenate([c[group][:limit] for c in data[:size]])
            if len(pooled) != size*limit:
                raise ValueError("incorrect empirical exposure")
            x, y = pooled[:,:-1], pooled[:,-1:]
            for name in ("var21","ema1ns"):
                tick = time.perf_counter()
                model = (dynamics.TokenDynamics.fit(x,y,ridge=controls.RIDGE) if name=="var21"
                         else StreamingMemory.fit(x,y,half_life_ns=1.,stride_ns=.1,ridge=controls.RIDGE))
                arm = arm_name(size,exposure,name)
                parameters.setdefault(arm,{})[group] = pack(model,name=="ema1ns")
                durations.setdefault(arm,{})[group] = time.perf_counter()-tick
                count.setdefault(arm,{})[group] = len(pooled)
    return dict(parameters=parameters,fit_group_s=durations,window_counts=count)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=registration.OUT)
    args = parser.parse_args()
    dest = args.out
    config = json.loads((dest/"config.json").read_bytes())
    if any((dest/n).exists() for n in ("training.json","fit.json","fit.failure.json")):
        raise FileExistsError(dest)
    for key,digest in (config["parents"]|config["source_sha256"]).items():
        if coverage._digest(Path(key))!=digest:
            raise ValueError(f"frozen input changed: {key}")
    _, protocol, _, _ = kernel.sources()
    start=time.perf_counter()
    try:
        root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
        data, logs=[],[]
        for case in config["cases"]:
            values, record=extract(root,case,protocol)
            data.append(values)
            logs.append(record)
        coverage._write(dest/"training.json",dict(config_sha256=coverage._digest(dest/"config.json"),cases=logs,
            projection_s=time.perf_counter()-start))
        state=fit_all(data)
        coverage._write(dest/"fit.json",dict(**state, config_sha256=coverage._digest(dest/"config.json"),
            training_sha256=coverage._digest(dest/"training.json"), code_sha256={str(p):coverage._digest(p) for p in RECIPE},
            code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), elapsed_s=time.perf_counter()-start))
    except Exception:
        coverage._write(dest/"fit.failure.json",dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-start))
        raise
    print(dest/"fit.json",coverage._digest(dest/"fit.json"),flush=True)


if __name__ == "__main__":
    main()
