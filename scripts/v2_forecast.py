"""Forecast from a new PDB, an already clipped observed XTC and a task DSL."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2.deployment import generate_forecasts, prepare_forecast, readout_paths, structure_from_pdb
from prism.v2.progressive_projector import ProgressiveProjector
from prism.v2.relational_dynamics import load_model
from prism.v2.taskspec import parse_task


def read_observed_xtc(reference, path, frames):
    """An XTC carries a physical clock; its atom order is supplied by the PDB."""
    with md.formats.XTCTrajectoryFile(str(path), mode="r") as source:
        if len(source) != frames:
            raise ValueError(f"prefix XTC must contain exactly {frames} permitted frames")
        xyz, time_ps, _, _ = source.read(n_frames=frames)
    if xyz.shape != (frames, reference.n_atoms, 3):
        raise ValueError("prefix XTC atom count differs from its reference PDB")
    return replace(reference, xyz_nm=np.asarray(xyz, dtype=float)), time_ps.astype(float)/1000.


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".prism-", delete=False) as tmp:
        name = tmp.name
        try:
            np.savez_compressed(tmp, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(name, path)
        finally:
            os.unlink(name)


def load_projector(path):
    checkpoint = json.loads(path.read_text())
    if "bundle" in checkpoint:
        from prism.v2.bundle_projector import BundleProjector

        return BundleProjector.from_state(checkpoint)
    return ProgressiveProjector.from_state(checkpoint["policy"])


def load_history_policy(path):
    from prism.v2.conditional_history import ConditionalHistoryPolicy
    from prism.v2.runtime_matched_history import RuntimeMatchedHistoryPolicy

    checkpoint = json.loads(path.read_text())
    classes = {cls.__module__ + "." + cls.__name__: cls
               for cls in (ConditionalHistoryPolicy, RuntimeMatchedHistoryPolicy)}
    name = checkpoint.get("class_name", "prism.v2.conditional_history.ConditionalHistoryPolicy")
    if name not in classes:
        raise ValueError(f"unknown history policy class {name!r}")
    return classes[name].from_state(checkpoint["policy"])


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True, help="single-model static PDB in the XTC atom order")
    parser.add_argument("--prefix", type=Path, required=True, help="only the permitted observed frames, XTC times in ps")
    parser.add_argument("--task", type=Path, required=True, help="YAML or JSON TaskSpec using PDB residue numbers or positions")
    parser.add_argument("--policy", type=Path, help="frozen progressive projector fit.json")
    parser.add_argument("--history-policy", type=Path, help="optional frozen selector for per-variable retained frames")
    parser.add_argument("--model", type=Path, required=True, help="trained relational kernel checkpoint JSON")
    parser.add_argument("--max-adds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--state-budget", type=int, required=True, help="historical encoded scalar budget across variables")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new NPZ with physical paths, time in ns, readout and mapping")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.max_adds and args.policy is None:
        parser.error("--policy is required for learned variable selection")
    if args.seed < 0 or args.draws < 1 or args.state_budget < 1:
        parser.error("use a nonnegative seed, a positive draw count and a positive state budget")
    start = perf_counter()
    task = parse_task(args.task.read_text())
    reference = structure_from_pdb(args.pdb)
    observed, times = read_observed_xtc(reference, args.prefix, task.protocol.history_frames)
    policy = None
    files = dict(pdb=args.pdb, prefix=args.prefix, task=args.task, model=args.model)
    if args.policy is not None:
        files["policy"] = args.policy
        policy = load_projector(args.policy)
    history_policy = None
    if args.history_policy is not None:
        files["history_policy"] = args.history_policy
        history_policy = load_history_policy(args.history_policy)
    model = load_model(args.model)
    load_seconds = perf_counter() - start
    prepared = prepare_forecast(task, reference, observed, times, policy=policy, state_budget=args.state_budget,
                                max_adds=args.max_adds, history_policy=history_policy)
    start = perf_counter()
    paths = generate_forecasts(model, [prepared], seed=args.seed, draws=args.draws)[0]
    generate_seconds = perf_counter() - start
    start = perf_counter()
    output = readout_paths(task, paths[..., 0], initial_core=prepared.initial_core,
                           initial_value=prepared.histories[0][-1])
    readout_seconds = perf_counter() - start
    meta = prepared.metadata()
    meta.update(schema="prism-physical-forecast-v1", sha256={k: _hash(p) for k,p in files.items()},
                seed=args.seed, draws=args.draws, max_adds=args.max_adds,
                load_seconds=load_seconds, generate_seconds=generate_seconds, readout_seconds=readout_seconds,
                task=task.raw, xtc_atom_order="supplied static PDB", paths_axes=["draw","future_step","variable"])
    future_times = times[-1] + task.protocol.stride_ns*np.arange(1, task.horizon_frames+1)
    _save(args.out, dict(paths=paths, time_ns=future_times,
                         metadata_json=json.dumps(meta, sort_keys=True, allow_nan=False), **output))


if __name__ == "__main__":
    main()
