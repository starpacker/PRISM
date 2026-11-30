"""P1: exhaustive oracle + task-conditioned mapping test on synthetic systems.

Writes machine-readable results and a frozen config to ``results/v2/p1``.
Selection uses validation trajectories; the test split is scored once.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism.v2 import oracle, synthetic  # noqa: E402
from prism.v2.version import code_version  # noqa: E402

DEFAULT_SYSTEMS = ("ou_modes", "hidden_slow", "oscillator", "xor_gate",
                   "unobservable", "budget_three")
OUT = ROOT / "results" / "v2" / "p1"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(DEFAULT_SYSTEMS))
    ap.add_argument("--n-traj", type=int, default=48)
    ap.add_argument("--n-steps", type=int, default=260)
    ap.add_argument("--search-windows", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    version = code_version()
    payload = {"schema": "prism-v2-p1", "code_commit": version["commit"],
               "code_version": version,
               "seed": args.seed, "n_traj": args.n_traj, "n_steps": args.n_steps,
               "search_windows": args.search_windows,
               "H_options": [1, 2, 4, 8], "L": 8, "systems": {}}

    for name in args.systems:
        system = synthetic.SYSTEMS[name]
        print(f"== {name}: {system.tasks}")
        entry = {"note": system.note, "candidates": [c for c, _ in system.candidates],
                 "max_dim": system.max_dim, "tasks": {}}
        for task in system.tasks:
            out = oracle.run_system(system, task=task, n_traj=args.n_traj,
                                    n_steps=args.n_steps, seed=args.seed,
                                    search_windows=args.search_windows)
            entry["tasks"][task] = out
            o = out["oracle"]
            print(f"   {task:14s} oracle {o['config']:24s} "
                  f"test={o['test_crps']:.4f} persist={o['persistence_crps']:.4f} "
                  f"gain={o['improvement']:.4f}")
        entry["rotation"] = {}
        for task in system.tasks:
            rot = oracle.run_rotation(system, task=task, n_traj=args.n_traj,
                                      n_steps=args.n_steps, seed=args.seed,
                                      search_windows=args.search_windows)
            entry["rotation"][task] = rot
            print(f"   rot {task:12s} canonical={rot['canonical']['test_crps']:.4f} "
                  f"rotated={rot['rotated']['test_crps']:.4f} "
                  f"×{rot['relative_inflation']:.3f} "
                  f"beats_persist={rot['rotated_still_beats_persistence']}")
        if len(system.tasks) > 1:
            fam = oracle.run_family(system, n_traj=args.n_traj,
                                    n_steps=args.n_steps, seed=args.seed,
                                    search_windows=args.search_windows)
            entry["family"] = fam
            print(f"   family: shared={fam['shared_config']} "
                  f"distinct={fam['distinct_mappings']} "
                  f"mean_gain={fam['mean_gain_per_task']:.4f}")
        payload["systems"][name] = entry

    digest = sha256(json.dumps(_jsonable(payload), sort_keys=True).encode()).hexdigest()
    payload["result_hash"] = digest
    path = OUT / f"oracle_seed{args.seed}.json"
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
    print(f"\nwrote {path}\nresult_hash={digest}")
    return 0


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())