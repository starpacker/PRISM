"""Evaluate frozen weights on sampled, independent R3 reference paths."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from prism.learned_data import load_group
from prism.learned_model import TaskDynamics
from prism.metrics import path_metrics
from scripts.audit_data import dump
from scripts.train_learned_projector import MODES, protocol


def load_fitted(folder, registry_hash):
    fit = json.loads((folder / "fit.json").read_bytes())
    if fit["registry_sha256"] != registry_hash or set(fit["models"]) != set(MODES):
        raise ValueError("incomplete fit or wrong task registry")
    models = {}
    for mode in MODES:
        path = folder / f"{mode}.pt"
        if sha256(path.read_bytes()).hexdigest() != fit["models"][mode]["checkpoint_sha256"]:
            raise ValueError(f"checkpoint mismatch {path}")
        model = TaskDynamics(fit["config"]["slots"], mode)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[mode] = model.eval()
    models["zero_memory"] = deepcopy(models["projector"])
    with torch.no_grad():
        models["zero_memory"].dynamics.strength.zero_()
    return fit, models


def summarize_paths(real, generated, scale, circular):
    if circular:
        real = np.arctan2(real[..., 1], 1 + real[..., 0])
        generated = np.arctan2(generated[..., 1], 1 + generated[..., 0])
        a, b = [path_metrics(transform(real), transform(generated), 1, [1, 2, 5])
                for transform in (np.sin, np.cos)]
        both = {k: (a[k] + b[k])/2 if a[k] is not None and b[k] is not None else None
                for k in ("w1_normalized", "acf_rmse", "path_energy_normalized")}
        both.update(failed_paths=a["failed_paths"], total_paths=a["total_paths"])
        return both
    return path_metrics(real[..., 0], generated[..., 0], scale, [1, 2, 5])


def readout_error(expected, observed, op):
    if op == "torsion":
        real = np.arctan2(expected[..., 1], expected[..., 0]+1)
        pred = np.arctan2(observed[..., 1], observed[..., 0]+1)
        return float(np.abs((np.degrees(pred-real)+180) % 360-180).mean())
    return float(np.abs(expected[..., 0]-observed[..., 0]).mean() / (3 if op == "contact_fraction" else 10))


@torch.no_grad()
def evaluate(system, fit, models):
    cfg = fit["config"]
    h, draws = cfg["history"], cfg["evaluation_draws"]
    x = system.geometry[0]
    rows = []
    for j, task in enumerate(system.tasks):
        length = task.steps
        op = task.geometry.op
        starts = np.arange(0, len(x)-h-length+1, h+length)
        a, b = starts[:, None] + np.arange(h), starts[:, None]+h+np.arange(length)
        obs_init = torch.from_numpy(x[a])
        truth_init = torch.from_numpy(system.truth[0, a, j])
        expected = system.truth[0, b, j]
        traits = torch.from_numpy(np.repeat(system.traits[j][None], len(starts), axis=0))
        has_exact = task.geometry in system.sources
        for mode in (*MODES, "zero_memory", "persistence"):
            timer = time.perf_counter()
            if mode == "persistence":
                gen = np.broadcast_to(truth_init[:, -1:, None].numpy(), (len(starts), draws, length, 2))
                ids, readout, oracle = [], None, expected
            else:
                model = models[mode]
                known_targets = truth_init if mode == "direct" else None
                states, context, readout, chosen = model.encode(traits, obs_init, known_targets)
                states = states.repeat_interleave(draws, dim=0)
                context = context.repeat_interleave(draws, dim=0)
                output = None if readout is None else readout.repeat_interleave(draws, dim=0)
                generator = torch.Generator().manual_seed(fit["seed"] + j)
                innovation = torch.randn((len(states), length, *states.shape[2:]), generator=generator)
                latent, _ = model.dynamics.rollout(states, context, length, innovation)
                gen = model.decode(latent, output).numpy().reshape(len(starts), draws, length, 2)
                ids = [] if chosen is None else chosen[0].tolist()
                if ids:
                    oracle = model.decode(torch.from_numpy(x[b][:, :, ids]), readout).numpy()
                else:
                    oracle = expected
            elapsed = time.perf_counter()-timer
            metrics = summarize_paths(expected, gen, fit["fit_scales"][op], op == "torsion")
            if task.threshold is not None:
                unit_scale = 3 if op == "contact_fraction" else 10
                event_gen = task.event(gen[..., 0]/unit_scale + system.origins[j]) >= 0
                event_real = task.event(expected[..., 0]/unit_scale + system.origins[j]) >= 0
                p = event_gen.mean(axis=1)
                metrics.update(event_brier=float(np.mean((p-event_real)**2)),
                               event_reference=event_real.tolist(), event_probability=p.tolist())
            selected = [{"op": system.sources[i].op, "indices": list(system.sources[i].atoms),
                         "atoms": [system.atoms[k] for k in system.sources[i].atoms]} for i in ids]
            w1, acf = metrics["w1_normalized"], metrics["acf_rmse"]
            rows.append({"system": system.name, "task_id": j, "task": task.to_dict(), "mode": mode,
                         "eligible_exact": has_exact, "selected_exact": any(system.sources[i] == task.geometry for i in ids),
                         "selected": selected, "readout_coefficients": None if readout is None else (
                             readout[0, :, :1].softmax(0)*(1+readout[0, :, 1:].tanh())).tolist(),
                         "history_frames": h if mode not in ("markov", "zero_memory", "persistence") else 1,
                         "dt_ns": system.dt, "start_offsets_at_stride": starts.tolist(),
                         "readout_mae": readout_error(expected, oracle, op), "score_seconds": elapsed,
                         "state_scalars": (2*len(ids)*(1 if mode in ("markov", "zero_memory") else 3)
                                           if ids else (6 if mode == "direct" else 2)),
                         "primary": None if w1 is None or acf is None else (w1+acf)/2, **metrics})
    return rows


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("checkpoint", type=Path)
    arguments.add_argument("--also-checkpoint", type=Path, action="append", default=[])
    arguments.add_argument("--fold", choices=("validation", "test", "replica"), required=True)
    args = arguments.parse_args()
    registry, cfg, atlas, digest = protocol()
    torch.set_num_threads(cfg["threads"])
    folders = [args.checkpoint, *args.also_checkpoint]
    fitted = [load_fitted(folder, digest) for folder in folders]
    fold = "train" if args.fold == "replica" else args.fold
    names = [r["system"] for r in registry["cohort"][fold]]
    if args.fold == "replica":
        names = names[:cfg["validation"]]
    offset = cfg["start_test"] if args.fold == "test" else cfg["start_validation"]
    data = load_group(atlas, registry["systems"], names, [(3, offset)], cfg["frames_evaluation"], cfg["stride"])
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for folder, (fit, models) in zip(folders, fitted, strict=True):
        rows = []
        for p in data:
            rows.extend(evaluate(p, fit, models))
            print(args.fold, fit["seed"], p.name, flush=True)
        dump(folder / f"{args.fold}.json", {"fold": args.fold, "fit": fit, "raw_start": offset, "evaluation_commit": code, "rows": rows})


if __name__ == "__main__":
    main()
