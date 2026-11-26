"""Train PRISM representations on the frozen phase-four development registry."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch

from prism.learned_data import load_group
from prism.learned_model import TaskDynamics
from scripts.audit_data import dump

MODES = ("projector", "markov", "universal", "direct")


def protocol():
    root = Path("data/splits")
    raw = (root / "atlas_phase4_registry.json").read_bytes()
    registry = json.loads(raw)
    if sha256((root / "global_canonical.json").read_bytes()).hexdigest() != registry["global_sha256"]:
        raise ValueError("global group definitions changed")
    config = tomllib.loads(Path("configs/phase4.toml").read_text())
    if config != registry["config"]:
        raise ValueError("config differs from frozen protocol")
    atlas = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    return registry, config, atlas, sha256(raw).hexdigest()


def batch(proteins, size, history, steps, generator):
    observations, labels, traits = [], [], []
    for i in generator.integers(len(proteins), size=size):
        system = proteins[i]
        r = generator.integers(len(system.geometry))
        j = generator.integers(len(system.tasks))
        k = generator.integers(system.geometry.shape[1]-history-steps+1)
        window = slice(k, k+history+steps)
        observations.append(system.geometry[r, window])
        labels.append(system.truth[r, window, j])
        traits.append(system.traits[j])
    return tuple(torch.from_numpy(np.stack(x)) for x in (traits, observations, labels))


def loss(model, conditions, observations, labels, history, steps, explore):
    states, context, readout, _ = model.encode(conditions, observations, labels, explore)
    pred, _ = model.dynamics.rollout(states[:, :history], context, steps)
    selected = states[:, history:]
    observed = model.decode(states, readout)
    predicted = model.decode(pred, readout)
    # Fit one-step conditional innovation separately from multi-step mean
    # trajectory error, with no future observations inside the rollout.
    one, sigma = model.dynamics.rollout(states[:, :history], context, 1)
    nll = (.5*((one-selected[:, :1])/sigma).square() + sigma.log()).mean()
    joint = (pred-selected).square().mean()
    task_rollout = (predicted-labels[:, history:]).square().mean()
    task_readout = (observed-labels).square().mean()
    selection = model.selection_loss(conditions, observations, labels)
    return joint + 0.10*nll + 1.2*task_rollout + 1.4*task_readout + 0.16*selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    atlas_data, cfg, atlas, digest = protocol()
    torch.set_num_threads(cfg["threads"])
    train_names = [row["system"] for row in atlas_data["cohort"]["train"]]
    seed = cfg["seed"] + args.seed_offset
    output = Path(f"runs/phase4/seed_{seed}")
    output.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    train = load_group(atlas, atlas_data["systems"], train_names,
                       list(zip((1, 2), cfg["start_train"], strict=True)), cfg["frames_train"], cfg["stride"])
    data_seconds = time.perf_counter()-begin
    scales = {}
    for op in ("distance", "torsion", "radius", "contact_fraction"):
        x = np.concatenate([p.truth[:, :, j, 0].ravel() for p in train
                            for j, t in enumerate(p.tasks) if t.geometry.op == op])
        scales[op] = float(x.std())
    print(f"loaded {len(train)} proteins in {data_seconds:.1f}s", flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = {"registry_sha256": digest, "code_commit": commit, "config": cfg, "seed": seed,
            "fit_systems": train_names, "task_count": sum(len(x.tasks) for x in train),
            "fit_scales": scales, "data_seconds": data_seconds, "models": {}}
    for mode in MODES:
        torch.manual_seed(seed)
        generator = np.random.default_rng(seed)
        model = TaskDynamics(cfg["slots"], mode)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=.0002)
        losses = []
        began = time.perf_counter()
        for epoch in range(cfg["epochs"]):
            running = 0
            for _ in range(cfg["updates_per_epoch"]):
                inputs = batch(train, cfg["batch"], cfg["history"], cfg["forecast_steps"], generator)
                objective = loss(model, *inputs, cfg["history"], cfg["forecast_steps"], epoch < cfg["epochs"]//2)
                if not torch.isfinite(objective):
                    raise ArithmeticError(f"nonfinite loss: {mode}, epoch {epoch}")
                opt.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                running += objective.item()
            losses.append(running/cfg["updates_per_epoch"])
            schedule.step()
            if (epoch+1) % 8 == 0:
                print(mode, epoch+1, round(losses[-1], 4), flush=True)
        checkpoint = output / f"{mode}.pt"
        torch.save(model.state_dict(), checkpoint)
        info["models"][mode] = {"seconds": time.perf_counter()-began, "loss": losses,
                                "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest()}
        dump(output / "fit.json", info)
    print(output, flush=True)


if __name__ == "__main__":
    main()
