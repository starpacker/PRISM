"""Train matched development-only projections with independent atom and latent budgets."""

import argparse
from collections import defaultdict
import hashlib
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_rich import AtomRichModel
from scripts import run_atom_alignment as experiment
from scripts.refine_atom_alignment import extras, static_metadata


CONFIG = Path("configs/atom_capacity.toml")
RUN = Path("artifacts/atom_capacity")
CA = int.from_bytes(hashlib.blake2b(b"CA", digest_size=2).digest(), "little") % 251 + 1
QUANTILES = 8


class CapacityProbe(AtomRichModel):
    """Measure the information in three selected encodings with a direct head."""

    def __init__(self, atoms_per_slot, coordinates, width=32):
        if coordinates < 4 or coordinates % 4 or atoms_per_slot < 0:
            raise ValueError("Four slots require an even allocation of coordinates")
        super().__init__(mode="aligned" if atoms_per_slot else "wide",
                         slots=4, k=max(atoms_per_slot, 1), width=width)
        del self.dynamics
        del self.readout
        self.encoder.values = nn.Linear(width, coordinates // 4)
        # Keep the head's hidden width identical throughout the size grid.
        self.head = nn.Sequential(nn.Linear(3 * coordinates + width + 1, 64),
                                  nn.SiLU(), nn.Linear(64, 10 * QUANTILES))
        self.current_distance = nn.Sequential(nn.Linear(coordinates, 32), nn.SiLU(), nn.Linear(32, 1))

    def forecast(self, history, task, temperature):
        prompt = self._prompt(task)
        static = torch.cat((prompt, (temperature[:, None] - 400.) / 100.), -1)
        all_values = self.head(torch.cat((history.flatten(1), static), -1))
        raw = all_values.reshape(-1, 10, QUANTILES)[torch.arange(len(task), device=task.device), task]
        spread = F.pad((F.softplus(raw[:, 1:]) / QUANTILES).cumsum(-1), (1, 0))
        quantiles = raw[:, :1] + spread - spread.mean(-1, keepdim=True)
        is_continuous = torch.isin(task, task.new_tensor(experiment.CONT))
        return torch.where(is_continuous[:, None], quantiles, raw[:, :1])

    def forward(self, xyz, elem, resid, role, task, temp, *, reference, names, exploration=0.):
        inputs = xyz, elem, resid, role, task, temp
        index, gate = self._support(inputs, reference, names, None, None, None, exploration)
        history = self.encoder(xyz, elem, resid, role, index, gate, reference, names, wide=self.mode == "wide")
        return self.forecast(history, task, temp), self.current_distance(history[:, -1]).squeeze(-1), index, history


def loss_terms(prediction, current, task, y, now, mean, scale):
    continuous = torch.isin(task, task.new_tensor(experiment.CONT))
    target = (y - mean[task]) / scale[task]
    ranks = (torch.arange(QUANTILES, device=y.device, dtype=y.dtype) + .5) / QUANTILES
    residual = target[:, None] - prediction
    quantile = 2 * torch.maximum(ranks * residual, (ranks - 1.) * residual).mean(-1)
    binary = F.binary_cross_entropy_with_logits(prediction[:, 0], y, reduction="none")
    future = torch.where(continuous, quantile, binary)
    distance = (task == 4).to(y.dtype)
    geom = F.smooth_l1_loss(current, (now - mean[4]) / scale[4], reduction="none")
    return future, distance * geom


def motion_targets(part, device):
    future = [y for _, _, _, y in part]
    current = [float(q.y[t]) if q.task == 4 else 0. for _, q, t, _ in part]
    return tuple(torch.tensor(v, dtype=torch.float32, device=device) for v in (future, current))


@torch.inference_mode()
def evaluate(net, rows, device, mean, scale, batch_size):
    net.eval()
    windows = defaultdict(lambda: defaultdict(list))
    for start in range(0, len(rows), batch_size):
        part = rows[start:start + batch_size]
        inputs = experiment.batch(part, device)
        static = extras(part, device)
        pred, current, index, history = net(*inputs, **static)
        task, temp = inputs[4:]
        target = np.array([row[3] for row in part])
        main = experiment.decode(pred, task, mean, scale).cpu().numpy()
        zero = experiment.decode(net.forecast(torch.zeros_like(history), task, temp), task, mean, scale).cpu().numpy()
        q = task.cpu().numpy()
        scores = experiment.score(main, target, q)
        static_scores = experiment.score(zero, target, q)
        current_nm = (current * scale[4] + mean[4]).cpu().numpy()
        for i, ((trace, query, t, _), ids) in enumerate(zip(part, index.cpu().numpy(), strict=True)):
            unique = np.unique(ids[ids >= 0])
            role = query.mask[unique]
            values = {"score": float(scores[i]), "zero_history_score": float(static_scores[i]),
                      "distinct_atoms": int(len(unique))}
            if query.task in (4, 5, 6, 8):
                values["both_regions"] = float((role == 1).any() and (role == 2).any())
            if query.task in (4, 5):
                selected_ca = role[np.array([trace.atom_labels[a].endswith(":CA") for a in unique])]
                values["both_ca"] = float((selected_ca == 1).any() and (selected_ca == 2).any())
            if query.task == 4:
                values["current_distance_mae_nm"] = abs(float(current_nm[i]) - float(query.y[t]))
            windows[query.task][trace.protein].append(values)
    out = {}
    for task, proteins in sorted(windows.items()):
        keys = next(iter(proteins.values()))[0]
        out[task] = {key: float(np.mean([np.mean([v[key] for v in scores])
                                        for scores in proteins.values()])) for key in keys}
        out[task].update(cases=sum(map(len, proteins.values())), proteins=len(proteins))
    return out


def fit(seed, device, rows, dev, cfg, settings):
    torch.set_num_threads(1)
    indexes = experiment.training_set_index(rows)
    mean, scale = [torch.as_tensor(v, device=device) for v in experiment.normalization(rows)]
    for config in settings:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = CapacityProbe(config["atoms_per_slot"], config["coordinates"]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=.0002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["updates"], eta_min=.00015)
        stem = RUN / f"{config['id']}_{seed}"
        begin = time.monotonic()
        curves, losses, best = [], [], float("inf")
        for step in range(1, cfg["updates"] + 1):
            net.train()
            tasks = rng.integers(10, size=cfg["batch_size"])
            part = [rows[rng.choice(indexes[t])] for t in tasks]
            x = experiment.batch(part, device)
            truth, now = motion_targets(part, device)
            exploration = max(0., 1. - step / (.6 * cfg["updates"]))
            p, y0, _, _ = net(*x, **extras(part, device), exploration=exploration)
            per_case, geom = loss_terms(p, y0, x[4], truth, now, mean, scale)
            loss = per_case.mean() + .25 * geom.sum() / (x[4] == 4).sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {stem.name} at update {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optimizer.step()
            schedule.step()
            losses.append(float(loss.detach()))
            if step in cfg["checkpoints"]:
                checks = evaluate(net, dev, device, mean, scale, cfg["batch_size"])
                rank = float(np.mean([r["score"] / float(scale[t]) for t, r in checks.items()]))
                curves.append(dict(step=step, validation_score=rank, tasks=checks))
                if rank < best:
                    best = rank
                    torch.save(dict(model=net.state_dict(), step=step, mean=mean.cpu(), scale=scale.cpu()),
                               stem.with_suffix(".pt"))
                experiment.save(stem.with_suffix(".json"), {
                    "setting": config, "seed": seed, "completed_steps": step, "curve": curves,
                    "losses": losses, "device": str(device), "seconds": time.monotonic() - begin,
                    "parameters": sum(p.numel() for p in net.parameters()),
                    "checkpoint_sha256": experiment.sha(stem.with_suffix(".pt")),
                })
                print(config["id"], seed, step, round(rank, 6), checks[4], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    cfg = tomllib.loads(CONFIG.read_text())
    RUN.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    train = experiment.cases(experiment.read("train", experiment.CFG["train_replicas"]), True)
    dev_all = experiment.cases(experiment.read("validation", [experiment.CFG["validation_replica"]]))
    rng = np.random.default_rng(6032026)
    dev = [dev_all[i] for group in experiment.training_set_index(dev_all)
           for i in rng.choice(group, min(len(group), cfg["validation_cases_per_task"]), replace=False)]
    static_metadata(train)
    static_metadata(dev)
    experiment.save(RUN / "protocol.json", {
        "status": "development_capacity_screen",
        "code": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "manifest_sha256": experiment.sha(experiment.MANIFEST), "config_sha256": experiment.sha(CONFIG),
        "config": cfg, "train": experiment.coverage(train), "validation": experiment.coverage(dev),
        "data_seconds": time.monotonic() - start,
        "validation_rows": [[tr.protein, tr.temp, tr.replica, q.key, t] for tr, q, t, _ in dev],
    })
    ctx = mp.get_context("fork")
    devices = [f"cuda:{i}" for i in range(len(cfg["seeds"]))] if not args.cpu else ["cpu"] * len(cfg["seeds"])
    jobs = [ctx.Process(target=fit, args=(seed, device, train, dev, cfg, cfg["settings"]))
            for seed, device in zip(cfg["seeds"], devices, strict=True)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode != 0 for job in jobs):
        raise RuntimeError(f"Capacity fits exited with {[job.exitcode for job in jobs]}")


if __name__ == "__main__":
    main()
