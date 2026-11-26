"""Run paired sparse anchor capacity fits using the same real development windows."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch
import torch.nn.functional as F

from prism.mixture_calibration import calibration_terms, mixture_crps
from prism.regime_rollout import RegimeRollout, regime_labels
from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import AnchorGeometry, select_support, standardized_state
from scripts import run_atom_alignment as ex
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.train_mixture_calibration import (Encoded, evaluate, RUN as MIXTURE_SOURCE,
    SOURCE, weights_and_paths)
from scripts.train_regime_rollout import ALL, decode
from scripts.train_relational_rollout import STORE, GeometryModel, matched_preview, state_truth


CFG = Path("configs/sparse_anchor_capacity.toml")
RUN = Path("artifacts/sparse_anchor_capacity")
RESULT = Path("results/sparse_anchor_capacity")
ARMS = {"a64_z32": (16, 32), "a128_z32": (32, 32), "a128_z64": (32, 64), "a64_z64": (16, 64)}


@dataclass
class Selected:
    xyz: torch.Tensor
    reference: torch.Tensor
    elem: torch.Tensor
    names: torch.Tensor
    resid: torch.Tensor
    role: torch.Tensor
    index: torch.Tensor
    task: torch.Tensor
    temp: torch.Tensor
    origin: torch.Tensor
    truth: torch.Tensor
    geometric_truth: torch.Tensor

    def at(self, cases, capacity, times=slice(None)):
        return (self.xyz[cases, times, :, :capacity],
                *(x[cases, :, :capacity] for x in (self.reference, self.elem, self.names,
                                                  self.resid, self.role, self.index)),
                self.task[cases])


@torch.inference_mode()
def gather_support(router, rows, device, cfg, *, training):
    """Run the locked free selector on legal history before decoding any future supervision."""
    offsets = (-2, -1, 0, *cfg["geometry_leads"]) if training else (-2, -1, 0)
    batch = cfg["projection_batch"]
    cache = [[] for _ in Selected.__dataclass_fields__]
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        xyz, elem, resid, role, task, temp = ex.batch(part, device)
        meta = extras(part, device)
        role = canonical_roles(role, task)
        index = select_support(router, xyz, elem, resid, role, task, meta["reference"], meta["names"], 32)
        b = torch.arange(len(part), device=device)[:, None, None]
        safe = index.clamp_min(0)
        ids = safe.cpu().numpy()
        positions = np.stack([tr.xyz[origin + np.array(offsets)][:, ids[i]]
                              for i, (tr, _, origin, _) in enumerate(part)])
        values = (
            torch.from_numpy(positions).to(device), meta["reference"][b, safe], elem[b, safe],
            meta["names"][b, safe], resid[b, safe], role[b, safe], index, task, temp,
            torch.tensor([r[2] for r in part], device=device, dtype=temp.dtype),
            state_truth(part, (0, *ALL), device),
            state_truth(part, offsets if training else [-2, -1, 0], device),
        )
        for column, value in zip(cache, values, strict=True):
            column.append(value)
    return Selected(*(torch.cat(col) for col in cache))


def rows_by_task(data):
    return [torch.where(data.task == q)[0].cpu().numpy() for q in range(10)]


def random_batch(rng, groups, count):
    return np.array([rng.choice(groups[q]) for q in rng.integers(10, size=count)])


def geometry_error(net, data, stats, capacity, batch):
    net.eval()
    indices = torch.arange(len(data.task), device=data.task.device)
    errors = []
    with torch.inference_mode():
        for i in indices.split(batch):
            z = net(*data.at(i, capacity))
            predicted = net.read(z, data.task[i]) * stats[data.task[i], None, 1] + stats[data.task[i], None, 0]
            true = data.geometric_truth[i]
            errors.append(torch.stack(((predicted[:, -1, 0] - true[:, -1, 0]).abs(),
                                       (predicted[..., 0].diff(dim=1) - true[..., 0].diff(dim=1)).abs().mean(1)),
                                      dim=-1))
    rows = torch.cat(errors)
    return {q: rows[data.task == q].mean(0).tolist() for q in range(10)}


def fit_geometry(net, train, preview, stats, cfg, seed, capacity):
    start = time.monotonic()
    rng = np.random.default_rng(seed + 6229)
    groups = rows_by_task(train)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["geometry_lr"], weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["geometry_updates"], eta_min=.00015)
    losses, curve = [], []
    for step in range(1, cfg["geometry_updates"] + 1):
        net.train()
        i = random_batch(rng, groups, cfg["geometry_batch"])
        task = train.task[i]
        value = (train.geometric_truth[i] - stats[task, None, 0]) / stats[task, None, 1]
        estimate = net.read(net(*train.at(i, capacity)), task)
        present = F.smooth_l1_loss(estimate[:, :3], value[:, :3])
        evolution = F.smooth_l1_loss(estimate[:, :3].diff(dim=1), value[:, :3].diff(dim=1))
        future = F.smooth_l1_loss(estimate[:, 3:], value[:, 3:])
        loss = present + .45 * evolution + .55 * future
        optimize(loss, net, opt, schedule)
        losses.append([float(x.detach()) for x in (loss, present, evolution, future)])
        if step in cfg["geometry_checks"]:
            scores = geometry_error(net, preview, stats, capacity, cfg["geometry_batch"])
            curve.append(dict(step=step, geom=scores))
            print("geometry", seed, capacity, net.observable[0].in_features - net.width,
                  step, "distance, contact", scores[4], scores[5], flush=True)
    return dict(parameters=sum(p.numel() for p in net.parameters()), seconds=time.monotonic()-start,
                losses=losses, curve=curve)


def optimize(loss, model, optimizer, schedule):
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite sparse anchor training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
    optimizer.step()
    schedule.step()


@torch.inference_mode()
def project(net, data, capacity, cfg, *, training, moments=None):
    net.eval()
    batch = cfg["geometry_batch"]
    vectors = []
    for start in range(0, len(data.task), batch):
        i = slice(start, start + batch)
        z = net(*data.at(i, capacity))
        vectors.append((z[..., 2:], net.read(z, data.task[i])))
    latent = torch.cat([z for z, _ in vectors])
    measured = torch.cat([prediction for _, prediction in vectors])
    if moments is None:
        history = latent[:, :3]
        moments = (history.mean((0, 1)), history.std((0, 1)).clamp_min(.005))
    state = standardized_state(measured, latent, *moments)
    encoded = Encoded(state[:, :3], data.task, data.temp, data.origin, data.truth)
    future = state[:, 3:, 2:] if training else None
    return encoded, future, moments


def fit_dynamics(model, train, latent, preview, preview_rows, stats, cfg, study, seed, arm):
    start = time.monotonic()
    rng = np.random.default_rng(seed + 4834)
    torch.manual_seed(seed+752)
    device = train.history.device
    groups = rows_by_task(train)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["updates"], eta_min=.00010)
    loss_trace, curve = [], []
    labels = regime_labels(train.truth, train.task, stats[train.task, 1, 0])
    weights = torch.tensor([*cfg["weights"][:4], 0., 0.], dtype=stats.dtype, device=device)
    for step in range(1, cfg["updates"] + 1):
        model.train()
        i = random_batch(rng, groups, cfg["batch_size"])
        batch = train.select(i)
        logits, sample_weights, paths = weights_and_paths(model, batch, cfg["draws_per_regime"])
        temperature = np.interp(step, (0, cfg["updates"]), cfg["temperature"])
        terms = calibration_terms(decode(paths, stats, batch.task), batch.truth, batch.task,
                                  sample_weights, stats, temperature)
        auxiliary = mixture_crps(paths[:, :, study["geometry_leads"], 2:], latent[i], sample_weights).mean()
        components = torch.stack([term.mean() for term in terms])
        classification = F.cross_entropy(logits, labels[i])
        loss = (components * weights).sum() + cfg["class_weight"] * classification + study["latent_loss_weight"] * auxiliary
        optimize(loss, model, opt, schedule)
        loss_trace.append([float(loss.detach()), *components.detach().tolist(),
                           float(auxiliary.detach()), float(classification.detach())])
        if step in cfg["checks"]:
            metrics, _ = evaluate(model, preview, preview_rows, stats, seed, cfg)
            curve.append(dict(step=step, metrics=metrics))
            print("dynamics", seed, arm, step, "distance, contact", metrics[4][0], metrics[5][0], flush=True)
    return dict(parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic()-start,
                losses=loss_trace, curve=curve)


@torch.inference_mode()
def support_examples(net, data, rows, capacity):
    chosen = [int(torch.where(data.task == q)[0][0]) for q in range(10)]
    _, weights, centers = net(*data.at(chosen, capacity), describe=True)
    out = {}
    for i, j in enumerate(chosen):
        tr, q, t, _ = rows[j]
        ids = data.index[j, :, :capacity].cpu().tolist()
        out[q.task] = dict(protein=tr.protein, query=q.key, origin=t, index=ids,
                           atoms=[[tr.atom_labels[x] if x >= 0 else None for x in slot] for slot in ids],
                           weights=weights[i, -1].cpu().tolist(), centers_nm=centers[i, -1].cpu().tolist())
    return out


def coverage(data, rows, capacity):
    rates = defaultdict(lambda: defaultdict(list))
    for ids, (tr, q, _, _) in zip(data.index[:, :, :capacity].cpu().numpy(), rows, strict=True):
        unique = np.unique(ids[ids >= 0])
        labels = np.array([tr.atom_labels[i].endswith(":CA") for i in unique])
        roles = q.mask[unique]
        rates[q.task][tr.protein].append([len(unique), bool(1 in roles and 2 in roles),
            bool(1 in roles[labels] and 2 in roles[labels])])
    return {q:np.mean([np.mean(items,0) for items in cases.values()],0).tolist() for q,cases in rates.items()}


def worker(seed, device, study, cfg, old, rows, cohorts, arms):
    torch.set_num_threads(1)
    t0 = time.monotonic()
    base = load_weights(SOURCE / f"geometry_utility_{seed}.pt", device)
    selector = GeometryModel(old["config"]).to(device).eval()
    selector.load_state_dict(base["model"])
    datasets = {name: gather_support(selector.projection, cases, device, study, training=(name=="train"))
                for name, cases in {"train":rows, **cohorts}.items()}
    ex.save(RUN / f"supports_{seed}.json", dict(seconds=time.monotonic()-t0,
        coverage={f"a{4*k}": {name:coverage(datasets[name], cohorts[name], k) for name in ("primary","secondary")}
                  for k in (16,32)}))
    print(seed, "cached hard support", round(time.monotonic()-t0, 1), flush=True)
    del selector
    stats = base["stats"]
    for arm in arms:
        k, dimension = ARMS[arm]
        torch.manual_seed(seed + 1519)
        net = AnchorGeometry(dimension, study["width"], study["anchors_per_slot"]).to(device)
        history = fit_geometry(net, datasets["train"], datasets["preview"], stats, study, seed, k)
        started = time.monotonic()
        encoded, latent, moments = project(net, datasets["train"], k, study, training=True)
        dev = {name:project(net, datasets[name], k, study, training=False, moments=moments)[0] for name in cohorts}
        history["encoding_seconds"] = time.monotonic()-started
        torch.manual_seed(seed + 1520)
        model = RegimeRollout(dimension).to(device)
        fitted = fit_dynamics(model, encoded, latent, dev["preview"], cohorts["preview"], stats, cfg, study, seed, arm)
        path = RUN / f"{arm}_{seed}.pt"
        torch.save(dict(geometry=net.state_dict(), dynamics=model.state_dict(),
                        stats=stats.cpu(), moments=[v.cpu() for v in moments]), path)
        ex.save(path.with_suffix(".json"), dict(arm=arm, seed=seed, capacity=k, dimension=dimension,
            geometry=history, dynamics=fitted, sha256=ex.sha(path)))
        examples = support_examples(net, datasets["primary"], cohorts["primary"], k)
        for name in ("primary", "secondary"):
            started = time.monotonic()
            raw = RESULT / f"{name}_{arm}_{seed}.jsonl.gz"
            metrics, samples = evaluate(model, dev[name], cohorts[name], stats, seed, cfg, raw)
            ex.save(RESULT / f"{name}_{arm}_{seed}.json", dict(scores=metrics, sha256=ex.sha(raw),
                rows=len(cohorts[name]), seconds=time.monotonic()-started))
            if name == "primary":
                with gzip.open(RESULT / f"paths_{arm}_{seed}.json.gz", "wt") as stream:
                    json.dump({q:dict(**p, support=examples[q]) for q,p in samples.items()}, stream)
            print(seed, name, arm, "distance, contact", metrics[4][0], metrics[5][0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize_saved()
        return
    study = tomllib.loads(CFG.read_text())["study"]
    parent = json.loads((MIXTURE_SOURCE / "protocol.json").read_text())
    if parent["split_sha256"] != ex.sha(ex.MANIFEST) or parent["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Changed frozen window definitions")
    old = json.loads((STORE / "protocol.json").read_text())
    fits = dict(parent["cfg"], updates=800, checks=[200,400,800])
    all_rows = ex.cases(ex.read("train", ex.CFG["train_replicas"]), True)
    rows = [all_rows[i] for i in parent["training_indexes"]]
    primary = ex.cases(ex.read("validation", [ex.CFG["validation_replica"]]))
    cohorts = dict(primary=primary, preview=matched_preview(primary,72),
        secondary=ex.cases(read_development(json.loads(REGISTRY.read_text()))))
    for cases in (rows, *cohorts.values()):
        static_metadata(cases)
    for p in (RUN, RESULT):
        p.mkdir(parents=True, exist_ok=True)
    arms = args.arms or study["arms"]
    ex.save(RUN / "protocol.json", dict(code=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
        cfg=fits, study=study, arms=arms, parent_sha256=ex.sha(MIXTURE_SOURCE/"protocol.json"),
        config_sha256=ex.sha(CFG), split_sha256=ex.sha(ex.MANIFEST), secondary_sha256=ex.sha(REGISTRY),
        seeds=study["seeds"], train_rows=len(rows), cohorts={k:len(v) for k,v in cohorts.items()}))
    ctx = mp.get_context("fork")
    jobs = [ctx.Process(target=worker, args=(s, f"cuda:{i}", study, fits, old, rows, cohorts, arms))
            for i,s in enumerate(study["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode != 0 for job in jobs):
        raise RuntimeError(f"Sparse capacity jobs exited {[job.exitcode for job in jobs]}")


def summarize_saved():
    from scripts.regime_confirmation import paired_tasks
    from scripts.summarize_mixture_calibration import summarize
    from scripts.summarize_regime_rollout import read
    protocol = json.loads((RUN / "protocol.json").read_text())
    lock = Path("results/regime_rollout")
    specs = json.loads(REGISTRY.read_text())["validation"]
    report, contrasts = {}, {}
    pairs = (("a64_z32","a128_z32"),("a64_z64","a128_z64"),
             ("a64_z32","a64_z64"),("a128_z32","a128_z64"))
    for name, rows, comparator, field in (
        ("primary",ex.REG["folds"]["validation"],lock/"locked_specialists_dev.jsonl.gz","score"),
        ("secondary",specs,lock/"secondary_development/matched_scores.jsonl.gz","comparator"),
    ):
        report[name] = summarize(name, protocol, rows, comparator, field, result_dir=RESULT)
        locked = read(comparator)
        keys = sorted(locked)
        cluster = {r["system"]:r["cluster"] for r in rows}
        identifiers = [(k[0],cluster[k[0]],k[1],locked[k]["target"]) for k in keys]
        arms = {}
        for arm in protocol["arms"]:
            raw = [read(RESULT / f"{name}_{arm}_{seed}.jsonl.gz") for seed in protocol["seeds"]]
            arms[arm] = np.mean([[records[k]["score"] for k in keys] for records in raw], axis=0)
        contrasts[name] = {f"{new}_over_{old}": paired_tasks(identifiers, arms[new], arms[old],
                           draws_seed=26114721) for old,new in pairs if {old,new}.issubset(arms)}
    ex.save(RESULT / "summary.json", dict(scope="development", result=report, capacity_contrasts=contrasts))


if __name__ == "__main__":
    main()
