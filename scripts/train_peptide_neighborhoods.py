"""Fit and replay paired hard atom versus complete peptide neighborhood forecasters."""

import argparse
from collections import defaultdict
from copy import deepcopy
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

from prism.peptide_neighborhoods import (
    PeptideSelector, SelectedPeptideGeometry, STRUCTURE_TASKS, peptide_angles,
)
from prism.relational_rollout import canonical_roles
from scripts import run_atom_alignment as ex
from scripts.audit_backbone_support import metrics, topology
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_edge_projection import encode
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.regime_confirmation import load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_coherent_regime import MIXTURE_SOURCE, RESULT as PRIOR_RESULT, RUN as PRIOR, teachers_for
from scripts.train_contact_aware_support import score_saved
from scripts.train_mixture_calibration import evaluate
from scripts.train_relational_rollout import future_xyz, matched_preview
from scripts.train_sparse_anchor_capacity import fit_geometry, gather_support, optimize, project, random_batch
from scripts.train_trajectory_distillation import refit

CFG = Path("configs/peptide_neighborhoods.toml")
RUN = Path("artifacts/peptide_neighborhoods")
RESULT = Path("results/peptide_neighborhoods")
ARMS = ("source", "atom", "group")


def route_loss(router, rows, device, leads):
    xyz, elem, resid, role, task, _ = ex.batch(rows, device)
    role = canonical_roles(role, task)
    meta = extras(rows, device)
    eligible = torch.isin(task, task.new_tensor(STRUCTURE_TASKS))
    gate = router.activity(task)
    activation = F.binary_cross_entropy_with_logits(gate, eligible.to(gate.dtype))
    if not eligible.any():
        return activation, activation.new_zeros(())
    history = xyz[eligible]
    sub_rows = [row for row, use in zip(rows, eligible.tolist(), strict=True) if use]
    names, ref = meta["names"][eligible], meta["reference"][eligible]
    motif, angles, known, region, proximity, score = router(
        history, ref, elem[eligible], resid[eligible], role[eligible], task[eligible], names)
    future = future_xyz(sub_rows, xyz.shape[2], leads, device)
    orientation, _ = peptide_angles(future, motif)
    trend = (orientation * angles[:, -1:]).unflatten(-1, (2, 2)).sum(-1).mean(1)
    displacement = ((1. - trend) * known).sum(-1) / known.sum(-1).clamp_min(1)
    # Give both queried operands weight and let dynamics separate competing neighborhoods.
    role_counts = F.one_hot(region, 3).sum(1).gather(1, region).clamp_min(1)
    priority = (region > 0) * (1.40 + .25 * (20 / role_counts).sqrt().clamp_max(2.))
    utility = priority + .35 * proximity + displacement
    good = (motif[..., 2] >= 0) & known.any(-1)
    floor = torch.finfo(score.dtype).min
    target = (utility / .30).masked_fill(~good, floor).softmax(-1)
    log_prob = score.masked_fill(~good, floor).log_softmax(-1)
    ranking = F.kl_div(log_prob, target, reduction="none").sum(-1)
    return activation, ranking.masked_fill(~good.any(-1), 0.).mean()


def fit_route(router, rows, device, cfg, seed):
    start = time.monotonic()
    router.base.requires_grad_(False)
    groups = ex.training_set_index(rows)
    rng = np.random.default_rng(seed + 19397)
    opt = torch.optim.AdamW([*router.gate.parameters(), *router.rank.parameters()], lr=cfg["route_lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["route_updates"], eta_min=.0002)
    trace = []
    for step in range(1, cfg["route_updates"] + 1):
        part = [rows[i] for i in random_batch(rng, groups, cfg["route_batch"])]
        gate, rank = route_loss(router, part, device, cfg["route_leads"])
        optimize(gate + rank, router, opt, schedule)
        trace.append([float(gate.detach()), float(rank.detach())])
        if step in cfg["route_checks"]:
            print(seed, "peptide selection", step, trace[-1], flush=True)
    task = torch.arange(10, device=device)
    return dict(seconds=time.monotonic()-start, losses=trace,
                gate=router.activity(task).detach().sigmoid().tolist())


def coverage_report(selected, rows, arm, seed):
    cases = [i for i, (_, q, _, _) in enumerate(rows) if q.task in STRUCTURE_TASKS]
    support = selected.index[cases].cpu().numpy()
    tables = {}
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    path = RESULT / f"support_{arm}_{seed}.jsonl.gz"
    with gzip.open(path, "wt") as out:
        for i, ids in zip(cases, support, strict=True):
            tr, q, origin, _ = rows[i]
            if tr.protein not in tables:
                tables[tr.protein] = topology(tr)
            distinct = np.unique(ids[ids >= 0])
            obs = metrics(tr, q, distinct, tables[tr.protein])
            record = dict(protein=tr.protein, query=q.key, task=q.task, origin=origin,
                          temp=tr.temp, replica=tr.replica, distinct_atoms=len(distinct), regions=obs)
            out.write(json.dumps(record, allow_nan=False) + "\n")
            by[q.task]["distinct_atoms"][tr.protein].append(len(distinct))
            for metric in obs[0]:
                measured = [entry[metric] for entry in obs if entry[metric] is not None]
                if measured:
                    by[q.task][metric][tr.protein].append(min(measured))
    result = {task: {name: float(np.mean([np.mean(v) for v in proteins.values()]))
                     for name, proteins in values.items()} for task, values in by.items()}
    ex.save(path.with_name(path.name.removesuffix(".jsonl.gz") + ".json"),
            dict(rows=len(cases), sha256=ex.sha(path), coverage=result))
    print(seed, arm, "complete backbone", {q: round(a["complete_backbone"], 4)
                                           for q, a in result.items()}, flush=True)


def worker(seed, device, cfg, study, rows, cohorts):
    torch.set_num_threads(1)
    torch.manual_seed(seed + 26120561)
    source = PRIOR / f"coherent_{seed}.pt"
    if ex.sha(source) != json.loads(source.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed source model")
    model, stats = restore_bundle(source, device)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    arch = checkpoint["architecture"]
    del checkpoint
    dynamics = deepcopy(model.dynamics.state_dict())
    teacher = teachers_for(seed, rows, device)
    router = PeptideSelector(model.selector, arch["base_width"], cfg["groups_per_slot"], True).to(device)
    route = fit_route(router, rows, device, cfg, seed)
    activation = router.activity(torch.arange(10, device=device)).detach() > 0.
    geometry = SelectedPeptideGeometry(model.geometry, activation, cfg["peptide_channels"]).to(device)
    initial_geometry = deepcopy(geometry.state_dict())
    moments = (model.latent_mean, model.latent_scale)
    for arm in ARMS:
        grouped = arm == "group"
        start = time.monotonic()
        router.use_groups = grouped
        selector = router.base if arm == "source" else router
        sets = {k: gather_support(selector, cohort, device, study, training=False)
                for k, cohort in cohorts.items()}
        if arm == "source":
            score_saved(arm, seed, model, sets, cohorts, stats, cfg, study, moments, result_dir=RESULT)
            del sets
            continue
        train = gather_support(selector, rows, device, study, training=True)
        encoding_seconds = time.monotonic()-start
        coverage_report(sets["secondary"], cohorts["secondary"], arm, seed)
        model.selector = selector
        model.geometry = geometry
        geometry.load_state_dict(initial_geometry)
        model.dynamics.load_state_dict(dynamics)
        fit = fit_geometry(geometry, train, sets["preview"], stats, study, seed, model.capacity)
        fitted, latent, _ = project(geometry, train, model.capacity, study, training=True, moments=moments)
        preview, _, _ = project(geometry, sets["preview"], model.capacity, study, training=False, moments=moments)
        placement = refit(model.dynamics, fitted, latent, preview, cohorts["preview"], stats,
                          teacher, cfg, study, seed, "distilled")
        path = RUN / f"{arm}_{seed}.pt"
        architecture = arch | dict(peptide=dict(per_slot=cfg["groups_per_slot"],
                                                channels=cfg["peptide_channels"], use_groups=grouped))
        torch.save(dict(model=model.state_dict(), architecture=architecture, stats=stats.cpu()), path)
        ex.save(path.with_suffix(".json"), dict(arm=arm, seed=seed, sha256=ex.sha(path),
            source_sha256=ex.sha(source), encoder=fit, dynamics=placement, route=route,
            encoding_seconds=encoding_seconds, parameters=sum(p.numel() for p in model.parameters())))
        score_saved(arm, seed, model, sets, cohorts, stats, cfg, study, moments, result_dir=RESULT)
        del sets, train, fitted, preview, latent


def train_study():
    load_lock()
    previous = PRIOR / "protocol.json"
    old = json.loads(previous.read_text())
    base = MIXTURE_SOURCE / "protocol.json"
    keys = {"secondary_sha256": REGISTRY, "split_sha256": ex.MANIFEST, "train_protocol_sha256": base}
    if any(old[key] != ex.sha(path) for key, path in keys.items()):
        raise ValueError("Changed frozen inputs")
    additional = tomllib.loads(CFG.read_text())
    cfg = old["cfg"] | additional
    study = old["study"] | {k: v for k, v in additional.items() if k.startswith("geometry_")}
    all_rows = ex.cases(ex.read("train", ex.CFG["train_replicas"]), True)
    rows = [all_rows[i] for i in json.loads(base.read_text())["training_indexes"]]
    del all_rows
    dev = ex.cases(ex.read("validation", [ex.CFG["validation_replica"]]))
    cohorts = dict(primary=dev, secondary=ex.cases(read_development(json.loads(REGISTRY.read_text()))),
                   preview=matched_preview(dev, 72))
    for partition in (rows, *cohorts.values()):
        static_metadata(partition)
    for path in (RUN, RESULT):
        path.mkdir(parents=True, exist_ok=True)
    ex.save(RUN/"protocol.json", dict(cfg=cfg, study=study, arms=ARMS, config_sha256=ex.sha(CFG),
        source_sha256=ex.sha(previous), **{k: ex.sha(v) for k, v in keys.items()},
        code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        rows=dict(train=len(rows), **{k: len(v) for k, v in cohorts.items()}), history_ns=2, horizon_ns=16))
    ctx = mp.get_context("fork")
    jobs = [ctx.Process(target=worker, args=(s, f"cuda:{i}", cfg, study, rows, cohorts))
            for i, s in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode != 0 for job in jobs):
        raise RuntimeError(f"Peptide neighborhood workers exited {[job.exitcode for job in jobs]}")


def summarize_study():
    protocol = json.loads((RUN / "protocol.json").read_text())
    reg = Path("results/regime_rollout")
    info = {"primary": (ex.REG["folds"]["validation"], reg/"locked_specialists_dev.jsonl.gz", "score"),
            "secondary": (json.loads(REGISTRY.read_text())["validation"],
                          reg/"secondary_development/matched_scores.jsonl.gz", "comparator")}
    result = {}
    for cohort, (specs, reference, field) in info.items():
        scores = summarize(cohort, protocol, specs, reference, field, result_dir=RESULT)
        locked = read(reference)
        keys = sorted(locked)
        groups = {s["system"]: s["cluster"] for s in specs}
        cases = [(k[0], groups[k[0]], k[1], locked[k]["target"]) for k in keys]
        wide = {}
        worst = 0.
        for arm in ARMS:
            by_seed = []
            for seed in protocol["cfg"]["seeds"]:
                fitted = read(RESULT / f"{cohort}_{arm}_{seed}.jsonl.gz")
                if arm == "source":
                    previous = read(PRIOR_RESULT / f"{cohort}_coherent_{seed}.jsonl.gz")
                    worst = max(worst, max(abs(fitted[k]["score"]-previous[k]["score"]) for k in keys))
                by_seed.append([fitted[k]["score"] for k in keys])
            wide[arm] = np.asarray(by_seed).mean(0)
        if worst > 1e-5:
            raise ValueError(f"Frozen model could not be reproduced to tolerance: {worst}")
        comparison = paired_tasks(cases, wide["group"], wide["atom"], draws_seed=26120953)
        result[cohort] = dict(scores=scores, group_over_atom=comparison, source_replay_delta=worst)
        print(cohort, {k: round(v["gain"], 5) for k,v in comparison.items()}, flush=True)
    ex.save(RESULT / "summary.json", dict(scope="development", cohorts=result, history_ns=2, horizon_ns=16))


def replay_study():
    protocol = json.loads((RUN / "protocol.json").read_text())
    cfg, study = protocol["cfg"], protocol["study"]
    if protocol["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    rows = ex.cases(read_development(json.loads(REGISTRY.read_text())))
    static_metadata(rows)
    out = RESULT / "bundle_replay"
    out.mkdir(exist_ok=True)
    records = []
    for seed in cfg["seeds"]:
        for arm in ("atom", "group"):
            start = time.monotonic()
            weights = RUN / f"{arm}_{seed}.pt"
            model, stats = restore_bundle(weights, "cuda:0")
            encoded = encode(model, rows, "cuda:0", study)
            path = out / f"{arm}_{seed}.jsonl.gz"
            evaluate(model.dynamics, encoded, rows, stats, seed, cfg, path)
            rebuilt = read(path)
            prior = read(RESULT / f"secondary_{arm}_{seed}.jsonl.gz")
            if prior.keys() != rebuilt.keys():
                raise ValueError("Matched 48-domain replay changed the case list")
            delta = max(abs(rebuilt[k]["score"] - prior[k]["score"]) for k in prior)
            if delta > 1e-5:
                raise ValueError(f"Shared bundle replay changed by {delta}")
            records.append(dict(seed=seed, arm=arm, rows=len(rebuilt), max_delta=delta,
                weight_sha256=ex.sha(weights), score_sha256=ex.sha(path), seconds=time.monotonic()-start))
            print(seed, arm, "independent replay delta", delta, flush=True)
    ex.save(out / "summary.json", dict(scope="48-domain replay from 2 ns of raw history", records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--summarize", action="store_true")
    select.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize_study()
    elif args.replay:
        replay_study()
    else:
        train_study()


if __name__ == "__main__":
    main()
