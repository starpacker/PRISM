"""Train paired relation bottlenecks and matched stochastic rollout models."""

import argparse
from copy import deepcopy
import gzip
import json
import multiprocessing as mp
from pathlib import Path
from shutil import copyfile
import subprocess
import time
import tomllib

import numpy as np
import torch
import torch.nn.functional as F

from prism.peptide_neighborhoods import STRUCTURE_TASKS
from prism.relation_bottleneck import RelationBottleneck, RelationTrainingHeads, relation_reconstruction
from scripts import run_atom_alignment as ex
from scripts.audit_backbone_probe import extract
from scripts.audit_backbone_support import topology
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_mixture_bottleneck import features, fit, predict
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import load_lock
from scripts.train_coherent_regime import teachers_for
from scripts.train_contact_aware_support import score_saved
from scripts.train_mixture_calibration import Encoded
from scripts.train_peptide_neighborhoods import MIXTURE_SOURCE, RESULT as PREVIOUS_RESULTS, RUN as PREVIOUS
from scripts.train_relational_rollout import matched_preview
from scripts.train_sparse_anchor_capacity import gather_support, optimize, random_batch, rows_by_task
from scripts.train_trajectory_distillation import grouped_folds, refit

CFG = Path("configs/relation_bottleneck.toml")
RUN = Path("artifacts/relation_bottleneck")
RESULT = Path("results/relation_bottleneck")
FORECASTS = ("source", "physical32", "relation32")


def key_fields(row):
    tr, q, t, y = row
    return dict(protein=tr.protein, query=q.key, task=q.task, origin=t, temp=tr.temp, replica=tr.replica, target=y)


def geometry_teacher(data, rows, seed):
    start = time.monotonic()
    tables = {}
    keep = [i for i, row in enumerate(rows) if row[1].task in STRUCTURE_TASKS]
    subset = [rows[i] for i in keep]
    support = data.index[keep].cpu().numpy()
    raw = []
    for (tr, q, t, _), indexes in zip(subset, support, strict=True):
        if tr.protein not in tables:
            tables[tr.protein] = topology(tr)
        raw.append(extract(tr, q, t, np.unique(indexes[indexes >= 0]), tables[tr.protein]))
    raw = np.stack(raw)
    task = np.asarray([r[1].task for r in subset])
    observed = np.asarray([r[3] for r in subset])
    cluster = {r["system"]: r["cluster"] for r in ex.REG["folds"]["train"]}
    fold = grouped_folds(np.asarray([cluster[r[0].protein] for r in subset]), 4)
    probability = np.full(len(subset), np.nan, np.float32)
    for q in STRUCTURE_TASKS:
        for f in np.unique(fold):
            train = (task == q) & (fold != f)
            target = (task == q) & (fold == f)
            if not target.any():
                continue
            nonempty = np.isfinite(raw[train]).any(0)
            p = predict(fit(raw[train][:, nonempty], observed[train], q), raw[target][:, nonempty], q)
            probability[target] = p[:, 0]
    if not np.isfinite(probability).all():
        raise ValueError("Part of the projector teaching set is unscored")
    path = RUN/f"geometry_teacher_{seed}.jsonl.gz"
    with gzip.open(path, "wt") as out:
        for i, row in enumerate(subset):
            record = dict(**key_fields(row), fold=int(fold[i]), probability=float(probability[i]))
            out.write(json.dumps(record, allow_nan=False) + "\n")
    notes = dict(rows=len(subset), sha256=ex.sha(path), seconds=time.monotonic()-start,
                 brier={q: float(((probability[task == q] - observed[task == q])**2).mean())
                        for q in STRUCTURE_TASKS})
    ex.save(RUN/f"geometry_teacher_{seed}.json", notes)
    print(seed, "geometry teacher", notes, flush=True)
    pred = data.temp.new_zeros(len(rows))
    pred[keep] = torch.as_tensor(probability, device=pred.device)
    return pred


def chunks(data, batch):
    return (slice(i, i+batch) for i in range(0, len(data.task), batch))


@torch.inference_mode()
def cache_parent(codec, data, capacity, batch):
    return torch.cat([codec.project_prior(data.at(i, capacity)) for i in chunks(data, batch)])


@torch.inference_mode()
def encode_cached(codec, data, before, capacity, batch):
    codec.eval()
    state = torch.cat([codec.combine(before[i], data.at(i, capacity))[0] for i in chunks(data, batch)])
    return Encoded(state[:, :3], data.task, data.temp, data.origin, data.truth), state[:, 3:, 2:]


@torch.inference_mode()
def geometry_preview(codec, data, prior, stats, batch, capacity):
    codec.eval()
    scores = []
    for i in chunks(data, batch):
        state, _ = codec.combine(prior[i], data.at(i, capacity))
        estimate = state[..., :2]*stats[data.task[i], None, 1]+stats[data.task[i], None, 0]
        y = data.geometric_truth[i]
        scores.append(torch.stack(((estimate[:,-1,0]-y[:,-1,0]).abs(),
            (estimate[...,0].diff(dim=1)-y[...,0].diff(dim=1)).abs().mean(1)), dim=-1))
    s = torch.cat(scores)
    return {q: s[data.task == q].mean(0).tolist() for q in range(10)}


def fit_codec(codec, heads, data, prior, preview, stats, teacher, cfg, seed, capacity, supervised, name):
    start = time.monotonic()
    rng = np.random.default_rng(seed + 26311)
    groups = rows_by_task(data)
    params = [p for m in (codec, heads) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["representation_lr"], weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["representation_updates"], eta_min=.00015)
    losses, curve = [], []
    scales = prior.new_tensor([1., .45, .55, cfg["reconstruction_weight"] if supervised else 0.,
                               cfg["temporal_weight"] if supervised else 0.,
                               cfg["predictive_weight"] if supervised else 0.])
    task_values = (data.geometric_truth - stats[data.task, None, 0])/stats[data.task, None, 1]
    for step in range(1, cfg["representation_updates"]+1):
        i = random_batch(rng, groups, cfg["representation_batch"])
        task = data.task[i]
        state, evidence = codec.combine(prior[i], data.at(i, capacity))
        y, pred = task_values[i], state[..., :2]
        present = F.smooth_l1_loss(pred[:,:3],y[:,:3])
        motion = F.smooth_l1_loss(pred[:,:3].diff(dim=1),y[:,:3].diff(dim=1))
        future = F.smooth_l1_loss(pred[:,3:],y[:,3:])
        if supervised and evidence is not None:
            active = codec.base.active[task]
            geom, event = heads(state[active], codec.prompt(task[active]), data.temp[i][active], data.origin[i][active])
            rec, delta = relation_reconstruction(geom, evidence)
            forecast = F.binary_cross_entropy_with_logits(event, teacher[i][active])
        else:
            rec = delta = forecast = pred.new_zeros(())
        parts = torch.stack((present, motion, future, rec, delta, forecast))
        loss = (parts * scales).sum()
        if loss.requires_grad:
            optimize(loss, codec, opt, schedule)
        losses.append([float(loss.detach()), *parts.detach().tolist()])
        if step in cfg["representation_checks"]:
            metric = geometry_preview(codec, *preview, stats, cfg["representation_batch"], capacity)
            curve.append(dict(step=step, physical=metric))
            print(seed, name, "projector", step, [np.round(x, 4) for x in losses[-1]],
                  "recovery error", metric[9], flush=True)
    return dict(seconds=time.monotonic()-start, losses=losses, curve=curve)


def direct_scores(name, seed, encoded, rows):
    start = time.monotonic()
    x = {part: features(data) for part, data in encoded.items()}
    q = {part: data.task.cpu().numpy() for part, data in encoded.items()}
    labels = {part: np.asarray([r[3] for r in cases]) for part, cases in rows.items()}
    estimators = {task: fit(x["train"][q["train"] == task],
                             labels["train"][q["train"] == task], task) for task in STRUCTURE_TASKS}
    summaries = {}
    for part in ("primary", "secondary"):
        path = RESULT/f"probe_{part}_{name}_{seed}.jsonl.gz"
        count = 0
        with gzip.open(path, "wt") as out:
            for task, model in estimators.items():
                use = q[part] == task
                probability = predict(model, x[part][use], task)
                scored = ex.score(probability, labels[part][use], q[part][use])
                subset = (r for r, valid in zip(rows[part], use, strict=True) if valid)
                for r, s, p in zip(subset, scored, probability, strict=True):
                    out.write(json.dumps(dict(**key_fields(r), score=float(s), probability=float(p[0])),
                                         allow_nan=False) + "\n")
                    count += 1
        summaries[part] = dict(rows=count, sha256=ex.sha(path))
    return dict(seconds=time.monotonic()-start, cohorts=summaries)


def stage_source(seed):
    for part in ("primary", "secondary"):
        stem = f"{part}_group_{seed}"
        root = PREVIOUS_RESULTS/stem
        meta = json.loads(root.with_suffix(".json").read_text())
        data = root.with_suffix(".jsonl.gz")
        if meta["sha256"] != ex.sha(data):
            raise ValueError("Changed released source scores")
        tag = RESULT/f"{part}_source_{seed}"
        copyfile(root.with_suffix(".json"), tag.with_suffix(".json"))
        copyfile(data, tag.with_suffix(".jsonl.gz"))


def worker(seed, device, cfg, study, rows, cohorts):
    torch.set_num_threads(1)
    start = time.monotonic()
    source = PREVIOUS/f"group_{seed}.pt"
    sha = ex.sha(source)
    if sha != json.loads(source.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed parent model")
    parent, stats = restore_bundle(source, device)
    metadata = torch.load(source, map_location="cpu", weights_only=True)["architecture"]
    base, moments = parent.geometry, (parent.latent_mean.clone(), parent.latent_scale.clone())
    parent.selector.requires_grad_(False)
    parent_dyn = deepcopy(parent.dynamics.state_dict())
    torch.manual_seed(seed + 26122736)
    reference = RelationBottleneck(base, 32, *moments).to(device)
    ensemble = (("physical32",32,False), *((f"relation{d}",d,True) for d in cfg["supervised_widths"]))
    data = {k: gather_support(parent.selector, part, device, study, training=False)
            for k, part in cohorts.items()}
    data["train"] = gather_support(parent.selector, rows, device, study, training=True)
    batch = study["geometry_batch"]
    prior = {k: cache_parent(reference, v, parent.capacity, batch) for k, v in data.items()}
    ex.save(RUN/f"cache_{seed}.json",dict(seconds=time.monotonic()-start, rows=len(rows), source_sha256=sha))
    print(seed, "frozen support and parent states", round(time.monotonic()-start,1), flush=True)
    teacher = geometry_teacher(data["train"], rows, seed)
    dynamical_teacher = teachers_for(seed, rows, device)
    stage_source(seed)
    source_states = {part: Encoded(prior[part][:,:3], data[part].task, data[part].temp,
                                    data[part].origin, data[part].truth) for part in ("train","primary","secondary")}
    source_probe = direct_scores("source", seed, source_states, dict(train=rows, **cohorts))
    ex.save(RUN/f"source_probe_{seed}.json",source_probe)
    for name, d, supervise in ensemble:
        torch.manual_seed(seed + 26122736)
        codec = RelationBottleneck(base, d, *moments).to(device)
        heads = RelationTrainingHeads(codec.width).to(device)
        geometry = fit_codec(codec, heads, data["train"], prior["train"],
            (data["preview"],prior["preview"]), stats, teacher, cfg, seed, parent.capacity, supervise, name)
        coded, future = encode_cached(codec, data["train"], prior["train"], parent.capacity, batch)
        validation = {part: encode_cached(codec, data[part], prior[part], parent.capacity, batch)[0]
                       for part in ("primary","secondary")}
        probe = direct_scores(name, seed, dict(train=coded, **validation), dict(train=rows, **cohorts))
        report = dict(seed=seed, arm=name, dimension=d, supervised=supervise, geometry=geometry, probe=probe,
                      source_sha256=sha, projector_parameters=sum(p.numel() for p in codec.parameters()))
        path = RUN/f"{name}_{seed}.pt"
        if name in FORECASTS:
            view, _ = encode_cached(codec, data["preview"], prior["preview"], parent.capacity, batch)
            parent.dynamics.load_state_dict(parent_dyn)
            report["dynamics"] = refit(parent.dynamics, coded, future, view, cohorts["preview"],
                                       stats, dynamical_teacher, cfg, study, seed, "distilled")
            parent.geometry = codec
            parent.latent_mean.zero_()
            parent.latent_scale.fill_(1.)
            design = metadata | dict(relation_bottleneck=True)
            torch.save(dict(model=parent.state_dict(), architecture=design, stats=stats.cpu()), path)
            score_saved(name, seed, parent, data, cohorts, stats, cfg, study,
                        (parent.latent_mean, parent.latent_scale), result_dir=RESULT)
        else:
            torch.save(dict(geometry=codec.state_dict(), dimension=d, source_sha256=sha), path)
        ex.save(path.with_suffix(".json"),dict(sha256=ex.sha(path),**report))
        print(seed, name, "registered checkpoint and probes", flush=True)


def train_study():
    locked = load_lock()
    source = PREVIOUS/"protocol.json"
    previous = json.loads(source.read_text())
    base = MIXTURE_SOURCE/"protocol.json"
    keys = dict(secondary_sha256=REGISTRY, split_sha256=ex.MANIFEST, train_protocol_sha256=base)
    if any(ex.sha(path) != previous[k] for k, path in keys.items()):
        raise ValueError("Changed frozen experiment inputs")
    cfg = previous["cfg"] | tomllib.loads(CFG.read_text())
    study = previous["study"]
    full = ex.cases(ex.read("train",ex.CFG["train_replicas"]), True)
    rows = [full[i] for i in json.loads(base.read_text())["training_indexes"]]
    del full
    dev = ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    cohorts = dict(primary=dev, secondary=ex.cases(read_development(json.loads(REGISTRY.read_text()))),
                   preview=matched_preview(dev,72))
    for part in (rows,*cohorts.values()):
        static_metadata(part)
    for root in (RUN,RESULT):
        root.mkdir(parents=True,exist_ok=True)
    ex.save(RUN/"protocol.json",dict(cfg=cfg,study=study,arms=FORECASTS, code=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), config_sha256=ex.sha(CFG),
        source_sha256=ex.sha(source), **{k:ex.sha(path) for k,path in keys.items()},
        sealed_sha256=locked["fresh_split_sha256"], rows=dict(train=len(rows),**{k:len(v) for k,v in cohorts.items()}),
        history_ns=2,horizon_ns=16))
    fork=mp.get_context("fork")
    jobs=[fork.Process(target=worker,args=(seed,f"cuda:{i}",cfg,study,rows,cohorts))
          for i,seed in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode!=0 for job in jobs):
        raise RuntimeError(f"Relation bottleneck workers exited {[job.exitcode for job in jobs]}")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    train_study()


if __name__ == "__main__":
    main()
