"""Locate information lost during selection, projection, or free rollout."""

import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.peptide_neighborhoods import STRUCTURE_TASKS
from scripts import run_atom_alignment as ex
from scripts.audit_backbone_probe import extract
from scripts.audit_backbone_support import topology
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_mixture_bottleneck import features, fit, predict
from scripts.audit_sparse_anchor_forecaster import project_development
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import bootstrap_ci, paired_tasks
from scripts.summarize_regime_rollout import key, read
from scripts.train_mixture_calibration import evaluate
from scripts.train_peptide_neighborhoods import MIXTURE_SOURCE, RESULT, RUN
from scripts.train_sparse_anchor_capacity import gather_support, project


def load_protocol(cohort="secondary"):
    protocol = json.loads((RUN/"protocol.json").read_text())
    if protocol["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    if cohort == "primary":
        if protocol["split_sha256"] != ex.sha(ex.MANIFEST):
            raise ValueError("Changed primary development registry")
        registry = ex.REG["folds"]
        traces = ex.read("validation", [ex.CFG["validation_replica"]])
    else:
        registry = json.loads(REGISTRY.read_text())
        traces = read_development(registry)
    rows = ex.cases(traces)
    static_metadata(rows)
    return protocol, registry, rows


def as_features(model, rows, study, tables):
    coded, index = project_development(model, rows, "cuda:0", study["projection_batch"],
                                        geometry_batch=study["geometry_batch"])
    physical = []
    for (trace, q, t, _), ids in zip(rows, index.cpu().numpy(), strict=True):
        if trace.protein not in tables:
            tables[trace.protein] = topology(trace)
        physical.append(extract(trace, q, t, np.unique(ids[ids >= 0]), tables[trace.protein]))
    return {"selected_raw": np.stack(physical), "compressed": features(coded)}


def readouts(protocol, reg, dev, *, cohort="secondary"):
    start = time.monotonic()
    dev = [row for row in dev if row[1].task in STRUCTURE_TASKS]
    frozen = MIXTURE_SOURCE / "protocol.json"
    if protocol["train_protocol_sha256"] != ex.sha(frozen) or protocol["split_sha256"] != ex.sha(ex.MANIFEST):
        raise ValueError("Changed probe training set")
    full = ex.cases(ex.read("train", ex.CFG["train_replicas"]), True)
    train = [full[i] for i in json.loads(frozen.read_text())["training_indexes"]
             if full[i][1].task in STRUCTURE_TASKS]
    del full
    static_metadata(train)
    train_q, dev_q = [np.asarray([q.task for _, q, _, _ in partition]) for partition in (train, dev)]
    train_y, dev_y = [np.asarray([label for _, _, _, label in partition]) for partition in (train, dev)]
    cluster = {s["system"]: s["cluster"] for s in reg["validation"]}
    root = Path("results/regime_rollout")
    if cohort == "primary":
        reference, field = root/"locked_specialists_dev.jsonl.gz", "score"
        filename = "information_probe_primary"
    else:
        reference, field = root/"secondary_development/matched_scores.jsonl.gz", "comparator"
        filename = "information_probe"
    locked = read(reference)
    tables = {}
    out = RESULT / f"{filename}.jsonl.gz"
    values = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    with gzip.open(out, "wt") as stream:
        for seed in protocol["cfg"]["seeds"]:
            for arm in ("atom", "group"):
                model, _ = restore_bundle(RUN / f"{arm}_{seed}.pt", "cuda:0")
                trn = as_features(model, train, protocol["study"], tables)
                tst = as_features(model, dev, protocol["study"], tables)
                rollout = read(RESULT / f"{cohort}_{arm}_{seed}.jsonl.gz")
                for e, train_x in trn.items():
                    for q in STRUCTURE_TASKS:
                        relevant = train_q == q
                        observed = np.isfinite(train_x[relevant]).any(0)
                        models = fit(train_x[relevant][:, observed], train_y[relevant], q)
                        picked = dev_q == q
                        scores = ex.score(predict(models, tst[e][picked][:, observed], q), dev_y[picked], dev_q[picked])
                        for (tr, query, t, target), score in zip(
                                (v for v in dev if v[1].task == q), scores, strict=True):
                            row = dict(protein=tr.protein, task=q, query=query.key, origin=t,
                                       temp=tr.temp, replica=tr.replica, target=target)
                            identity = key(row)
                            reference = locked[identity]
                            if abs(reference["target"] - target) > 1e-12:
                                raise ValueError("Probe target does not match locked target")
                            values[q][e][cluster[tr.protein]][tr.protein].append(
                                (arm, float(score), rollout[identity]["score"], reference[field]))
                            stream.write(json.dumps(dict(**row, seed=seed, arm=arm, evidence=e,
                                score=float(score), free=rollout[identity]["score"],
                                locked=reference[field]), allow_nan=False) + "\n")
                print(seed, arm, "information probe", round(time.monotonic()-start, 1), flush=True)
    result = {}
    for q, measurements in values.items():
        result[q] = {}
        for evidence, groups in measurements.items():
            arms = {}
            for arm in ("atom", "group"):
                arms[arm] = np.asarray([np.mean([np.mean([r[1:] for r in rows if r[0] == arm], axis=0)
                    for rows in proteins.values()], axis=0) for proteins in groups.values()])
            delta = arms["atom"][:, 0] - arms["group"][:, 0]
            result[q][evidence] = dict(atom=arms["atom"].mean(0).tolist(),
                group=arms["group"].mean(0).tolist(), paired_ci95=bootstrap_ci(delta, 26121168 + q))
    ex.save(RESULT/f"{filename}.json", dict(scope=f"{cohort} development diagnostic", rows=len(dev),
        train_rows=len(train), columns=["direct", "free", "locked"], scores=result,
        raw_sha256=ex.sha(out), seconds=time.monotonic()-start))


def swapped_query(row):
    trace, q, t, y = row
    if q.task not in (7, 8, 9):
        return row, None
    alternatives = [x for x in trace.queries if x.task == q.task and x.key != q.key
                    and not np.array_equal(q.mask, x.mask)]
    if not alternatives:
        return row, None
    donor = min(alternatives, key=lambda x: x.key)
    return (trace, replace(q, mask=donor.mask), t, y), donor.key


def apply_original_roles(data, original, donor, device):
    changed = [i for i, name in enumerate(donor) if name is not None]
    indices = data.index[changed].cpu().numpy()
    roles = np.stack([original[i][1].mask[np.maximum(ids, 0)]
                      for i, ids in zip(changed, indices, strict=True)])
    restored = data.role.clone()
    restored[changed] = torch.as_tensor(roles, dtype=torch.long, device=device)
    data.role = restored


def interventions(protocol, reg, rows):
    out = RESULT/"interventions"
    out.mkdir(exist_ok=True)
    base_cfg, study = protocol["cfg"], protocol["study"]
    group = {s["system"]: s["cluster"] for s in reg["validation"]}
    altered, donor = zip(*(swapped_query(row) for row in rows), strict=True)
    original_scores = defaultdict(list)
    memory_scores = defaultdict(list)
    swaps = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    records = []
    for seed in base_cfg["seeds"]:
        for arm in ("atom", "group"):
            start = time.monotonic()
            model, stats = restore_bundle(RUN / f"{arm}_{seed}.pt", "cuda:0")
            moments = model.latent_mean, model.latent_scale
            real = gather_support(model.selector, rows, "cuda:0", study, training=False)
            original, _, _ = project(model.geometry, real, model.capacity, study, training=False, moments=moments)
            fitting = read(RESULT / f"secondary_{arm}_{seed}.jsonl.gz")
            known = sorted(fitting)
            original_scores[arm].append(np.asarray([fitting[k]["score"] for k in known]))
            memory = replace(original, history=original.history[:, -1:].expand_as(original.history))
            chosen = gather_support(model.selector, altered, "cuda:0", study, training=False)
            apply_original_roles(chosen, rows, donor, "cuda:0")
            route, _, _ = project(model.geometry, chosen, model.capacity, study, training=False, moments=moments)
            conditions = {"current_only": memory, "swapped_route": route}
            for name, coded in conditions.items():
                path = out / f"{arm}_{name}_{seed}.jsonl.gz"
                evaluate(model.dynamics, coded, rows, stats, seed, base_cfg, path)
                raw = read(path)
                if raw.keys() != fitting.keys():
                    raise ValueError("Intervention changed the audited windows")
                if name == "current_only":
                    memory_scores[arm].append(np.asarray([raw[k]["score"] for k in known]))
                else:
                    route_scores = raw
                records.append(dict(seed=seed, arm=arm, condition=name, rows=len(raw), sha256=ex.sha(path)))
            idx = real.index.cpu().numpy()
            wdx = chosen.index.cpu().numpy()
            path = out / f"{arm}_swap_support_{seed}.jsonl.gz"
            with gzip.open(path, "wt") as stream:
                for (tr, q, t, target), asked, keep, other in zip(rows, donor, idx, wdx, strict=True):
                    if asked is None:
                        continue
                    row = dict(protein=tr.protein, task=q.task, query=q.key, origin=t, donor=asked,
                               temp=tr.temp, replica=tr.replica, target=target)
                    k = key(row)
                    a,b = set(keep.ravel()) - {-1}, set(other.ravel()) - {-1}
                    similarity = len(a & b) / max(1,len(a | b))
                    own, wrong = (float(np.count_nonzero(q.mask[sorted(i)])) / max(len(i),1) for i in (a,b))
                    data = (fitting[k]["score"], route_scores[k]["score"], similarity, own, wrong)
                    swaps[arm][q.task][group[tr.protein]][tr.protein].append(data)
                    stream.write(json.dumps(dict(**row, original_score=data[0], swapped_score=data[1],
                        support_jaccard=similarity, original_region_fraction=own, swapped_region_fraction=wrong),
                        allow_nan=False) + "\n")
            records.append(dict(seed=seed, arm=arm, condition="swap_support",
                                rows=sum(v is not None for v in donor), sha256=ex.sha(path),
                                seconds=time.monotonic()-start))
            print(seed, arm, "interventions", round(time.monotonic()-start, 1), flush=True)
    history = {}
    result = {}
    ids = [(k[0], group[k[0]], k[1], fitting[k]["target"]) for k in known]
    for arm in swaps:
        history[arm] = paired_tasks(ids, np.mean(original_scores[arm], 0), np.mean(memory_scores[arm], 0),
                                     draws_seed=26121229)
        result[arm] = {}
        for q, groups in swaps[arm].items():
            values = np.asarray([np.mean([np.mean(r, axis=0) for r in p.values()], axis=0)
                                 for p in groups.values()])
            result[arm][q] = dict(mean=values.mean(0).tolist(), clusters=len(values),
                paired_ci95=bootstrap_ci(values[:, 1] - values[:, 0], 26121279 + q))
    ex.save(out/"summary.json", dict(scope="48-domain mechanistic interventions",
        swap_rows=sum(v is not None for v in donor),
        swap_columns=["original_brier", "swapped_brier", "support_jaccard",
                      "original_region_fraction", "swapped_region_fraction"],
        swapped=result, memory=history, records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interventions", action="store_true")
    mode.add_argument("--primary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.interventions:
        interventions(*load_protocol())
    else:
        cohort = "primary" if args.primary else "secondary"
        readouts(*load_protocol(cohort), cohort=cohort)


if __name__ == "__main__":
    main()
