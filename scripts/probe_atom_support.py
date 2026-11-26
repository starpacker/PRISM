"""Validation-only bottleneck probe using exact selected-atom distance histories."""
from collections import defaultdict
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from prism.atom_data import TASKS
from prism.atom_model import AtomModel
from scripts import probe_atom_capacity as cap
from scripts import run_atom_alignment as ex
from scripts.analyze_atom_alignment import bootstrap_ci


KEY = ("protein", "replica", "temp", "origin_ns", "task", "query", "target")
PROBES = ("distances", "selected_ids", "distances_ids", "history_z_ids")


def selected_features(x, index):
    xyz, elem, resid, role, _, _ = x
    b, s, k = index.shape
    frames = xyz.shape[1]
    batches = torch.arange(b, device=xyz.device)
    safe = index.clamp_min(0)
    coords = xyz[batches[:, None, None, None],
                 torch.arange(frames, device=xyz.device)[None, :, None, None], safe[:, None]]
    valid = index >= 0
    a, c = torch.triu_indices(k, k, offset=1, device=xyz.device)
    within = (coords[:, :, :, a] - coords[:, :, :, c]).norm(dim=-1)
    within = within.masked_fill(~(valid[:, :, a] & valid[:, :, c])[:, None], torch.nan)
    # Hard supports are in atom-index order. Use the two end atoms of each slot
    # as cross-slot landmarks, allowing a short or empty slot.
    count = valid.sum(-1)
    endpoints = torch.stack([torch.zeros_like(count), (count-1).clamp_min(0)], dim=-1)
    anchor_ids = index.gather(2, endpoints)
    anchor_xyz = xyz[batches[:, None, None, None],
                     torch.arange(frames, device=xyz.device)[None, :, None, None], anchor_ids.clamp_min(0)[:, None]]
    pairs = [(u, v, i, j) for u, v in combinations(range(s), 2)
             for i, j in product(range(2), repeat=2)]
    u, v, i, j = (list(values) for values in zip(*pairs, strict=True))
    cross = (anchor_xyz[:, :, u, i] - anchor_xyz[:, :, v, j]).norm(dim=-1)
    cross = cross.masked_fill(~((anchor_ids[:, u, i] >= 0) & (anchor_ids[:, v, j] >= 0))[:, None], torch.nan)
    distance = torch.cat([within.flatten(2), cross], dim=-1).flatten(1)
    elements = elem[batches[:, None, None], safe]
    roles = role[batches[:, None, None], safe]
    residue = resid[batches[:, None, None], safe] / resid.amax(1).clamp_min(1)[:, None, None]
    relative_id = safe / ((elem >= 0).sum(1)-1).clamp_min(1)[:, None, None]
    identity = torch.stack([relative_id, residue, elements, roles], dim=-1)
    identity = identity.masked_fill(~valid[..., None], torch.nan)
    return distance.numpy(), identity.flatten(1).numpy()


@torch.no_grad()
def extract(fold, model):
    rows, _ = cap.read_cases(fold)
    arrays = defaultdict(list)
    keys = []
    row_digest = hashlib.sha256()
    map_digest = hashlib.sha256()
    history = []
    hook = model.encoder.register_forward_hook(lambda _, inputs, output: history.append(output))
    try:
        for i in range(0, len(rows), ex.CFG["batch_size"]):
            part = rows[i:i+ex.CFG["batch_size"]]
            x = ex.batch(part, "cpu")
            _, support, _ = model(*x, horizon=1, draws=1)
            distance, identity = selected_features(x, support)
            static = np.asarray([[tr.temp, t, len(tr.residue_labels)] for tr, _, t, _ in part])
            arrays["distances"].append(np.column_stack([static, distance]))
            arrays["selected_ids"].append(np.column_stack([static, identity]))
            arrays["distances_ids"].append(np.column_stack([static, distance, identity]))
            arrays["history_z_ids"].append(np.column_stack([static, history.pop().flatten(1).numpy(), identity]))
            map_digest.update(np.asarray(support, dtype="<i8").tobytes())
            for tr, q, t, y in part:
                record = (tr.protein, tr.replica, tr.temp, t, q.task, q.key, y)
                keys.append(record)
                row_digest.update((json.dumps(record, separators=(",",":"))+"\n").encode())
    finally:
        hook.remove()
    return {k: np.concatenate(v) for k, v in arrays.items()}, keys, {
        "rows_sha256": row_digest.hexdigest(), "selected_indices_sha256": map_digest.hexdigest()}


def compare_differences(rows, gain):
    by_protein = defaultdict(list)
    for row, difference in zip(rows, gain, strict=True):
        by_protein[row["cluster"], row["protein"]].append(difference)
    clusters = defaultdict(list)
    for (cluster, _), values in by_protein.items():
        clusters[cluster].append(float(np.mean(values)))
    effects = [np.mean(values) for values in clusters.values()]
    return dict(mean=float(np.mean(effects)), cluster_effects=dict(zip(clusters, map(float, effects))),
                pointwise_ci95=bootstrap_ci(effects, cap.SEED) if len(effects) >= 2 else None)


def main():
    started = time.monotonic()
    old_path = ex.RESULT / "capacity_probe.json"
    old = json.loads(old_path.read_bytes())
    previous = old["protocol"]
    if ex.sha(Path(cap.__file__)) != previous["versions"]["script_sha256"]:
        raise ValueError("Sampling or probe script changed since the capacity analysis")
    if ex.sha(ex.MANIFEST) != previous["split_sha256"]:
        raise ValueError("Development split changed")
    path = Path(previous["original_checkpoint"])
    if (previous["checkpoint_sha256"] != ex.sha(path) or
        previous["checkpoint_sha256"] != json.loads((ex.ART/"frozen.json").read_text())[path.name]):
        raise ValueError("Original checkpoint disagrees with frozen capacity audit")
    model = AtomModel().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    torch.manual_seed(cap.SEED)
    timing = {}
    with threadpool_limits(limits=3):
        torch.set_num_threads(3)
        train, train_keys, train_hashes = extract("train", model)
        timing["training_features"] = time.monotonic()-started
        print("training", len(train_keys), round(timing["training_features"], 2), flush=True)
        start = time.monotonic()
        dev, dev_keys, dev_hashes = extract("validation", model)
        timing["validation_features"] = time.monotonic()-start
        previous_rows = old["validation_rows"]
        if [tuple(row[k] for k in KEY) for row in previous_rows] != dev_keys:
            raise ValueError("Capacity probe rows differ from the selected-geometry audit")
        rows = [{k: old_row[k] for k in (*KEY, "cluster")} for old_row in previous_rows]
        tasks = {}
        start = time.monotonic()
        for task, name in enumerate(TASKS):
            train_index = [i for i,k in enumerate(train_keys) if k[4] == task]
            index = [i for i,k in enumerate(dev_keys) if k[4] == task]
            if len(train_index) != old["tasks"][str(task)]["train"]:
                raise ValueError(f"Training sample mismatch for {name}")
            eval_rows = [rows[i] for i in index]
            y = [train_keys[i][-1] for i in train_index]
            targets = np.array([row["target"] for row in eval_rows])
            scored = {m: np.array([previous_rows[i]["future_probe"][m]["score"] for i in index])
                      for m in ("history_z", "static", "observable")}
            for method in PROBES:
                pred = cap.predict_distribution(train[method][train_index], np.asarray(y), dev[method][index], task)
                val = ex.score(pred, targets, np.full(len(index), task))
                scored[method] = val
                for row, draw, score in zip(eval_rows, pred, val, strict=True):
                    row.setdefault("probes", {})[method] = {"forecast": draw.tolist(), "score": float(score)}
            report = {m: cap.cluster_mean(eval_rows, scores) for m, scores in scored.items()}
            tasks[str(task)] = dict(name=name, train_rows=len(train_index), validation_rows=len(eval_rows),
                                    scores=report, gain_distances_vs_history_z=compare_differences(
                                        eval_rows, scored["history_z"]-scored["distances"]),
                                    gain_distances_vs_history_z_with_ids=compare_differences(
                                        eval_rows, scored["history_z_ids"]-scored["distances_ids"]))
            print(name, round(report["history_z"]-report["distances"], 5), flush=True)
        timing["probe_fits_and_predictions"] = time.monotonic()-start
    out = dict(protocol={
        "experiment": "development-only fixed-support post-hoc diagnostic",
        "fit_seed": previous["fit_seed"], "probe_seed": cap.SEED, "input_capacity": str(old_path),
        "capacity_sha256": ex.sha(old_path), "closure_checkpoint_sha256": previous["checkpoint_sha256"],
        "split_sha256": previous["split_sha256"], "script_sha256": ex.sha(Path(__file__)),
        "git": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "shared_covariates": ["temperature", "decision time", "residue count"],
        "distances": "Three frames, every within-slot upper-triangle distance and all first/last anchor combinations across distinct slots. Padding masked as NaN.",
        "selected_ids": "Per slot/atom relative topology atom and residue index, element code, static query role. Routing can encode dynamic information into the selected identities.",
        "feature_dimensions": {m: x.shape[1] for m,x in train.items()},
        "gain": "history_z score minus distance score; positive favors the exact selected distance probe",
        "inference": "Validation-only descriptive cluster-bootstrap percentile intervals, pointwise",
        "estimator": cap.SETTINGS, "quantile_levels": cap.LEVELS.tolist(), "cap_per_task": cap.LIMIT,
        "training_inputs": train_hashes, "validation_inputs": dev_hashes, "cpu_threads": 3,
    }, seconds=timing, tasks=tasks, validation_rows=rows)
    path_out = ex.RESULT / "support_probe.json"
    tmp = path_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",",":"), allow_nan=False) + "\n")
    tmp.replace(path_out)


if __name__ == "__main__":
    main()
