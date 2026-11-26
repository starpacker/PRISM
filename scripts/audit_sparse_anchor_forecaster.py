"""Replay real anchored forecasts and perturb their projected history on development only."""

import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.regime_rollout import RegimeRollout
from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster
from scripts import run_atom_alignment as ex
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import Encoded, evaluate
from scripts.train_regime_rollout import ALL
from scripts.train_relational_rollout import STORE, GeometryModel, state_truth
from scripts.train_sparse_anchor_capacity import ARMS, RESULT, RUN, SOURCE


def from_saved(arm, seed, device):
    protocol = json.loads((RUN / "protocol.json").read_text())
    fitted = load_weights(RUN / f"{arm}_{seed}.pt", device)
    previous = load_weights(SOURCE / f"geometry_utility_{seed}.pt", device)
    config = json.loads((STORE / "protocol.json").read_text())["config"]
    capacity, dimension = ARMS[arm]
    old = GeometryModel(config).to(device)
    old.load_state_dict(previous["model"])
    study = protocol["study"]
    geometry = AnchorGeometry(dimension, study["width"], study["anchors_per_slot"]).to(device)
    dynamics = RegimeRollout(dimension).to(device)
    geometry.load_state_dict(fitted["geometry"])
    dynamics.load_state_dict(fitted["dynamics"])
    model = SparseAnchorForecaster(old.projection, geometry, dynamics, *fitted["moments"], capacity)
    return model.eval(), fitted["stats"]


@torch.inference_mode()
def project_development(model, rows, device, batch, *, geometry_batch=None):
    parts = []
    indices = []
    for start in range(0, len(rows), batch):
        cases = rows[start:start + batch]
        xyz, elem, resid, role, task, temp = ex.batch(cases, device)
        z, index = model.project(xyz,elem,resid,role,task,geometry_batch=geometry_batch,
                                 **extras(cases,device))
        indices.append(index)
        parts.append(Encoded(z, task, temp, torch.tensor([r[2] for r in cases], device=device, dtype=temp.dtype),
                             state_truth(cases, (0, *ALL), device)))
    names = Encoded.__dataclass_fields__
    return Encoded(*(torch.cat([getattr(p, field) for p in parts]) for field in names)), torch.cat(indices)


def _pair_coverage(rows, indices, encoded, stats):
    outcome = defaultdict(lambda: defaultdict(list))
    observed = (encoded.history[:, -1, 0] * stats[encoded.task, 1, 0] + stats[encoded.task, 0, 0]).cpu().numpy()
    truth = encoded.truth[:, 0, 0].cpu().numpy()
    for i, (tr, q, _, _) in enumerate(rows):
        if q.task not in (4, 5):
            continue
        kept = np.unique(indices[i][indices[i] >= 0])
        has_ca = [j for j in kept if tr.atom_labels[j].endswith(":CA")]
        both = all(r in q.mask[has_ca] for r in (1, 2))
        outcome[q.task][both].append(abs(float(observed[i] - truth[i])))
    return {q:{str(group):dict(windows=len(v), current_distance_mae_nm=float(np.mean(v)))
               for group,v in subgroup.items()} for q,subgroup in outcome.items()}


def score_interventions(arm, seed, protocol, rows, dev_path, device):
    model, stats = from_saved(arm, seed, device)
    begin = time.monotonic()
    encoding, indices = project_development(model, rows, device, protocol["study"]["projection_batch"])
    original = read(RESULT / f"secondary_{arm}_{seed}.jsonl.gz")
    with gzip.open(RESULT / f"paths_{arm}_{seed}.json.gz", "rt") as stream:
        persisted_samples = json.load(stream)
    earliest_off = encoding.history.clone()
    earliest_off[:, 0] = earliest_off[:, 1]
    collapsed = encoding.history[:, -1:].expand_as(encoding.history)
    perturbed = {"runtime_replay": encoding, "without_earliest_interval": replace(encoding, history=earliest_off),
                 "current_state_only": replace(encoding, history=collapsed)}
    notes = {}
    for name, sample in perturbed.items():
        start = time.monotonic()
        path = dev_path / f"{name}_{seed}.jsonl.gz"
        evaluate(model.dynamics, sample, rows, stats, seed, protocol["cfg"], path)
        records = read(path)
        if set(records) != set(original):
            raise ValueError("Development window mismatch")
        if name == "runtime_replay":
            worst = max(abs(records[k]["score"] - original[k]["score"]) for k in records)
            if worst > 1e-5:
                raise ValueError(f"Runtime replay diverged by {worst:.6g}")
            notes["runtime_max_score_delta"] = worst
        notes[name] = dict(sha256=ex.sha(path), seconds=time.monotonic()-start)
    return dict(rows=len(rows), seconds=time.monotonic()-begin, results=notes,
                initial_geometry_by_support=_pair_coverage(rows, indices.cpu().numpy(), encoding, stats),
                saved_path_tasks=len(persisted_samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    protocol = json.loads((RUN / "protocol.json").read_text())
    if protocol["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Development registry changed")
    specs = json.loads(REGISTRY.read_text())
    rows = ex.cases(read_development(specs))
    static_metadata(rows)
    path = RESULT / f"memory_{args.arm}"
    path.mkdir(exist_ok=True)
    seeds = protocol["seeds"]
    runs = {s:score_interventions(args.arm, s, protocol, rows, path, args.device) for s in seeds}
    cluster = {r["system"]:r["cluster"] for r in specs["validation"]}
    reference = [read(path / f"runtime_replay_{s}.jsonl.gz") for s in seeds]
    cases = sorted(reference[0])
    metadata = [(k[0],cluster[k[0]],k[1],reference[0][k]["target"]) for k in cases]
    comparison = np.mean([[data[k]["score"] for k in cases] for data in reference], axis=0)
    controls = {}
    for arm in ("without_earliest_interval","current_state_only"):
        data = [read(path / f"{arm}_{s}.jsonl.gz") for s in seeds]
        estimates = np.mean([[raw[k]["score"] for k in cases] for raw in data], axis=0)
        controls[arm] = paired_tasks(metadata, comparison, estimates, draws_seed=26114701)
    ex.save(path / "summary.json", dict(arm=args.arm, seeds=seeds, runs=runs,
        scope="48-domain development", compare_full_history_against=controls))


if __name__ == "__main__":
    main()
