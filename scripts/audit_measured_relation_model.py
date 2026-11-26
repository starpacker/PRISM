"""Package and score one shared relation model with measured pair coordinates."""

import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.pair_measurement import SelectedPairGeometry
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_relation_bottleneck import cohort_files, read_protocol
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import read
from scripts.train_contact_aware_support import score_saved
from scripts.train_relation_bottleneck import RESULT, RUN
from scripts.train_sparse_anchor_capacity import gather_support


def compare(result, cfg):
    output = {}
    for part, (registry, path, field) in cohort_files().items():
        locked = read(path)
        domain = {x["system"]:x["cluster"] for x in registry}
        keys = sorted(locked)
        ids = [(k[0],domain[k[0]],k[1],locked[k]["target"]) for k in keys]
        arms = []
        for root, variant in ((RESULT,"relation32"),(result,"measured")):
            all_seeds = []
            for seed in cfg["seeds"]:
                source = root/f"{part}_{variant}_{seed}"
                m = json.loads(source.with_suffix(".json").read_text())
                raw = source.with_suffix(".jsonl.gz")
                if ex.sha(raw) != m["sha256"]:
                    raise ValueError("Changed paired rollout output")
                scores = read(raw)
                if scores.keys() != locked.keys() or any(scores[k]["target"]!=locked[k]["target"] for k in keys):
                    raise ValueError("Measured projection changed the scoring cases")
                all_seeds.append([scores[k]["score"] for k in keys])
            arms.append(np.mean(all_seeds,axis=0))
        previous, measured = arms
        paired = paired_tasks(ids,measured,previous,draws_seed=26123698)
        specialist = paired_tasks(ids,measured,[locked[k][field] for k in keys],draws_seed=26123700)
        output[part] = dict(against_relation=paired,against_specialist=specialist)
        print(part,"measured projection", {k:round(r["gain"],5) for k,r in paired.items()},flush=True)
    ex.save(result/"summary.json",dict(source="relation-supervised 32-dimensional model",
        history_ns=2,horizon_ns=16,cohorts=output))


def export_pair_bundle(origin, destination, seed, device):
    note = json.loads(origin.with_suffix(".json").read_text())
    if note["sha256"] != ex.sha(origin):
        raise ValueError("Changed relation checkpoint")
    metadata = torch.load(origin,map_location="cpu",weights_only=True)["architecture"]
    model,stats = restore_bundle(origin,device)
    model.geometry = SelectedPairGeometry(model.geometry,stats).to(device)
    torch.save(dict(model=model.state_dict(),architecture=metadata|dict(measured_pair=True),
                    stats=stats.cpu()),destination)
    ex.save(destination.with_suffix(".json"),dict(seed=seed,source_sha256=note["sha256"],
        sha256=ex.sha(destination),parameters=sum(m.numel() for m in model.parameters())))
    return restore_bundle(destination,device)


def main():
    torch.set_num_threads(1)
    protocol = read_protocol()
    cfg, study = protocol["cfg"], protocol["study"]
    registry = json.loads(REGISTRY.read_text())
    dev = {"primary":ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),
           "secondary":ex.cases(read_development(registry))}
    for cases in dev.values():
        static_metadata(cases)
    result = RESULT/"measured"
    result.mkdir(exist_ok=True)
    for seed in cfg["seeds"]:
        start = time.monotonic()
        origin = RUN/f"relation32_{seed}.pt"
        path = RUN/f"measured_{seed}.pt"
        model,stats = export_pair_bundle(origin,path,seed,"cuda:0")
        selected = {name:gather_support(model.selector,rows,"cuda:0",study,training=False)
                    for name,rows in dev.items()}
        score_saved("measured",seed,model,selected,dev,stats,cfg,study,(model.latent_mean,model.latent_scale),
                    result_dir=result)
        manifest = path.with_suffix(".json")
        ex.save(manifest,json.loads(manifest.read_text())|dict(seconds=time.monotonic()-start))
    compare(result,cfg)


if __name__ == "__main__":
    main()
