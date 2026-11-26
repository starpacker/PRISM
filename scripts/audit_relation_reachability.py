"""Check whether reweighting existing physical modes can realize learned event risk."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.mixture_calibration import hard_event
from prism.peptide_neighborhoods import STRUCTURE_TASKS
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_edge_projection import encode
from scripts.audit_relation_bottleneck import cohort_files, read_protocol
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.summarize_regime_rollout import key, read
from scripts.train_regime_rollout import decode
from scripts.train_relation_bottleneck import RESULT, RUN, key_fields

DRAWS = 64


@torch.inference_mode()
def sample_components(network, data, scale, random):
    count = len(data.history)
    device = data.history.device
    dimension = data.history.shape[-1]
    logit, _, _ = network.components(data.history,data.task,data.temp,data.time)
    regime = torch.arange(4, device=device).repeat_interleave(DRAWS)[None].expand(count,-1)
    noise = torch.randn((count,4*DRAWS,16,dimension,2),device=device,generator=random)
    future = network(data.history,data.task,data.temp,16,4*DRAWS,noise=noise,regime=regime,origin=data.time)
    present = data.history[:,None,-1:].expand(-1,4*DRAWS,-1,-1)
    physical = decode(torch.cat((present,future),dim=2),scale,data.task)
    mode = hard_event(physical,data.task).float().reshape(count,4,DRAWS).mean(-1)
    return logit.softmax(-1).cpu().numpy(), mode.cpu().numpy()


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    protocol = read_protocol()
    db = json.loads(REGISTRY.read_text())
    rows = {"primary":ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),
            "secondary":ex.cases(read_development(db))}
    rows = {k:[r for r in v if r[1].task in STRUCTURE_TASKS] for k,v in rows.items()}
    groups = {c:{x["system"]:x["cluster"] for x in registry}
              for c,(registry,_,_) in cohort_files().items()}
    by = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    path = RESULT/"regime_reachability.jsonl.gz"
    with gzip.open(path,"wt") as out:
        for seed in protocol["cfg"]["seeds"]:
            net, scale = restore_bundle(RUN/f"relation32_{seed}.pt","cuda:0")
            for part,subset in rows.items():
                static_metadata(subset)
                data = encode(net,subset,"cuda:0",protocol["study"])
                probe = read(RESULT/f"probe_{part}_relation32_{seed}.jsonl.gz")
                official = read(RESULT/f"{part}_relation32_{seed}.jsonl.gz")
                random = torch.Generator(device="cuda:0").manual_seed(seed+26124511)
                for i in range(0,len(subset),40):
                    take = slice(i,i+40)
                    priors, rates = sample_components(net.dynamics,data.select(take),scale,random)
                    for r, weight, frequency in zip(subset[take],priors,rates,strict=True):
                        item = key_fields(r)
                        identity = key(item)
                        y = item["target"]
                        direct = probe[identity]["probability"]
                        bottom, top = float(frequency.min()), float(frequency.max())
                        generated = float(weight @ frequency)
                        closest = float(np.clip(direct,bottom,top))
                        gap = abs(closest-direct)
                        event_possible = np.clip(y,bottom,top)
                        scores = [top-bottom, float(gap>0.),float(gap>.10),gap,
                                  (generated-y)**2,(direct-y)**2,(closest-y)**2,
                                  (event_possible-y)**2,official[identity]["score"]]
                        protein = item["protein"]
                        by[part][item["task"]][groups[part][protein]][protein].append(scores)
                        out.write(json.dumps(dict(**item,seed=seed,cohort=part,prior=weight.tolist(),
                            conditional=frequency.tolist(),probe=direct,values=scores),allow_nan=False)+"\n")
                print(seed,part,"conditional reachability",round(time.monotonic()-start,1),flush=True)
    summary = {c:{q:np.mean([np.mean([np.mean(v,axis=0) for v in p.values()],axis=0)
                             for p in clusters.values()],axis=0).tolist() for q,clusters in tasks.items()}
               for c,tasks in by.items()}
    ex.save(RESULT/"regime_reachability.json",dict(rows={k:len(v) for k,v in rows.items()},
        draws_per_component=DRAWS, columns=["component_event_span","outside_component_range",
        "more_than_0.1_outside","absolute_probe_gap","frozen_mixture_brier","direct_brier",
        "bounded_probe_brier","label_oracle_bound","registered_rollout_brier"],
        scores=summary,sha256=ex.sha(path),seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
