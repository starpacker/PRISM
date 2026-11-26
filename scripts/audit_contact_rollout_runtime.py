"""Export and replay a complete relation-aware model without training-time artifacts."""

import json
import time

import torch

from prism.contact_aware_support import ContactAwareSelector
from prism.calibrated_modes import AdjustedRegimeRollout
from prism.edge_projection import SelectedEdgeGeometry
from prism.pair_measurement import SelectedPairGeometry
from prism.peptide_neighborhoods import PeptideSelector, SelectedPeptideGeometry
from prism.regime_rollout import RegimeRollout
from prism.relation_bottleneck import RelationBottleneck
from prism.relational_rollout import RelationalProjection
from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster
from scripts import run_atom_alignment as ex
from scripts.audit_contact_selector import restore_selector
from scripts.audit_sparse_anchor_forecaster import from_saved, project_development
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.summarize_regime_rollout import read
from scripts.train_contact_aware_support import RESULT, RUN
from scripts.train_mixture_calibration import evaluate
from scripts.train_relational_rollout import STORE


def restore_bundle(path, device):
    """Load one shared task-conditioned model and its training-set physical scales."""
    return assemble_bundle(load_weights(path,device),device)


def assemble_bundle(bundle, device):
    c=bundle["architecture"]
    base=RelationalProjection(c["base_coordinates"],c["base_atoms"],c["base_width"])
    selector=ContactAwareSelector(base,c["base_width"],edge_width=c["edge_width"],
                                  reuse_penalty=c["reuse_penalty"])
    geometry=AnchorGeometry(c["dimension"],c["geometry_width"],c["anchors_per_slot"])
    state=bundle["model"]
    peptide=c.get("peptide")
    relation=c.get("relation_bottleneck")
    pair=c.get("measured_pair")
    outer="geometry.base" if pair else "geometry"
    key=f"{outer}.base" if relation else outer
    prior_mean=state[f"{outer}.prior_mean" if relation else "latent_mean"]
    prior_scale=state[f"{outer}.prior_scale" if relation else "latent_scale"]
    if c.get("edge_channels"):
        edge_key=f"{key}.base" if peptide else key
        geometry=SelectedEdgeGeometry(geometry,state[f"{edge_key}.active"],bundle["stats"],
                                      prior_mean,prior_scale,c["edge_channels"])
    if peptide:
        selector=PeptideSelector(selector,c["base_width"],peptide["per_slot"],peptide["use_groups"])
        geometry=SelectedPeptideGeometry(geometry,state[f"{key}.active"],peptide["channels"])
    if relation:
        geometry=RelationBottleneck(geometry,c["dimension"],prior_mean,prior_scale)
    if pair:
        geometry=SelectedPairGeometry(geometry,bundle["stats"])
    roll=AdjustedRegimeRollout if c.get("regime_adjustment") else RegimeRollout
    dynamics=roll(c["dimension"])
    dim=c["dimension"]-2
    model=SparseAnchorForecaster(selector,geometry,dynamics,torch.zeros(dim),torch.ones(dim),c["capacity"]).to(device)
    model.load_state_dict(bundle["model"])
    return model.eval(),bundle["stats"]


def export(seed, cfg, study, device):
    source,_=from_saved(cfg["anchor_arm"],seed,device)
    source.selector=restore_selector(source.selector,seed,cfg,device)
    fitting=load_weights(RUN/f"relations_{seed}.pt",device)
    source.geometry.load_state_dict(fitting["geometry"])
    source.dynamics.load_state_dict(fitting["dynamics"])
    source.latent_mean.copy_(fitting["moments"][0])
    source.latent_scale.copy_(fitting["moments"][1])
    base=json.loads((STORE/"protocol.json").read_text())["config"]
    architecture=dict(base_coordinates=base["coordinates"],base_atoms=base["atoms_per_slot"],
        base_width=base["width"],dimension=source.dynamics.dimension,geometry_width=study["width"],
        anchors_per_slot=study["anchors_per_slot"],edge_width=cfg["edge_width"],
        reuse_penalty=cfg["reuse_penalty"],capacity=source.capacity,
        projection_batch=study["projection_batch"],geometry_batch=study["geometry_batch"],
        evaluation_batch=cfg["evaluation_batch"])
    path=RUN/f"shared_relations_{seed}.pt"
    torch.save(dict(model=source.state_dict(),architecture=architecture,stats=fitting["stats"]),path)
    ex.save(path.with_suffix(".json"),dict(seed=seed,sha256=ex.sha(path),architecture=architecture,
        provenance={name:ex.sha(RUN/f"{name}_{seed}.pt") for name in ("relations","selector")},
        scope="development candidate"))
    return path


def main():
    torch.set_num_threads(1)
    device="cuda:0"
    proto=json.loads((RUN/"protocol.json").read_text())
    cfg,study=proto["cfg"],proto["study"]
    if proto["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    cases=ex.cases(read_development(json.loads(REGISTRY.read_text())))
    static_metadata(cases)
    audits={}
    for seed in cfg["seeds"]:
        start=time.monotonic()
        bundle=export(seed,cfg,study,device)
        rebuilt,stats=restore_bundle(bundle,device)
        old=read(RESULT/f"secondary_relations_{seed}.jsonl.gz")
        encoding,_=project_development(rebuilt,cases,device,study["projection_batch"],
                                        geometry_batch=study["geometry_batch"])
        path=RESULT/f"bundle_replay_{seed}.jsonl.gz"
        evaluate(rebuilt.dynamics,encoding,cases,stats,seed,cfg,path)
        replay=read(path)
        if replay.keys()!=old.keys():
            raise ValueError("Standalone replay changed the evaluation windows")
        worst=max(abs(replay[k]["score"]-old[k]["score"]) for k in old)
        if worst>1.e-5:
            raise ValueError(f"Standalone replay changed scores by {worst}")
        audits[seed]=dict(rows=len(replay),seconds=time.monotonic()-start,difference=worst,
                          model_sha256=ex.sha(bundle),score_sha256=ex.sha(path))
        print(seed,len(replay),worst,flush=True)
    ex.save(RESULT/"bundle_audit.json",dict(scope="48-domain development only",results=audits))


if __name__=="__main__":
    main()
