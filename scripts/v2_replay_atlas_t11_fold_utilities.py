"""Independently replay one held R1 candidate bank per T11 donor, with 128 paths."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.context_projector import propose_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_foldwise_t11 as bench


def replay(root, source, registration, origin, protocol, saved, forecast_record):
    pdb = root/source["pdb"]
    replica = data.inspect_atlas(pdb, source["replica"])
    if (bench.coverage._digest(pdb) != source["pdb_sha256"] or bench.coverage._tag(replica.path) != source["xtc_stat"]
            or sha256(replica.sequence.encode()).hexdigest() != source["seq_hash"]):
        raise ValueError("R1 source identity changed before replay")
    stride = round(protocol["stride_ns"]/replica.dt_ns)
    width, horizon = protocol["retained_history_frames"][0], protocol["horizon_frames"]
    observed = atlas.build_structure(replica, np.arange(origin-width+1, origin+1)*stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
    local = []
    for raw in source["queries"]:
        task = bench.trial.parse_task(raw["task"])
        bound = project_query(task, reference)
        if bound.atom_indices != tuple(sorted(raw["atom_indices"])):
            raise ValueError("held R1 support changed")
        local.append(bench.trial.QueryTrace(task, raw["family"], raw["kind"], bound, execute(task.observable, observed),
                     propose_context(reference, bound, expanded=True), None, (), ()))
    window = next(w for w in registration["risk"] if w["origin"] == origin)
    shared = bench.joint.prepare_case(source, reference, observed, local, protocol, dict(registration,risk=[window]))
    q = shared.projected.queries[-1]
    names, original = forecast_record
    if q.family != "T11" or names != [c.name for c in shared.bank]:
        raise ValueError("held fold physical candidate pool changed")
    target, values, _, _ = bench.joint.projection_inputs(shared.projected, q, replay=True)
    identity = (*bench.controls._case_key(source), q.task.id, origin)
    routes = {tuple(k.split(":")):bench.rolling.restore_route(v, bench.controls.RIDGE)
              for k,v in saved["dynamics"].items() if k.startswith("gyration:")}
    tick = perf_counter()
    seeds, blocks = bench.joint.seeds_and_blocks("T11", protocol, training=True)
    paths = [np.concatenate((p, a), axis=1) for p,a in bench.trial.physical_forecasts(
        [identity], routes, target, values, defaultdict(float), family="T11", model_group=q.model_group, steps=horizon,
        candidates=shared.bank, operator_conditioned=True, seeds=seeds, sample_blocks=blocks, target_scale=q.encoding_scale)]
    seconds = perf_counter()-tick
    future = atlas.build_structure(replica, np.arange(origin+1, origin+horizon+1)*stride)
    label = label_future(q.task, np.r_[q.target, execute(q.task.observable, future)], width-1)
    if (label.event_frame-label.start if label.event else None) != window["event_lead"]:
        raise ValueError("held training prefix replay found a different reference onset")
    scores = np.stack([bench.trial.score_ensembles(q.task, q.family, p, [label])[0] for p in paths], axis=1)
    if not np.array_equal(scores, original) or bench.coverage._tag(replica.path) != source["xtc_stat"]:
        raise ValueError("the all-candidate held R1 utility did not replay exactly")
    return dict(window=identity, max_error=0., candidate_seed_scores=scores.size, candidates=len(names),
                independent_paths_per_seed=blocks*bench.trial.SAMPLES, seconds=seconds)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    raw, fit, summary = bench.load_run(args.run)
    cases, protocol, folds, _, _, _ = bench.joint.load_inputs(Namespace(**{n:bench.BASE/s for n,s in bench.STEMS.items()}))
    training = {bench.controls._case_key(c):(c,reg) for c,_,reg in cases if c["track"] == "train"}
    root = Path(tomllib.loads((bench.coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    done = {}
    for block in raw["training"]:
        fold = str(block["fold"])
        if fold in done or block["identities"][0]["family"] != "T11":
            continue
        r = block["identities"][0]
        source, registration = training[bench.controls._case_key(r)]
        state = fit["folds"][fold]
        domain = source["cluster"]
        if (folds[domain] != int(fold) or domain not in state["held_clusters"] or domain in state["training_clusters"]
                or any(w["cluster"] == domain for w in state["donor"]["rows"])):
            raise ValueError("a nominally held R1 domain appears in the donor")
        done[fold] = replay(root,source,registration,r["origin"],protocol,state,
                            (block["candidates"],block["candidate_scores_seeded"][0]))
    if set(done) != set(fit["folds"]):
        raise ValueError("some donor folds lacked an independent replay")
    total = sum(v["candidate_seed_scores"] for v in done.values())
    bench.coverage._write(args.run.with_suffix(".fold_replay.json"), dict(config_sha256=summary["config_sha256"],
        fit_sha256=summary["fit_sha256"], raw_sha256=summary["raw_sha256"], source_sha256=bench.coverage._digest(Path(__file__)),
        checked_seeds_scores=total, folds=done, max_error=0.))
    print("held R1 replay", total, "exact candidate seed scores across",len(done),"folds")


if __name__ == "__main__":
    main()
