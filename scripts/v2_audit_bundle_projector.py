"""Replay all calibrated BUNDLE overrides from native R1 prefixes without reading any future frames."""

from hashlib import sha256
import json

import numpy as np

from prism.v2.bundle_projector import BundleProjector
from prism.v2.progressive_projector import ProgressiveProjector
from prism.v2.relational_dynamics import generate_paths, load_model
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as archive
from scripts import v2_train_bundle_projector as bundle
from scripts import v2_train_open_relational_projector as native
from scripts import v2_train_progressive_projector as greedy


def replay():
    destination = bundle.DEST / "native_replay.json"
    if destination.exists():
        raise FileExistsError(destination)
    config = json.loads((bundle.DEST / "config.json").read_text())
    if config["sources"] != bundle.source_files():
        raise ValueError("frozen BUNDLE sources changed")
    fit = json.loads((bundle.DEST / "fit.json").read_text())
    archived = archive.read_gzip(bundle.DEST / "r1_critic_oof.json.gz")
    overrides = [r for r in archived if r["choices"]["greedy"] != r["choices"]["bundle"]]
    jobs = {path.name.removesuffix(".json.gz"): archive.read_gzip(path)
            for path in sorted((native.OUT / "jobs").glob("*.json.gz"))}
    all_records = [dict(row, pairs=bundle.pair_edges(row)) for job in jobs.values() for row in job["rows"]]
    sources = {items[1]["system"]: items for items in greedy.training_sources(
        json.loads((native.OUT / "config.json").read_text()))}
    checks = []
    for switched in overrides:
        case = switched["identity"]
        fold = switched["fold"]
        source = sources[case["system"]]
        root, meta, _, protocol, registered = source
        job = jobs[case["system"]]
        saved = next(row for row in job["rows"] if row["identity"] == case)
        window = next(row for row in registered["risk"] if row["origin"] == case["origin"])
        state, ranker, support, _ = bundle.fit_critics([r for r in all_records if r["fold"] != fold])
        state["thresholds"] = fit["outer_calibration"][str(fold)]["greedy"]
        policy = BundleProjector(
            ProgressiveProjector.from_state(state), ranker, support, switched["bundle_threshold"])
        shared, _, prefix, _ = joint.rebuild_prefix(root, meta, registered, window, protocol, job["cohort_layout"])
        task = next(q.task for q in shared.projected.queries if q.task.id == case["query"])
        prepared = policy.project(task, shared.projected.reference, prefix, state_budget=base.CAP[case["family"]])
        selected = "+".join(native.node_id(c) for c in prepared.auxiliaries)
        if selected != switched["choices"]["bundle"] or prepared.trace[0]["action"] != "BUNDLE":
            raise ValueError("archived ranking and native prefix choose different physical programs")
        ids = selected.split("+")
        seeds, _ = joint.seeds_and_blocks(case["family"], protocol)
        noise = np.stack([native.noises([case], node, seeds) for node in ["target", *ids]], axis=-1)
        model_path = native.FOLDS / f"fold_{fold}.json"
        model = load_model(model_path)
        kinds = [task.observable.op, *(c.node.op for c in prepared.auxiliaries)]
        histories = [prepared.target_history, *prepared.auxiliary_histories]
        refs = prepared.mapping.project(shared.projected.reference)[0]
        paths = generate_paths(model, kinds, histories, refs, innovations=noise)[0]
        probes = paths[[0, native.DRAWS, 2 * native.DRAWS]][:, [0, 24, 49], 0]
        error = float(np.max(np.abs(probes - np.asarray(saved["probes"][selected]))))
        if error > 1e-10:
            raise ValueError(f"native BUNDLE independent sample mismatch: {error}")
        checks.append(dict(identity=case, fold=fold, path=selected, clock_frames=prefix.n_frames,
                           retained_frames=prepared.retained_frames, model_sha256=bundle.digest(model_path),
                           path_sha256=sha256(paths.tobytes()).hexdigest(), draws=len(paths),
                           max_target_probe_error=error, trace=prepared.trace))
    with destination.open("x") as stream:
        json.dump(dict(cases=checks, config_sha256=bundle.digest(bundle.DEST / "config.json"),
                       fit_sha256=bundle.digest(bundle.DEST / "fit.json"), reference_future_reads=0),
                  stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    replay()
