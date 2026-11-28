"""Restore saved projector weights and replay single-prefix ATLAS routes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.context_projector import (
    ContextCandidate, GainRanker, candidate_indices, context_mapping, encode_context, measure_context, propose_context,
)
from prism.v2.dynamics import TokenDynamics
from prism.v2.labels import label_future
from prism.v2.operators import execute, parse_selector
from prism.v2.query_projector import project_query
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_context as context_trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


MODES = ("target_stream", "fixed_by_kind", "learned_rank", "learned_stop")
EXPANDED_MODES = (*MODES, "fixed_matched_distance", "learned_matched_distance")
REPLAYS_PER_KIND = 2


def restore_model(state, ridge):
    mean, scale, coef, noise = (np.asarray(state[name], dtype=float) for name in ("mean", "scale", "coef", "noise"))
    return StreamingMemory(TokenDynamics(2, mean, scale, coef, noise, ridge),
                           state["observed_frames"], state["decay"])


def restore_ranker(state):
    return GainRanker(**{name: np.asarray(value) if name != "intercept" else value for name, value in state.items()})


def positional_task_description(task, topology):
    """Express the same addressed atoms through chain-relative topology positions."""
    def convert(node):
        if not isinstance(node, dict):
            return node
        converted = {key: convert(value) for key, value in node.items()}
        if node.get("op") not in {"center", "mass_center"}:
            return converted
        selector = parse_selector(node)
        chains = np.isin(topology.chain_id, selector.chains) if selector.chains else slice(None)
        order = tuple(dict.fromkeys(zip(topology.chain_id[chains], topology.residue_index[chains], strict=True)))
        selected = selector.mask(topology)
        addressed = set(zip(topology.chain_id[selected], topology.residue_index[selected], strict=True))
        positions = [i for i, key in enumerate(order) if key in addressed]
        if not positions:
            raise ValueError("the equivalent description has no supported positions")
        for key in ("select", "atoms", "region"):
            converted.pop(key, None)
        converted["select"] = dict(chains=list(selector.chains), positions=positions,
                                   names=list(selector.names), elements=list(selector.elements))
        return converted

    description = dict(task.raw, id=f"{task.id}_by_position", observable=convert(task.raw["observable"]))
    return parse_task(json.dumps({"task": description}))


def audit_descriptions(task, wrong, reference, observed, ranker, original):
    """Check equivalent syntax and a genuinely different target on the same prefix."""
    def support(mapping):
        return tuple(mapping.provenance.get("target_atoms", mapping.provenance.get("atom_indices", ())))

    alias = positional_task_description(task, reference)
    mapping, values = original
    alias_mapping, alias_values = ranker.project(alias, reference, observed, allow_stop=False, bank="typed")
    delta = float(np.max(np.abs(values - alias_values)))
    if (support(mapping) != support(alias_mapping)
            or mapping.provenance.get("context_atoms") != alias_mapping.provenance.get("context_atoms")
            or mapping.provenance.get("context_operator") != alias_mapping.provenance.get("context_operator")
            or delta > 1e-12):
        raise ValueError("equivalent task address changed the selected mapping or observations")
    wrong_task = parse_task(wrong["task"])
    swapped, _ = ranker.project(wrong_task, reference, observed, allow_stop=False, bank="typed")
    if support(swapped) != tuple(sorted(wrong["atom_indices"])) or support(swapped) == support(mapping):
        raise ValueError("a different physical query did not bind its own registered atoms")
    return dict(equivalent_task_sha256=alias.hash, max_projected_value_delta=delta,
                exact_target_atoms=support(mapping), equivalent_target_atoms=support(alias_mapping),
                chosen_context_atoms=mapping.provenance.get("context_atoms"),
                equivalent_context_atoms=alias_mapping.provenance.get("context_atoms"),
                wrong_query=wrong_task.id, wrong_target_atoms=support(swapped),
                wrong_context_atoms=swapped.provenance.get("context_atoms"))


def select_routes(reference, observed, task, kind, ranker, fixed, *, expanded=False):
    routes, elapsed = {}, {}
    for mode in (EXPANDED_MODES if expanded else MODES):
        started = time.perf_counter()
        bank = "size_matched_distance" if mode.endswith("matched_distance") else "typed"
        if mode.startswith("learned"):
            routes[mode] = ranker.project(task, reference, observed, allow_stop=mode == "learned_stop",
                                         bank=bank if expanded else None)
        else:
            bound = project_query(task, observed)
            if mode == "target_stream":
                routes[mode] = bound.mapping, bound.values
            else:
                pool = propose_context(reference, bound, expanded=expanded)
                allowed = candidate_indices(pool, bank) if expanded else range(len(pool))
                candidates = {pool[i].name: pool[i] for i in allowed}
                selected = next(candidates[name] for name in fixed[kind] if name in candidates)
                routes[mode] = (context_mapping(task, bound, selected),
                                np.column_stack((bound.values, measure_context(observed, (selected,)))))
        elapsed[mode] = dict(project_s=time.perf_counter() - started)
    return routes, elapsed


def load_prefix(atlas_root, case, row, config):
    pdb, xtc = atlas_root / case["pdb"], atlas_root / case["xtc"]
    if coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(xtc) != case["xtc_stat"]:
        raise ValueError("saved rollout source changed")
    replica = data.inspect_atlas(pdb, case["replica"])
    if sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]:
        raise ValueError("saved rollout topology sequence changed")
    stride = round(config["stride_ns"] / replica.dt_ns)
    if stride < 1 or not np.isclose(stride * replica.dt_ns, config["stride_ns"], rtol=0, atol=1e-8):
        raise ValueError("saved rollout source grid changed")
    desc = next(q for q in case["queries"] if q["task"]["id"] == row["query"])
    task, origin = parse_task(desc["task"]), row["origin"]
    width = task.protocol.history_frames
    obs = atlas.build_structure(replica, np.arange(origin - width + 1, origin + 1) * stride)
    reference = replace(obs, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
    return desc, task, obs, reference, replica, stride


def replay_case(atlas_root, case, row, layout, config, models, ranker, fixed):
    started = time.perf_counter()
    desc, task, obs, reference, replica, stride = load_prefix(atlas_root, case, row, config)
    family, origin = desc["family"], row["origin"]
    width, steps = task.protocol.history_frames, task.horizon_frames
    load_s = time.perf_counter() - started
    routes, timings = select_routes(reference, obs, task, desc["kind"], ranker, fixed,
                                     expanded="expanded_context" in config)

    identity = controls._window_key(row)
    key = int.from_bytes(sha256(json.dumps(identity).encode()).digest()[:4], "little")
    group = controls._model_group(desc)
    operator_conditioned = config.get("expanded_context", {}).get("operator_conditioned_dynamics", False)
    d = controls.encode(family, np.zeros(1) if family == "T02" else np.ones(1)).shape[-1]
    forecasts, evidence = {}, {}
    for mode, (mapping, values) in routes.items():
        choice = "stop" if mode == "target_stream" else row["choices"][mode]
        if choice != "stop":
            if (tuple(mapping.provenance["context_atoms"]) != tuple(layout["candidate_atoms"][choice])
                    or mapping.hash != layout["candidate_mapping_sha256"][choice]):
                raise ValueError("restored query selected different atom support or program")
        elif mapping.dim != 1:
            raise ValueError("restored STOP retained a context variable")
        started = time.perf_counter()
        encoded = controls.encode(family, values[:, 0])
        dynamics_label = "target"
        if mapping.dim > 1:
            candidate = ContextCandidate(mapping.provenance["context_name"], mapping.provenance["context_atoms"],
                                         mapping.variables[1].node,
                                         reference_value=mapping.provenance["context_reference_value"])
            dynamics_label = context_trial.augmented_dynamics_label(
                candidate.node.op, operator_conditioned=operator_conditioned)
            encoded = np.column_stack((encoded, encode_context(values[:, 1:], (candidate,))))
        model = models[f"{group}:{dynamics_label}"]
        ensemble = []
        for seed in config["rollout_seeds"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, key]))
            full_noise = rng.normal(size=(steps, config["samples"], d + 1)).transpose(1, 0, 2)
            paths = model.generate_batch(encoded[None], full_noise[None, ..., :encoded.shape[1]])
            ensemble.append(controls.decode(family, paths[0, ..., :d]))
        forecasts[mode] = np.stack(ensemble)
        timings[mode]["three_seed_rollout_and_readout_s"] = time.perf_counter() - started
        evidence[mode] = dict(choice=choice, state_scalars=model.cached_scalars, mapping_sha256=mapping.hash,
                              dynamics=f"{group}:{dynamics_label}")

    descriptions = None
    if "expanded_context" in config:
        wrong = next(q for q in case["queries"] if q["task"]["id"] == layout["swapped_query"])
        descriptions = audit_descriptions(task, wrong, reference, obs, ranker, routes["learned_rank"])

    # The evaluator is the first code path that requests post-origin frames.
    truth = atlas.build_structure(replica, np.arange(origin + 1, origin + steps + 1) * stride)
    truth_values = execute(task.observable, truth)
    label = label_future(task, np.r_[routes["target_stream"][1][:, 0], truth_values], width - 1)
    event_lead = label.event_frame - label.start if label.event else None
    if "event_lead" in row and row["event_lead"] != event_lead:
        raise ValueError("restored truth has a different event lead")
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("saved rollout source changed during replay")
    for mode in routes:
        scores = context_trial.score_ensembles(task, family, forecasts[mode][None], [label])[0]
        archived = np.asarray(row["candidate_scores_seeded"][evidence[mode]["choice"]])
        delta = float(np.max(np.abs(scores - archived)))
        if delta > 1e-10:
            raise ValueError(f"restored rollout scores changed: {identity} {mode} delta={delta}")
        evidence[mode].update(scores=scores.tolist(), max_archived_delta=delta, **timings[mode])
    result = dict(identity=identity, track=row["track"], family=family, kind=desc["kind"],
                  observed_frames=width, future_frames=steps, load_prefix_s=load_s, arms=evidence)
    if family == "T04":
        result["event_lead"] = event_lead
    if descriptions is not None:
        result["description_audit"] = descriptions
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="frozen context trial prefix")
    parser.add_argument("--out", type=Path, required=True, help="new replay file name")
    args = parser.parse_args()
    config = args.artifact.with_suffix(".config.json")
    fit = args.artifact.with_suffix(".fit.json")
    summary = args.artifact.with_suffix(".summary.json")
    raw = args.artifact.with_suffix(".raw.json.gz")
    parent, fitted, expected = (json.loads(path.read_bytes()) for path in (config, fit, summary))
    config_hash = coverage._digest(config)
    if (fitted["config_sha256"] != config_hash or expected["config_sha256"] != config_hash
            or expected["fit_sha256"] != coverage._digest(fit)
            or expected["raw_sha256"] != coverage._digest(raw) or expected["failures"]):
        raise ValueError("saved projector artifact changed")
    cohort, _, reference, parents = context_trial.load_inputs()
    if "contact_refinement" in parent:
        context_trial.add_direct_comparator(reference, parents)
    if parent["parents"] != parents:
        raise ValueError("registered cohort changed since fitting")
    with gzip.open(raw, "rt") as reader:
        observed = json.load(reader)
    records = {controls._case_key(r): r for r in cohort["cases"] if r["track"] != "train"}
    layouts = {(*controls._case_key(r["record"]), r["query"]): r for r in observed["layouts"]}
    counts = Counter()
    to_replay = []
    for row in observed["rows"]:
        group = row["track"], row["kind"]
        if counts[group] < REPLAYS_PER_KIND:
            counts[group] += 1
            to_replay.append(row)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    modes = EXPANDED_MODES if "expanded_context" in parent else MODES
    contract = dict(code_commit=code, projector_config_sha256=config_hash,
                    source_sha256=coverage._digest(Path(__file__)),
                    cases=[controls._window_key(r) for r in to_replay], modes=modes)
    locked = args.out.with_suffix(".config.json")
    if args.out.exists():
        raise FileExistsError(args.out)
    coverage._write(locked, contract)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    ranker = restore_ranker(fitted["rankers"]["learned"])
    models = {name: restore_model(state, parent["dynamics_ridge"]) for name, state in fitted["dynamics"].items()}
    results, failures = [], []
    for row in to_replay:
        key = controls._case_key(row)
        try:
            results.append(replay_case(atlas_root, records[key], row, layouts[(*key, row["query"])],
                                       parent, models, ranker, fitted["fixed"]))
        except Exception:
            failures.append(dict(identity=controls._window_key(row), error=traceback.format_exc()))
    medians = {mode: {name: float(np.median([result["arms"][mode][name] for result in results]))
                      for name in ("project_s", "three_seed_rollout_and_readout_s")} for mode in modes} if results else {}
    coverage._write(args.out, dict(config_sha256=coverage._digest(locked), results=results,
                                   failures=failures, median_single_query_seconds=medians))
    print(f"restored cases={len(results)}, failures={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
