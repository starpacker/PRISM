"""Fit single-frame PRISM controls, then score them with MDGen on identical Atom14 paths."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass, replace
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
from prism.v2 import dynamics
from prism.v2.benchmark_scores import _mean_crps
from prism.v2.context_projector import candidate_indices, context_features, encode_context, measure_context, propose_context
from prism.v2.operators import Structure, execute
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_register_mdgen_atlas_anchors import atom14_table
from scripts.v2_replay_atlas_context import restore_ranker


ROOT = coverage.ROOT
CONFIG = ROOT / "configs/mdgen_atlas_native_comparison_v2.toml"
INPUT = ROOT / "results/benchmark"
ANCHORS = INPUT / "mdgen_atlas_multitask_anchors_v1"
DIGEST = coverage._digest
WRITE = coverage._write
GROUPS = ("T02", "T04", "T11")


@dataclass(frozen=True)
class Atom14Layout:
    n_residues: int
    source: np.ndarray
    slots: np.ndarray
    metadata: dict

    @classmethod
    def bind(cls, topology, table):
        atoms, slots = [], []
        for residue in topology.residues:
            names = {atom.name: atom for atom in residue.atoms}
            ordered = table[residue.name]
            if len(names) != residue.n_atoms or len(ordered) != 14:
                raise ValueError("ambiguous Atom14 source identity")
            for slot, name in enumerate(ordered):
                if name:
                    atoms.append(names[name])
                    slots.append(residue.index * 14 + slot)
        fields = dict(mass=[a.element.mass for a in atoms], element=[a.element.symbol for a in atoms],
                      residue_index=[a.residue.index for a in atoms], residue_name=[a.residue.name for a in atoms],
                      chain_id=[a.residue.chain.chain_id for a in atoms], atom_name=[a.name for a in atoms])
        return cls(topology.n_residues, np.array([a.index for a in atoms]), np.array(slots),
                   {name: np.asarray(value) for name, value in fields.items()})

    def from_source(self, xyz):
        return Structure(np.asarray(xyz[:, self.source, :], dtype=float), **self.metadata)

    def from_atom14(self, xyz):
        if xyz.ndim != 4 or xyz.shape[1:] != (self.n_residues, 14, 3):
            raise ValueError("native Atom14 sample and static source topology differ")
        return Structure(np.asarray(xyz.reshape(len(xyz), -1, 3)[:, self.slots], dtype=float), **self.metadata)


def future_indices(origin, registry_dt, forecast_dt, source_dt, steps):
    multiples = np.array([registry_dt / source_dt, forecast_dt / source_dt])
    strides = np.rint(multiples).astype(int)
    if np.any(strides < 1) or not np.allclose(multiples, strides, rtol=0, atol=1e-8):
        raise ValueError("requested origin or native forecast cannot bind to the source grid")
    return origin * strides[0] + np.arange(1, steps + 1) * strides[1]


def path_scores(family, paths, truth):
    paths, truth = np.asarray(paths), np.asarray(truth)
    if (family not in GROUPS or paths.ndim != 2 or paths.shape[1:] != truth.shape or paths.shape[0] != 2
            or not np.isfinite(paths).all() or not np.isfinite(truth).all()):
        raise ValueError("paired scoring requires both finite draws and the exact reference leads")
    metric = coverage.circular_energy if family == "T02" else _mean_crps
    return dict(ensemble=float(metric(paths, truth)), draw0=float(metric(paths[:1], truth)))


def read_json(path):
    return json.loads(path.read_bytes())


def inputs():
    cfg = tomllib.loads(CONFIG.read_text())
    if cfg["ranker_checkpoint"] not in cfg["parents"]:
        raise ValueError("comparison must pin its trained static ranker")
    for name, digest in cfg["parents"].items():
        if DIGEST(ROOT / name) != digest:
            raise ValueError(f"frozen native comparator input changed: {name}")
    cohort = read_json(controls.FROZEN_CONFIG)
    cases = read_json(INPUT / "atlas_multitask_protocol_v1.config.json")
    registration = read_json(INPUT / "atlas_multitask_protocol_v1.coverage.json")
    anchors = read_json(ANCHORS.with_suffix(".summary.json"))["results"]
    anchor_config = read_json(ANCHORS.with_suffix(".config.json"))
    table, constants_hash = atom14_table(Path("/liuyutian/Aevum/third_party/mdgen"))
    if constants_hash != anchor_config["rc_sha256"] or registration["failures"]:
        raise ValueError("upstream Atom14 grammar or registered origins changed")
    training = [r for r in cohort["cases"] if r["track"] == "train"]
    indexed = {(r["system"], r["replica"]): r for r in cohort["cases"] if r["track"] == "validation_protein"}
    schedules = {(r["record"]["system"], r["record"]["replica"]): {w["origin"]:w["tasks"] for w in r["risk"] if w["tasks"]}
                 for r in registration["rows"] if r["record"]["track"] == "validation_protein"}
    evaluation = [(indexed[a["system"], a["replica"]], a, schedules[a["system"], a["replica"]]) for a in anchors]
    if ({c["cluster"] for c in training} != set(cases["training_cluster_folds"])
            or len(training) != len(cases["training_cluster_folds"]) or any(c["replica"] != 1 for c in training)
            or {c["cluster"] for c in training} & {c["cluster"] for c, _, _ in evaluation}
            or any(set(a["origins"]) != set(schedule) for _, a, schedule in evaluation)):
        raise ValueError("canonical split or frozen origin set mismatch")
    root = Path(tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    return cfg, training, evaluation, table, root


def verified_layout(root, case, table):
    pdb = root / case["pdb"]
    if DIGEST(pdb) != case["pdb_sha256"] or coverage._tag(root / case["xtc"]) != case["xtc_stat"]:
        raise ValueError(f"changed ATLAS source: {case['system']}")
    return Atom14Layout.bind(data.atlas_topology(pdb), table)


def checked_replica(root, case):
    replica = data.inspect_atlas(root / case["pdb"], case["replica"])
    if sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"] or replica.path != root / case["xtc"]:
        raise ValueError("sequence or registered trajectory identity mismatch")
    return replica


def queries(case, cfg):
    entries = [(q["task"]["id"], q["family"], q["kind"], q["task"]["observable"]) for q in case["queries"]]
    entries.append(("atlas-t11-expanded-dev/0", "T11", "gyration", {"op":"gyration"}))
    for original, family, kind, node in entries:
        task = parse_task(dict(id=f"{original}/atom14_path", observable=node, condition={"temperature_K": 300},
            protocol=dict(stride_ns=cfg["dt_ns"], observed_history_ns=0),
            prediction=dict(type="path", horizon_ns=cfg["steps"] * cfg["dt_ns"], unit="rad" if family == "T02" else "nm"),
            budget=dict(max_dim=2, max_program_nodes=32)))
        group = kind if family == "T02" else task.observable.op
        yield original, family, group, task


def typed_bank(task, reference):
    bound = project_query(task, reference)
    all_candidates = propose_context(reference, bound, expanded=True)
    candidates = tuple(all_candidates[i] for i in candidate_indices(all_candidates, "typed")
                       if bound.mapping.n_nodes + all_candidates[i].node.n_nodes <= task.budget.max_program_nodes)
    if not candidates:
        raise ValueError("single-frame query has no admitted context program")
    return bound, candidates


def scale_for(family, structure):
    return np.count_nonzero(structure.atom_name == "CA") ** (1 / 3) if family == "T11" else 1.0


def fit(cfg, cases, table, root):
    pairs = defaultdict(list)
    costs = []
    for case in cases:
        if case["track"] != "train":
            raise ValueError("fit accepts only the frozen training split")
        tick = time.perf_counter()
        layout = verified_layout(root, case, table)
        replica = checked_replica(root, case)
        hop = future_indices(0, cfg["dt_ns"], cfg["dt_ns"], replica.dt_ns, 1)[0]
        grid = np.arange(0, replica.n_frames, hop)
        series = layout.from_source(data.read_sample(replica, grid).xyz_nm)
        reference = replace(series, xyz_nm=series.xyz_nm[:1])
        seen = set()
        for _, family, group, task in queries(case, cfg):
            if task.observable in seen:
                continue
            seen.add(task.observable)
            bound, candidates = typed_bank(task, reference)
            target = controls.encode(family, execute(task.observable, series) / scale_for(family, series))
            context = encode_context(measure_context(series, candidates), candidates)
            pairs[group + "/target"].append(target)
            for i, candidate in enumerate(candidates):
                pairs[group + "/" + candidate.node.op].append(np.column_stack((target, context[:, i])))
        if coverage._tag(replica.path) != case["xtc_stat"]:
            raise ValueError("training trajectory changed during extraction")
        costs.append(dict(system=case["system"], cluster=case["cluster"], frames=len(grid), distinct_observables=len(seen),
                          elapsed_s=time.perf_counter()-tick))
    states = {}
    for label, series in sorted(pairs.items()):
        x = np.concatenate([s[:-1] for s in series])[:, None]
        y = np.concatenate([s[1:] for s in series])[:, None]
        model = dynamics.TokenDynamics.fit(x, y, ridge=cfg["ridge"])
        states[label] = dict(windows=len(x), history=model.history, ridge=model.ridge,
                             **{name:getattr(model,name).tolist() for name in ("mean", "scale", "coef", "noise")})
    return dict(models=states, training=costs)


def restore(state):
    return {name:dynamics.TokenDynamics(history=row["history"], ridge=row["ridge"],
              **{field:np.asarray(row[field]) for field in ("mean", "scale", "coef", "noise")})
            for name,row in state["models"].items()}


def draw_seed(cfg, system, origin, draw):
    text = f"{cfg['seed_prefix']}|{system}|{origin}|{draw}"
    return int.from_bytes(sha256(text.encode()).digest()[:4], "little")


def forecast_one(cfg, models, ranker, anchor, task, family, group, seeds):
    if anchor.n_frames != 1:
        raise ValueError("native comparison permits one observed frame")
    tick = time.perf_counter()
    bound, candidates = typed_bank(task, anchor)
    context = measure_context(anchor, candidates)
    static, _ = context_features(task, anchor, bound, candidates, bound.values, context, semantic=True)
    selected = int(ranker.choose(static, allow_stop=False))
    key = "span_first_last" if family == "T11" else "spatial"
    fixed = next((i for i,c in enumerate(candidates) if c.name == key), 0)
    initial = controls.encode(family, bound.values[:, 0] / scale_for(family, anchor))
    z = encode_context(context, candidates)
    d = initial.shape[-1]
    noise = np.stack([np.random.default_rng(seed).normal(size=(cfg["steps"], d+1)) for seed in seeds])[None]
    forecasts = dict(persistence=np.full((len(seeds), cfg["steps"]), bound.values.item()).tolist())
    chosen = {}
    costs = dict(projection_and_noise_s=time.perf_counter()-tick)
    for arm, index in (("target_only", None), ("fixed_auxiliary", fixed), ("static_projector", selected)):
        tick = time.perf_counter()
        route, observed = "target", initial
        if index is not None:
            candidate = candidates[index]
            route = candidate.node.op
            observed = np.column_stack((initial, z[:, index]))
            chosen[arm] = dict(name=candidate.name, operator=route, atom14_compact_indices=list(candidate.atoms))
        paths = dynamics.generate_batch(models[group + "/" + route], observed[None], noise[..., :observed.shape[-1]])
        forecasts[arm] = (controls.decode(family, paths[0, ..., :d]) * scale_for(family, anchor)).tolist()
        costs[arm + "_rollout_s"] = time.perf_counter()-tick
    return dict(forecasts=forecasts, choices=chosen, costs_s=costs, target_atom_count=len(bound.atom_indices),
                target_binding_sha256=bound.binding_hash, anchor_value=bound.values.item(), task_sha256=task.hash)


def forecast(cfg, models, evaluation, table, root):
    ranker = restore_ranker(read_json(ROOT / cfg["ranker_checkpoint"])["rankers"]["static"])
    rows = []
    with np.load(ANCHORS.with_suffix(".anchors.npz"), allow_pickle=False) as packed:
        for case, entry, schedule in evaluation:
            system = case["system"]
            layout = verified_layout(root, case, table)
            values = packed[system]
            if len(layout.slots) != entry["mapped_heavy_atoms"] or sha256(values.tobytes()).hexdigest() != entry["anchor_sha256"]:
                raise ValueError("single-frame anchor or slot count differs from registration")
            tasks = {original:(family, group, task) for original, family, group, task in queries(case, cfg)}
            for index, origin in enumerate(entry["origins"]):
                anchor = layout.from_atom14(values[index:index + 1].astype(float)/10)
                seeds = [draw_seed(cfg, system, origin, draw) for draw in cfg["draws"]]
                for family in GROUPS:
                    tick = time.perf_counter()
                    query = schedule[origin][family]
                    actual, group, task = tasks[query]
                    if actual != family:
                        raise ValueError("scheduled task family mismatch")
                    prediction = forecast_one(cfg, models, ranker, anchor, task, family, group, seeds)
                    rows.append(dict(system=system, origin=origin, query=query, family=family, seeds=seeds,
                                     **prediction, elapsed_s=time.perf_counter()-tick))
    return rows


def load_native(cfg, evaluation):
    directory = ROOT / cfg["native_root"]
    summary = read_json(directory / "summary.json")
    native_cfg = read_json(directory / "config.json")
    if summary["config_sha256"] != DIGEST(directory / "config.json"):
        raise ValueError("MDGen summary and registered generation differ")
    keyed = {(row["system"], row["origin"], row["draw"]):row for row in summary["rows"]}
    expected = {(case["system"], origin, draw) for case, entry, _ in evaluation
                for origin in entry["origins"] for draw in cfg["draws"]}
    if set(keyed) != expected or len(keyed) != len(summary["rows"]):
        raise ValueError("MDGen needs exactly both independent paths per registered origin")
    arrays = {}
    for (system, origin, draw), row in keyed.items():
        path = ROOT / row["path"]
        seed = draw_seed(cfg, system, origin, draw)
        if path.parent != directory or DIGEST(path) != row["sha256"] or row["seed"] != seed:
            raise ValueError("MDGen path, seed or hash differs from the signed result")
        with np.load(path, allow_pickle=False) as source:
            if (int(source["seed"].item()) != seed or source["time_ns"].shape != (cfg["steps"]+1,)
                    or not np.allclose(source["time_ns"], np.arange(cfg["steps"]+1)*cfg["dt_ns"], rtol=0, atol=1e-6)):
                raise ValueError("native trajectory clock or noise seed mismatch")
            coordinates = source["atom14_nm"]
            if len(coordinates) != cfg["steps"]+1 or not np.isfinite(coordinates).all():
                raise ValueError("invalid native coordinates")
            arrays[system, origin, draw] = coordinates
    return arrays, dict(summary_sha256=DIGEST(directory / "summary.json"), config_sha256=summary["config_sha256"],
                        total_inference_s=summary["total_inference_seconds"], paths=len(keyed),
                        peak_allocated_bytes=summary["max_peak_allocated_bytes"],
                        generation_schema=native_cfg.get("schema"))


def compare_native_dihedrals(task, structure, measured):
    # MDTraj evaluates the same four named physical atoms independently.
    first = replace(structure, xyz_nm=structure.xyz_nm[:1])
    operands = project_query(task, first).operand_atom_indices
    if len(operands) != 4 or any(len(atoms) != 1 for atoms in operands):
        raise ValueError("native torsion requires four unambiguous atom identities")
    indices = [[atoms[0] for atoms in operands]]
    native = md.compute_dihedrals(md.Trajectory(structure.xyz_nm, topology=None), indices, periodic=False)[:, 0]
    difference = np.angle(np.exp(1j * (measured - native)))
    max_error = float(np.max(np.abs(difference)))
    if max_error > 2e-5:
        raise ValueError(f"independent MDTraj/native signed torsion disagreement: {max_error}")
    return max_error


def common_readouts(cfg, evaluation, table, root, predicted, native):
    by_key = {(r["system"], r["origin"], r["family"]):r for r in predicted}
    if len(by_key) != len(predicted):
        raise ValueError("duplicate PRISM task forecast")
    rows = []
    for case, entry, schedule in evaluation:
        system = case["system"]
        layout = verified_layout(root, case, table)
        replica = checked_replica(root, case)
        tasks = {name:t for name, _, _, t in queries(case, cfg)}
        for origin in entry["origins"]:
            frame_ids = future_indices(origin, .1, cfg["dt_ns"], replica.dt_ns, cfg["steps"])
            truth = layout.from_source(data.read_sample(replica, frame_ids).xyz_nm)
            generated = [layout.from_atom14(native[system, origin, draw]) for draw in cfg["draws"]]
            for family in GROUPS:
                predicted_row = by_key.pop((system, origin, family))
                name = schedule[origin][family]
                task = tasks[name]
                if (predicted_row["query"] != name or predicted_row["task_sha256"] != task.hash
                        or predicted_row["seeds"] != [draw_seed(cfg,system,origin,draw) for draw in cfg["draws"]]):
                    raise ValueError("forecast and reference task or seed disagree")
                timed_paths = np.stack([execute(task.observable, path) for path in generated])
                future = execute(task.observable, truth)
                reference_errors = []
                if family == "T02":
                    reference_errors.append(compare_native_dihedrals(task, truth, future))
                    reference_errors.extend(compare_native_dihedrals(task, path, values)
                                            for path, values in zip(generated, timed_paths, strict=True))
                forecasts = predicted_row["forecasts"] | dict(mdgen=timed_paths[:,1:].tolist())
                if set(forecasts) != set(cfg["controls"]):
                    raise ValueError("unpaired forecast arms")
                scores = {arm:path_scores(family, paths, future) for arm, paths in forecasts.items()}
                rows.append(dict(system=system, cluster=case["cluster"], origin=origin, family=family,
                                 query=name, source_future_frames=frame_ids.tolist(), truth=future.tolist(),
                                 independent_dihedral_max_abs_rad=reference_errors,
                                 mdgen_path=timed_paths[:,1:].tolist(), mdgen_reconstructed_t0=timed_paths[:,0].tolist(),
                                 scores=scores))
        if coverage._tag(replica.path) != case["xtc_stat"]:
            raise ValueError("source changed while scoring reference frames")
    if by_key:
        raise ValueError("unused predictions")
    return rows


def aggregate(rows, cfg):
    result = {}
    for family in GROUPS:
        systems = sorted({r["system"] for r in rows if r["family"]==family})
        if len(systems) != 2:
            raise ValueError("comparison requires both registered proteins")
        per_system = {}
        for system in systems:
            group = [r for r in rows if (r["family"], r["system"]) == (family, system)]
            per_system[system] = {score:{arm:float(np.mean([r["scores"][arm][score] for r in group]))
                                  for arm in cfg["controls"]} for score in ("ensemble", "draw0")}
        macro = {score:{arm:float(np.mean([per_system[s][score][arm] for s in systems])) for arm in cfg["controls"]}
                 for score in ("ensemble","draw0")}
        result[family] = dict(macro=macro, per_protein=per_system)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict","score","verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    output = dest / {"predict":"forecast.json","score":"summary.json","verify":"replay.json"}[args.stage]
    if output.exists():
        raise FileExistsError(output)
    cfg, training, evaluation, table, root = inputs()
    start = time.perf_counter()
    try:
        if args.stage == "predict":
            state = fit(cfg, training, table, root)
            state["fit_s"] = time.perf_counter()-start
            state.update(config_sha256=DIGEST(CONFIG), code_sha256=DIGEST(Path(__file__)),
                         code_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip())
            WRITE(dest / "fit.json", state)
        state = read_json(dest / "fit.json")
        if state["config_sha256"] != DIGEST(CONFIG) or state["code_sha256"] != DIGEST(Path(__file__)):
            raise ValueError("different comparator code or configuration")
        if args.stage == "predict":
            rows = forecast(cfg, restore(state), evaluation, table, root)
            WRITE(output, dict(fit_sha256=DIGEST(dest / "fit.json"), rows=rows, failures=[]))
        else:
            record = read_json(dest / "forecast.json")
            if record["failures"] or record["fit_sha256"] != DIGEST(dest / "fit.json"):
                raise ValueError("invalid saved PRISM forecasts")
            if args.stage == "score":
                native, sources = load_native(cfg, evaluation)
                rows = common_readouts(cfg, evaluation, table, root, record["rows"], native)
                WRITE(dest / "raw.json", dict(rows=rows, mdgen=sources, forecast_sha256=DIGEST(dest / "forecast.json")))
                timings = {name:sum(r["costs_s"][name] for r in record["rows"]) for name in record["rows"][0]["costs_s"]}
                torsion_errors = [error for row in rows for error in row["independent_dihedral_max_abs_rad"]]
                WRITE(output, dict(scores=aggregate(rows,cfg), windows=len(rows), fit_s=state["fit_s"], timings_s=timings,
                                   independent_mdtraj_max_abs_rad=max(torsion_errors),
                                   mdgen=sources, raw_sha256=DIGEST(dest / "raw.json"), failures=[]))
            else:
                saved = read_json(dest / "raw.json")
                summary = read_json(dest / "summary.json")
                new_predictions = forecast(cfg, restore(state), evaluation, table, root)
                for replayed, archived in zip(new_predictions, record["rows"], strict=True):
                    if any(replayed[k] != archived[k] for k in replayed if k not in {"elapsed_s", "costs_s"}):
                        raise ValueError("PRISM single-frame replay differs")
                native, sources = load_native(cfg, evaluation)
                replay = common_readouts(cfg, evaluation, table, root, new_predictions, native)
                if (replay != saved["rows"] or sources != saved["mdgen"] or summary["raw_sha256"] != DIGEST(dest / "raw.json")
                        or saved["forecast_sha256"] != DIGEST(dest / "forecast.json") or aggregate(replay,cfg)!=summary["scores"]):
                    raise ValueError("score or independent physical readout replay differs")
                WRITE(output, dict(summary_sha256=DIGEST(dest / "summary.json"), task_windows=len(replay),
                                   exact_paired_scores=len(replay)*len(cfg["controls"])*2,
                                   elapsed_s=time.perf_counter()-start, failures=[]))
    except Exception:
        WRITE(dest / f"{args.stage}.failure.{time.time_ns()}.json", dict(error=traceback.format_exc(),
              elapsed_s=time.perf_counter()-start, config_sha256=DIGEST(CONFIG)))
        raise
    print(args.stage, output, DIGEST(output), flush=True)


if __name__ == "__main__":
    main()
