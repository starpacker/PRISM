"""Zero-refit ATLAS alignment and free physical rollout on the native FastFolding T01 cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np
import torch

from prism.v2.benchmark_scores import _mean_crps
from prism.v2.fastfolding_audit import _pdb_atom_keys
from prism.v2.fastfolding_clock_link import read_linked_frame
from prism.v2.operators import Structure, execute
from prism.v2.query_projector import _operand_supports
from prism.v2.region_proposer import candidate_bank
from prism.v2.relational_dynamics import KINDS, generate_paths, load_model
from prism.v2.taskspec import parse_task
from prism.v3.alignment import direct_ast_mapping, propose_alignment
from prism.v3.alignment_inputs import build_alignment_suite
from scripts import v2_benchmark_fastfolding_transfer as previous
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_transfer_neural_fastfolding as clock_adapter
from scripts import v3_atlas_alignment as aligned
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_fastfolding_clock_link import _sidecar_name
from scripts.v2_train_open_relational_projector import writez

OUT = Path("results/v3/fastfolding_v3_alignment_transfer_v1")
CONFIG = OUT / "config.json"
FORECASTS = OUT / "paths.npz"
SEAL = OUT / "forecast_seal.json"
ROSTER = OUT / "forecast_roster.json.gz"
SCORES = OUT / "scores.json.gz"
SUMMARY = OUT / "summary.json"
DYNAMICS = Path("results/benchmark/atlas_relational_dynamics_v1")
BASELINE = Path("results/benchmark/fastfolding_t01_atlas_volatility_v1.raw.json.gz")
VERIFIED_BASELINE = clock_adapter.DEST / "config.json"
NATIVE_INDEX = previous.FOLDING.with_suffix(".json")
ALIGNMENT_FIT = aligned.DEST / "fit.json"
SCALAR_ARMS = ("direct_h3", "direct_h4")
ALIGNMENT_ARMS = ("attention", "pooled", "blind")
DYNAMIC_ARMS = (*SCALAR_ARMS, *ALIGNMENT_ARMS)
OLD_ARMS = ("var11", "prefix_volatility_20261212", "prefix_volatility_20261213",
            "rolling_volatility_20261212", "rolling_volatility_20261213")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return coverage._digest(Path(path))


def held_history(observed, internal_slots):
    """Hold each preceding observation on the 100 ps internal half-step."""
    values = np.asarray(observed)
    if values.ndim != 2 or values.shape[-1] != 11 or not np.isfinite(values).all():
        raise ValueError("exactly eleven native observations are required")
    if type(internal_slots) is not int or not 1 <= internal_slots <= 21:
        raise ValueError("invalid internal storage slots")
    fine = np.repeat(values, 2, axis=-1)[..., :21]
    return fine[..., -internal_slots:]


def native_leads(generated):
    values = np.asarray(generated)
    if values.ndim < 3 or values.shape[-2] != 160 or values.shape[-1] < 1:
        raise ValueError("the path needs 160 internal steps through 16 ns")
    result = values[..., 1::2, 0]
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("the generated T01 path must contain positive distances")
    return result


def eligible_auxiliaries(reference, observables, bank):
    """Remove direct-distance copies and operators absent from the shared kernel."""

    def physical_distance(node):
        groups = tuple(_operand_supports(node, reference))
        if node.op == "distance" or (node.op == "soft_contact" and all(len(group) == 1 for group in groups)):
            return frozenset(frozenset(group) for group in groups)
        return None

    excluded = {physical_distance(node) for node in observables}
    return tuple(c for c in bank if c.node.op in KINDS and physical_distance(c.node) not in excluded)


def temperature(run):
    observed = {int(k) for alias in run["clock_aliases"] for k in re.findall(r"_(\d+)K_", alias)}
    if len(observed) != 1:
        raise ValueError("could not resolve unique temperature from frozen run metadata")
    return observed.pop()


def register():
    _, native_config, native, width, horizon, stride, parents = previous.load_protocol()
    align_config = aligned.frozen()
    state = read(ALIGNMENT_FIT)
    if digest(aligned.CONFIG) != state["config_sha256"]:
        raise ValueError("unsealed ATLAS alignment state")
    train = read(aligned.PARENT / "config.json")["train"]
    alignment_roster = {f"{r['system']}_{r['replica']}": r for r in train}
    if set(align_config["cohorts"]["train"]) != set(alignment_roster) or len(alignment_roster) != 120:
        raise ValueError("alignment weights differ from the 120-cluster registration")
    if any(r["replica"] != 1 or r["track"] != "train" for r in train):
        raise ValueError("non-R1 sources in the alignment training roster")
    dynamics = read(DYNAMICS / "config.json")
    fields = ("system", "cluster", "replica", "seq_hash", "pdb_sha256")
    identities = lambda source: {tuple(row[k] for k in fields) for row in source}
    if (len(dynamics["cases"]) != 30 or not identities(dynamics["cases"]) <= identities(train)
            or dynamics["stride_ns"] * 2 != stride):
        raise ValueError("dynamics trainer sources or clock do not match the locked comparison")
    local = tomllib.loads(Path("configs/local.toml").read_text())
    screened, report = previous.screen_training(train, Path(local["paths"]["atlas"]), native_config["runs"],
                                               local["groups"])
    if len(screened) != 120 or report["hits_tsv"] or report["exact_substring_or_pdb_matches"]:
        raise ValueError("at least one frozen transfer source overlaps a source protein")
    windows = [r for r in native["windows"] if not r["failures"]]
    if len(windows) != 42 or len({r["protein_group"] for r in windows}) != 3:
        raise ValueError("certified FastFolding development denominator changed")
    kernel_states = [DYNAMICS / f"seed_{seed}.json" for seed in dynamics["train_seeds"]]
    if any(read(p)["config_sha256"] != digest(DYNAMICS / "config.json") for p in kernel_states):
        raise ValueError("shared dynamics state differs from its frozen registration")
    source_files = (
        Path(__file__), Path(previous.__file__), Path(clock_adapter.__file__), Path(aligned.__file__),
        Path("prism/v2/fastfolding_clock_link.py"), Path("prism/v2/fastfolding_audit.py"),
        Path("prism/v2/relational_dynamics.py"), Path("prism/v2/benchmark_scores.py"),
        DYNAMICS / "config.json", *kernel_states, aligned.CONFIG, ALIGNMENT_FIT, VERIFIED_BASELINE,
        *(aligned.DEST / f"{arm}.pt" for arm in ALIGNMENT_ARMS),
    )
    recorded = dict(parents, **{str(p): digest(p) for p in source_files})
    if any(recorded[str(aligned.DEST / f"{arm}.pt")] != state["checkpoints"][arm] for arm in ALIGNMENT_ARMS):
        raise ValueError("zero-refit ATLAS alignment checkpoint fingerprint changed")
    coverage._write(CONFIG, dict(
        schema="fastfolding-v3-alignment-transfer-v1",
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files=recorded, selector_sources=[{k: row[k] for k in fields} for row in train],
        dynamics_sources=[{k: row[k] for k in fields} for row in dynamics["cases"]],
        sequence_screen=report, protocol=native["config"], permitted_prefix=native["prefix"],
        gated_truth=native["truth"],
        archived_scores=dict(path=str(BASELINE), sha256=read(VERIFIED_BASELINE)["files"][str(BASELINE)]),
        registered_windows=windows, declared_windows=len(native["windows"]),
        native_history_frames=width, native_horizon_frames=horizon, native_stride_ns=stride,
        internal_stride_ns=dynamics["stride_ns"], native_observation_ns=native_config["observation_ns"],
        native_horizon_ns=native_config["forecast_ns"], draws=32, bootstrap_seed=261201,
        models=list(map(str, kernel_states)), innovation_seeds=list(previous.controls.SEEDS), auxiliary_salt=7323,
        transfer_status="Development, four source runs nested in three protein groups. No target fit, tuning or calibration.",
        native_readout="Advance 160 x 0.1 ns internal free steps; read generated target at steps 2,4,...,160 for original native T01 time-mean empirical CRPS in nm.",
        input="Eleven real native 0.2 ns prefix frames read with clock sidecars. Zero-order hold on the internal 0.1 ns grid while initializing retained scalar histories only.",
        architecture="Fixed direct T01 target plus one non-equivalent auxiliary from shared whole-chain bank using frozen singleton attention, pooled or blind rankers. Auxiliary selection is zero-refit use of a singleton ranker.",
        storage="Target H3 + auxiliary H1 uses four internal slots with two unique native target timestamps and one unique native auxiliary timestamp. Independent direct controls use H3 and equal-cost H4 (three distinct native target samples for H4).",
        innovations="Three original native innovation seeds paired one-to-one with all three frozen ATLAS relational kernel checkpoints. Common target innovations across arms via the existing 0.2->0.1 bridging transform. Auxiliary innovations use a separate salt.",
        temperature_by_run={r["run_directory_name"]: temperature(r) for r in native_config["runs"]},
        primary="Mean native time-mean empirical CRPS across the three draw batches, then instances within source, sources within protein, proteins equally. Report per-protein paired differences; no inference from treating windows as independent.",
        archived_control_storage="An additional native-clock ATLAS VAR11 and both frozen volatility seeds use all eleven observed target samples. They are separately labeled as longer retained target history.",
        confirmation_test="NOT_RUN",
    ))


def registered():
    cfg = read(CONFIG)
    if any(digest(path) != expected for path, expected in cfg["files"].items()):
        raise ValueError("a frozen implementation or model file changed")
    return cfg


def load_reference(run):
    path = Path(run["raw_reference_pdb"]["path"])
    data = path.read_bytes()
    if sha256(data).hexdigest() != run["raw_reference_pdb"]["sha256"]:
        raise ValueError("frozen FastFolding reference PDB changed")
    keys = _pdb_atom_keys(data)
    xyz = np.array([[float(line[j:j+8]) for j in (30, 38, 46)] for line in data.splitlines()
                    if line.startswith(b"ATOM  ")]) / 10.
    chain = [key[0][:1].decode("ascii") for key in keys]
    residue = [int(key[0][1:5]) for key in keys]
    atom = [key[2].decode("ascii") for key in keys]
    name = [key[1].decode("ascii") for key in keys]
    element = [key[4].decode("ascii") for key in keys]
    mass = [md.element.get_by_symbol(name).mass for name in element]
    authors = {(ch, rs, at): key[0][1:].decode("ascii").strip()
               for ch, rs, at, key in zip(chain, residue, atom, keys, strict=True)}
    if len(authors) != len(keys):
        raise ValueError("PDB author addresses collide after compact binding")
    reference = Structure(xyz[None], np.asarray(mass), np.asarray(residue), np.asarray(name),
                          np.asarray(atom), np.asarray(chain), np.asarray(element))
    return reference, data, authors


def raw_prefix(window, cfg, run, reference, pdb):
    first = window["first_frame"]
    if window["origin_frame"] - first + 1 != cfg["native_history_frames"]:
        raise ValueError("FastFolding legal prefix has unexpected size")
    root = Path(run["raw_directory"])
    positions, keys = [], []
    check = sha256()
    for frame in range(first, window["origin_frame"] + 1):
        coords = root / "complex" / f"{root.name}_frame{frame}.pdb"
        blob = coords.read_bytes()
        name = _sidecar_name(frame, run)
        route = next((alias for alias in run["clock_aliases"]
                      if (Path(run["clock_directory"]) / alias / name).is_file()), None)
        if route is None:
            raise ValueError("missing clock sidecar for permitted FastFolding prefix")
        clock = (Path(run["clock_directory"]) / route / name).read_bytes()
        xyz, _ = read_linked_frame(blob, pdb, clock, name, raw_index=frame,
                                   index_offset=run["index_offset"], step_ps=run["step_ps"],
                                   first_time_ps=run["first_time_ps"],
                                   tolerance_angstrom=run["max_ca_pair_distance_error_angstrom"])
        check.update(f"{frame}:{route}/{name}\0".encode())
        check.update(sha256(blob).digest() + sha256(clock).digest())
        keys.append(f"{route}/{name}")
        positions.append(xyz / 10.)
    return replace(reference, xyz_nm=np.stack(positions)), check.hexdigest(), keys


def make_tasks(reference, authors, templates, cfg, run):
    carbon = np.flatnonzero(reference.atom_name == "CA")
    nodes = []
    for template in templates:
        endpoints = []
        for pos, saved in zip(template["ca_order_indices"], template["endpoints"], strict=True):
            i = carbon[pos]
            chain, residue = str(reference.chain_id[i]), int(reference.residue_index[i])
            if (chain, authors[chain, residue, "CA"], "CA") != (saved["chain"], saved["author_residue"], saved["atom"]):
                raise ValueError("native target endpoints changed")
            endpoints.append(dict(op="center", select=dict(chains=[chain], residues=[residue], names=["CA"])))
        nodes.append(parse_task(dict(
            id=f"FastFolding/T01/{template['target']}",
            observable=dict(op="distance", a=endpoints[0], b=endpoints[1], quantize=-1),
            prediction=dict(type="path", unit="nm", horizon_ns=cfg["native_horizon_ns"]),
            protocol=dict(stride_ns=cfg["native_stride_ns"], observed_history_ns=cfg["native_observation_ns"]),
            condition=dict(temperature_K=cfg["temperature_by_run"][run["run_directory_name"]]),
        )))
    return tuple(nodes)


def capture_choices(window, old, native, cfg, models, anchor_limit):
    began = perf_counter()
    run_name = window["run_directory_name"]
    run = native | next(r for r in native["runs"] if r["run_directory_name"] == run_name)
    reference, pdb, authors = load_reference(run)
    observed, prefix_hash, sidecars = raw_prefix(window, cfg, run, reference, pdb)
    tasks = make_tasks(reference, authors, old["tasks"], cfg, run)
    candidates = eligible_auxiliaries(reference, [task.observable for task in tasks],
                                     candidate_bank(reference, limit=anchor_limit))
    inputs = build_alignment_suite(tasks, reference, observed, candidates, retained_frames=2)
    observed_native = np.asarray(old["observed_nm"])
    cases = []
    for target, data in enumerate(inputs):
        matched = direct_ast_mapping(data)
        values = execute(data.task.observable, observed)
        if not np.allclose(values, observed_native[:, target], atol=1e-14, rtol=0):
            raise ValueError("native T01 observation no longer matches the registered prefix")
        named = lambda match: [[[c, authors[c, r, a], a] for c, r, a in group] for group in match.operand_atoms]
        decisions = {}
        stats = {}
        for mode, model in models.items():
            t = perf_counter()
            choice, = propose_alignment(model, data)
            stats[mode] = perf_counter() - t
            node = choice.mapping.variables[0].node
            decisions[mode] = dict(
                operator=node.op, unit=node.unit, candidate_index=choice.candidate_index, score=choice.score,
                program=candidates[choice.candidate_index].name, mapping_sha256=choice.mapping.hash,
                program_repr=repr(node), binding_sha256=choice.binding_sha256, atoms=named(choice),
                current=float(execute(node, observed)[-1]), static=float(execute(node, reference)[0]),
            )
        cases.append(dict(
            case_id=window["case_id"], source=run_name, group=window["protein_group"], target=target,
            task_sha256=data.task.hash, direct_atoms=named(matched), direct_binding=matched.binding_sha256,
            native_prefix_nm=values.tolist(), target_reference_nm=float(execute(data.task.observable, reference)[0]),
            input_prefix_sha256=prefix_hash, projection_prefix_sha256=data.protein.prefix_sha256,
            input_history_frames=[window["first_frame"], window["origin_frame"]], clock_sidecars=sidecars,
            observation_coordinate_scalars=observed.xyz_nm.size, proposals=decisions,
            bank_size=len(candidates), inference_seconds=stats,
        ))
    if cases[0]["proposals"]["blind"]["mapping_sha256"] != cases[1]["proposals"]["blind"]["mapping_sha256"]:
        raise ValueError("task-blind selection changed on the identical FastFolding prefix and candidate bank")
    return cases, perf_counter() - began


def native_rollout(cfg, rows):
    keys = [(row["case_id"], row["target"]) for row in rows]
    series = np.asarray([row["native_prefix_nm"] for row in rows])
    anchor = np.asarray([row["target_reference_nm"] for row in rows])
    choices = {arm: np.empty((len(rows), len(cfg["models"]), cfg["draws"], cfg["native_horizon_frames"]),
                             dtype=np.float32) for arm in DYNAMIC_ARMS}
    timings = defaultdict(float)
    for i, (model_path, seed) in enumerate(zip(cfg["models"], cfg["innovation_seeds"], strict=True)):
        kernel = load_model(model_path)
        target_noise = clock_adapter.fine_innovations(keys, seed)
        aux_noise = clock_adapter.fine_innovations(keys, seed + cfg["auxiliary_salt"])
        target_h3 = held_history(series, 3)
        for j, arm in enumerate(SCALAR_ARMS, start=3):
            start = perf_counter()
            paths = generate_paths(kernel, ("distance",), (held_history(series, j),), (anchor,), innovations=target_noise)
            choices[arm][:, i] = native_leads(paths)
            timings[arm] += perf_counter() - start
        for arm in ALIGNMENT_ARMS:
            start = perf_counter()
            by_type = defaultdict(list)
            parts = [row["proposals"][arm] for row in rows]
            for j, part in enumerate(parts):
                by_type[part["operator"]].append(j)
            for kind, batch in by_type.items():
                local = [parts[j] for j in batch]
                aux = np.array([r["current"] for r in local])[:, None]
                ref = np.array([r["static"] for r in local])
                noises = np.concatenate((target_noise[batch], aux_noise[batch]), axis=-1)
                paths = generate_paths(kernel, ("distance", kind), (target_h3[batch], aux),
                                       (anchor[batch], ref), innovations=noises)
                choices[arm][batch, i] = native_leads(paths)
            timings[arm] += perf_counter() - start
    return choices, dict(timings)


def forecast():
    began = perf_counter()
    cfg = registered()
    if any(p.exists() for p in (FORECASTS, SEAL, ROSTER)):
        raise FileExistsError(SEAL)
    record = cfg["permitted_prefix"]
    if digest(record["path"]) != record["sha256"]:
        raise ValueError("archived legal prefix changed")
    prefix = read(record["path"])
    past = {row["case_id"]: row for row in prefix["rows"]}
    if (prefix["unit"] != "nm" or prefix["relative_times_ps"] != list(range(-2000, 1, 200))
            or prefix["config"] != cfg["protocol"] or set(past) != {r["case_id"] for r in cfg["registered_windows"]}):
        raise ValueError("different permitted observation roster")
    native = read(cfg["protocol"]["path"])
    settings = aligned.frozen()
    models = {}
    for arm in ALIGNMENT_ARMS:
        model = aligned.create_model(settings, arm)
        model.load_state_dict(torch.load(aligned.DEST / f"{arm}.pt", map_location="cpu", weights_only=True))
        models[arm] = model.eval()
    rows, elapsed = [], []
    for window in cfg["registered_windows"]:
        comparisons, seconds = capture_choices(window, past[window["case_id"]], native, cfg, models, settings["anchors"])
        rows.extend(comparisons)
        elapsed.append(seconds)
    estimates, roll_seconds = native_rollout(cfg, rows)
    np.savez_compressed(FORECASTS, **estimates)
    writez(ROSTER, dict(rows=rows, prepare_and_select_seconds=sum(elapsed), rollout_seconds=roll_seconds,
                        wall_seconds=perf_counter() - began, paths_storage="np.float32 in native nm"))
    coverage._write(SEAL, dict(config_sha256=digest(CONFIG), forecasts_sha256=digest(FORECASTS),
                              roster_sha256=digest(ROSTER)))
    print("sealed", len(rows), "native FastFolding task paths", flush=True)


def score():
    start = perf_counter()
    cfg = registered()
    if SCORES.exists() or SUMMARY.exists():
        raise FileExistsError(SUMMARY)
    forecast_seal = read(SEAL)
    expected = dict(config_sha256=digest(CONFIG), forecasts_sha256=digest(FORECASTS), roster_sha256=digest(ROSTER))
    if forecast_seal != expected:
        raise ValueError("independent scoring requires unchanged sealed forecasts")
    history = read_gzip(ROSTER)
    truth = cfg["gated_truth"]
    archived = cfg["archived_scores"]
    if digest(truth["path"]) != truth["sha256"] or digest(archived["path"]) != archived["sha256"]:
        raise ValueError("the independent reference or previously scored controls changed")
    document = read(truth["path"])
    if (document["unit"] != "nm" or document["relative_times_ps"] != list(range(200, 16001, 200))
            or document["config"] != cfg["protocol"]):
        raise ValueError("native T01 evaluator clock or units changed")
    truth = {row["case_id"]: np.asarray(row["future_nm"]) for row in document["rows"]}
    old = {(row["case_id"], row["target"]): row for row in read_gzip(Path(archived["path"]))}
    rows = history["rows"]
    if set(old) != {(r["case_id"], r["target"]) for r in rows} or set(truth) != {r["case_id"] for r in rows}:
        raise ValueError("native T01 source denominators changed")
    evaluated = []
    with np.load(FORECASTS, allow_pickle=False) as paths:
        for i, row in enumerate(rows):
            future = truth[row["case_id"]][:, row["target"]]
            control = old[row["case_id"], row["target"]]
            if control["source"] != row["source"] or control["group"] != row["group"]:
                raise ValueError("archived scores came from a different cohort")
            persistence = _mean_crps(np.full((1, len(future)), row["native_prefix_nm"][-1]), future)
            if not np.isclose(persistence, control["scores_nm"]["persistence"][0], atol=1e-12, rtol=0):
                raise ValueError("native persistence replay differs from registered evaluator")
            accuracy = {arm: [_mean_crps(samples, future) for samples in paths[arm][i]] for arm in DYNAMIC_ARMS}
            accuracy.update({arm: control["scores_nm"][arm] for arm in OLD_ARMS})
            accuracy["persistence"] = [persistence]
            identity = {k: row[k] for k in ("case_id", "target", "source", "group")}
            evaluated.append(dict(identity, scores_nm=accuracy))
    results = previous.summarize(evaluated)
    gaps = {arm: {group: values["attention"] - values[arm] for group, values in results["per_protein"].items()}
            for arm in ("pooled", "blind", *SCALAR_ARMS, *OLD_ARMS, "persistence")}
    diagnostics = {
        mode: dict(operator=dict(Counter(r["proposals"][mode]["operator"] for r in rows)),
                   distinct_mappings=len({r["proposals"][mode]["mapping_sha256"] for r in rows}),
                   against_attention_different=sum(r["proposals"][mode]["mapping_sha256"] !=
                                                   r["proposals"]["attention"]["mapping_sha256"] for r in rows))
        for mode in ALIGNMENT_ARMS
    }
    correct = {r["case_id"]: r["proposals"]["attention"]["mapping_sha256"] for r in rows if r["target"] == 0}
    switched = {r["case_id"]: r["proposals"]["attention"]["mapping_sha256"] for r in rows if r["target"] == 1}
    writez(SCORES, dict(rows=evaluated, seal_sha256=digest(SEAL)))
    coverage._write(SUMMARY, dict(
        results, registered_windows=len(truth), task_instances=len(evaluated),
        source_runs=len({r["source"] for r in rows}), protein_groups=len({r["group"] for r in rows}),
        attention_minus_control_per_protein_nm=gaps, selected_layouts=diagnostics,
        correct_query_switched_auxiliary=sum(correct[key] != switched[key] for key in correct),
        scores_sha256=digest(SCORES), forecast_seal_sha256=digest(SEAL),
        score_wall_seconds=perf_counter() - start,
        rollout_seconds=history["rollout_seconds"], forecast_wall_seconds=history["wall_seconds"],
        transfer_inference="Development evidence on three protein groups; no independent replica claim or confirmatory test.",
    ))
    print("scored", len(evaluated), results["equal_protein_mean"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "forecast", "score"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    globals()[args.stage]()


if __name__ == "__main__":
    main()
