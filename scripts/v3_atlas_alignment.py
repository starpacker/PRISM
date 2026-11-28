"""Train a v3 alignment proposer from the frozen ATLAS representation archive."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np
from scipy.stats import rankdata
import torch

from prism.v2.atlas import build_structure
from prism.v2.operators import execute
from prism.v2.proposer_probes import closure_gain, task_risk
from prism.v2.region_proposer import candidate_bank
from prism.v2.taskspec import parse_task
from prism.v3.alignment import AlignmentModel, direct_ast_mapping, propose_alignment
from prism.v3.alignment_inputs import build_alignment_suite
from scripts.v2_benchmark_atlas_shared_kernel import geometry
from scripts.v2_train_region_proposer import encode_signal, responses

DEST = Path("results/v3/atlas_v3_alignment_v1")
PARENT = Path("results/benchmark/atlas_region_proposer_v1")
CANONICAL = Path("data/splits/global_canonical.json")
CONFIG = DEST / "config.json"
ARMS = ("attention", "pooled", "blind")
TRACKS = ("validation_replica", "validation_replica_3", "validation_protein")
SOURCE_FILES = tuple(Path(name) for name in (
    "scripts/v3_atlas_alignment.py", "prism/v3/alignment.py", "prism/v3/alignment_inputs.py",
    "prism/v2/operators.py", "prism/v2/region_proposer.py", "prism/v2/proposer_probes.py",
))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def case_key(case):
    return f"{case['system']}_{case['replica']}"


def archive(case):
    return PARENT / case["track"] / f"{case_key(case)}.json.gz"


def local_root():
    return Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])


def register():
    parent = read_json(PARENT / "config.json")
    manifest = dict(reversed(line.split()) for line in (PARENT / "SHA256SUMS").read_text().splitlines())
    canonical = {r["system"]: r for r in read_json(CANONICAL)["systems"] if r["dataset"] == "ATLAS"}
    train = parent["train"]
    development = parent["development"]
    training_clusters = {r["cluster"] for r in train}
    if len(train) != 120 or len(training_clusters) != 120 or len({r["xtc"] for r in train + development}) != 231:
        raise ValueError("unexpected cohort membership in the v2 parent")
    recorded = {"train": {case_key(r): r for r in train},
                "development": {case_key(r): r for r in development}}
    for case in train + development:
        meta = canonical[case["system"]]
        group = case["track"]
        split = "validation" if group == "validation_protein" else "train"
        if meta["cluster"] != case["cluster"] or meta["split"] != split:
            raise ValueError("cohort contradicts canonical grouping")
        if group == "train" and case["replica"] != 1:
            raise ValueError("non-R1 trajectory assigned to proposer training")
        if group == "validation_protein" and case["cluster"] in training_clusters:
            raise ValueError("unseen protein shares a training cluster")
        if group in TRACKS[:2] and case["replica"] == 1:
            raise ValueError("independent replica used for training")
        if group not in ("train", *TRACKS):
            raise ValueError("unsupported data track")
    config = dict(
        schema="atlas-v3-task-protein-alignment-replay-v1",
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={str(path): digest(path) for path in SOURCE_FILES},
        canonical_sha256=digest(CANONICAL), parent_sha256=digest(PARENT / "config.json"),
        archives={str(archive(case)): manifest[str(archive(case))] for case in train + development},
        cohorts={track: {key: {field: r[field] for field in ("system", "cluster", "replica", "track")}
                         for key, r in values.items()} for track, values in recorded.items()},
        model=dict(width=24, heads=4, neighbors=8), train_seed=20261128, bootstrap_seed=20261202,
        epochs=6, batch_tasks=8, learning_rate=.003, weight_decay=.01,
        arms=list(ARMS), anchors=parent["anchor_limit"], prefix_frames=parent["decision_origin"] + 1,
        retained_frames=parent["states_per_layout"], stride_ns=parent["stride_ns"],
        score_fit_origins=parent["score_fit_origins"], score_held_origins=parent["score_held_origins"],
        objective="Within-query marginal loss rank distillation from the parent representation archive",
        training_weight="Equal family; equal canonical cluster within family; equal queries per cluster/family",
        development_endpoint=parent["diagnostic"],
        limitations="Offline representation replay with trajectory-specific chronological probe fitting. "
                    "Independent free rollout, compound labels, and confirmation/test are outside this run.",
    )
    DEST.mkdir(parents=True, exist_ok=True)
    if CONFIG.exists():
        raise FileExistsError("alignment experiment registration already exists")
    write_json(CONFIG, config)


def frozen():
    cfg = read_json(CONFIG)
    if digest(PARENT / "config.json") != cfg["parent_sha256"] or digest(CANONICAL) != cfg["canonical_sha256"]:
        raise ValueError("registered archive or split changed")
    for name, expected in cfg["code_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"registered source changed: {name}")
    return cfg


def balanced_weights(labels):
    frequencies = Counter(labels)
    clusters = Counter(family for _, family in frequencies)
    return np.asarray([1 / (len(clusters) * clusters[family] * frequencies[(group, family)])
                       for group, family in labels])


def counterfactual_indices(keys, index):
    family, semantics, observable = keys[index]
    other = next((i for i, (group, _, _) in enumerate(keys) if group != family), None)
    region = next((i for i, (group, condition, support) in enumerate(keys)
                   if group == family and condition == semantics and support != observable), None)
    return other, region


def scores_key(query, task):
    return query["family"], (task.prediction, task.condition, task.budget, task.protocol), task.observable


def load_case(case, cfg):
    then = perf_counter()
    path = archive(case)
    compressed = path.read_bytes()
    if sha256(compressed).hexdigest() != cfg["archives"][str(path)]:
        raise ValueError(f"changed candidate-score archive: {path}")
    pack = json.loads(gzip.decompress(compressed))
    if pack["config_sha256"] != cfg["parent_sha256"] or any(
            pack[k] != case[k] for k in ("system", "cluster", "replica", "track")):
        raise ValueError("archived labels have an unexpected lineage")
    root = local_root()
    rep, stride = geometry(root, case)
    observed = build_structure(rep, np.arange(cfg["prefix_frames"]) * stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(rep.topology)).xyz.astype(np.float64))
    candidates = candidate_bank(reference, limit=cfg["anchors"])
    for i, (option, registered) in enumerate(zip(candidates, pack["candidates"], strict=True)):
        named = [(str(reference.chain_id[k]), int(reference.residue_index[k]), str(reference.atom_name[k]))
                 for k in option.atoms]
        exact = sha256(execute(option.node, observed).tobytes()).hexdigest()
        if (i, option.name, option.node.op, named, exact) != (
                registered["id"], registered["name"], registered["operator"],
                list(map(tuple, registered["atoms"])), registered["physical_prefix_sha256"]):
            raise ValueError(f"candidate identity or legal prefix changed: {case_key(case)} candidate {i}")
    tasks = [parse_task(row["task"]) for row in pack["tasks"]]
    if any(task.hash != row["task_sha256"] for task, row in zip(tasks, pack["tasks"], strict=True)):
        raise ValueError("registered scalar task fingerprint changed")
    batches = build_alignment_suite(tasks, reference, observed, candidates,
                                   neighbors=cfg["model"]["neighbors"], retained_frames=cfg["retained_frames"])
    if any(not inputs.eligible.all() for inputs in batches):
        raise ValueError("archived carrier bank differs from the active budget")
    return case, pack, batches, rep, stride, perf_counter() - then


def create_model(cfg, mode):
    return AlignmentModel(cfg["model"]["width"], cfg["model"]["heads"], mode=mode)


def fit(workers):
    cfg = frozen()
    start = perf_counter()
    if (DEST / "fit.json").exists():
        raise FileExistsError("registered fit is already frozen")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(lambda c: load_case(c, cfg), read_json(PARENT / "config.json")["train"]))
    train = [(case["cluster"], row, inputs) for case, pack, batches, *_ in cases
             for row, inputs in zip(pack["tasks"], batches, strict=True)]
    labels = [(cluster, row["family"]) for cluster, row, _ in train]
    weight = balanced_weights(labels) * len(train)
    targets = [torch.from_numpy(((rankdata(-np.asarray(row["loss"])) - 1) / (len(row["loss"]) - 1))
                                .astype(np.float32)) for _, row, _ in train]
    traces, timing, checkpoints = {}, {}, {}
    for mode in cfg["arms"]:
        began = perf_counter()
        torch.manual_seed(cfg["train_seed"])
        rng = np.random.default_rng(cfg["train_seed"])
        model = create_model(cfg, mode)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        traces[mode] = []
        for epoch in range(cfg["epochs"]):
            running = 0.
            shuffled = rng.permutation(len(train))
            for first in range(0, len(shuffled), cfg["batch_tasks"]):
                items = shuffled[first:first + cfg["batch_tasks"]]
                loss = []
                for i in items:
                    prediction = model(train[i][2])
                    desired = torch.softmax(6 * targets[i], dim=0)
                    loss.append(-weight[i] * (desired * torch.log_softmax(prediction, dim=0)).sum())
                risk = torch.stack(loss).mean()
                if not torch.isfinite(risk):
                    raise ValueError(f"nonfinite optimization loss in mode {mode}")
                opt.zero_grad(set_to_none=True)
                risk.backward()
                opt.step()
                running += float(risk.detach()) * len(items)
            traces[mode].append(running / len(train))
            print(mode, epoch + 1, traces[mode][-1], flush=True)
        path = DEST / f"{mode}.pt"
        torch.save(model.state_dict(), path)
        checkpoints[mode] = digest(path)
        timing[mode] = perf_counter() - began
    write_json(DEST / "fit.json", dict(
        config_sha256=digest(CONFIG), checkpoints=checkpoints, task_rows=len(train),
        families=dict(Counter(f for _, f in labels)), worker_seconds=sum(row[-1] for row in cases),
        epoch_training_loss=traces, fit_seconds=timing, total_seconds=perf_counter() - start,
        device="CPU", torch_threads=torch.get_num_threads(), workers=workers,
    ))


def score_direct(case, pack, batches, rep, stride, cfg):
    """Measure direct executable AST after all decisions, using the same offline probe."""
    start = perf_counter()
    origins = np.arange(pack["measured_frames"])
    data = build_structure(rep, origins * stride)
    fit, held = (np.arange(*cfg[k]) for k in ("score_fit_origins", "score_held_origins"))
    bank = batches[0].candidates
    context = [bank[int(i)].node for i in pack["probe_context"]]
    context_signals = [encode_signal(execute(node, data), node.op) for node in context]
    out = []
    for row, inputs in zip(pack["tasks"], batches, strict=True):
        task = inputs.task
        direct = direct_ast_mapping(inputs)
        node = direct.mapping.variables[0].node
        value = direct.mapping.project(data)[:, 0]
        train_rows, y_train = responses(row["family"], task, value, fit)
        held_rows, y_held = responses(row["family"], task, value, held)
        if (train_rows.tolist() != row["fit_origins"] or held_rows.tolist() != row["score_origins"]
                or sha256(y_held.tobytes()).hexdigest() != row["outcome_hash"]):
            raise ValueError(f"direct AST readout does not reproduce the frozen score windows: {case_key(case)}")
        signal = encode_signal(value, node.op)
        encoded = np.zeros((1 + len(context), len(origins), 2))
        encoded[0, :, :signal.shape[1]] = signal
        keep = []
        for i, (peer, z) in enumerate(zip(context, context_signals, strict=True), start=1):
            encoded[i, :, :z.shape[1]] = z
            if peer != node:
                keep.append(i)
        closure = closure_gain(encoded, [signal.shape[1], *(z.shape[1] for z in context_signals)],
                               fit, held, keep)[0]
        reconstruction, future = task_risk(signal[None], signal, train_rows, held_rows, y_train, y_held,
                                           event=task.prediction.type != "path")
        out.append(dict(
            geometry=float(reconstruction[0]), future=float(future[0]), closure=float(closure),
            loss=float(future[0] + .25 * reconstruction[0] + .05 * np.clip(closure, 0., 5.)),
            binding_sha256=direct.binding_sha256,
        ))
    return out, perf_counter() - start


def evaluate(workers):
    cfg = frozen()
    fit = read_json(DEST / "fit.json")
    if fit["config_sha256"] != digest(CONFIG):
        raise ValueError("alignment checkpoint does not belong to the frozen experiment")
    models = {}
    for mode in cfg["arms"]:
        path = DEST / f"{mode}.pt"
        if digest(path) != fit["checkpoints"][mode]:
            raise ValueError(f"frozen model changed: {mode}")
        models[mode] = create_model(cfg, mode)
        models[mode].load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[mode].eval()
    rows, costs = [], []
    cases = read_json(PARENT / "config.json")["development"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case, pack, batches, rep, stride, prepare_secs in pool.map(lambda c: load_case(c, cfg), cases):
            if not batches:
                costs.append(dict(case=case_key(case), track=case["track"], skipped=pack["skipped"]))
                continue
            now = perf_counter()
            choices = [{mode: propose_alignment(model, inputs)[0] for mode, model in models.items()}
                       for inputs in batches]
            inference_seconds = perf_counter() - now
            direct, scoring_seconds = score_direct(case, pack, batches, rep, stride, cfg)
            keys = tuple(scores_key(row, inputs.task) for row, inputs in zip(pack["tasks"], batches, strict=True))
            for i, (source, identity, ast) in enumerate(zip(pack["tasks"], choices, direct, strict=True)):
                other, same = counterfactual_indices(keys, i)
                if other is not None:
                    identity["wrong_family"] = choices[other]["attention"]
                if same is not None:
                    identity["wrong_region"] = choices[same]["attention"]
                loss = {mode: {k: source[k][pick.candidate_index] for k in ("geometry", "future", "closure", "loss")}
                        for mode, pick in identity.items()}
                loss["direct_ast"] = ast
                loss["oracle_bank"] = {k: source[k][int(np.argmin(source["loss"]))]
                                       for k in ("geometry", "future", "closure", "loss")}
                rows.append(dict(
                    case=case_key(case), track=case["track"], cluster=case["cluster"], family=source["family"],
                    task_sha256=source["task_sha256"], fit_origins=source["fit_origins"],
                    score_origins=source["score_origins"], outcome_hash=source["outcome_hash"],
                    scores=loss, selected={mode: dict(index=pick.candidate_index, mapping_sha256=pick.mapping.hash,
                                                      binding_sha256=pick.binding_sha256, atoms=pick.operand_atoms,
                                                      score=pick.score) for mode, pick in identity.items()},
                ))
            timing = dict(case=case_key(case), track=case["track"], prepare_seconds=prepare_secs,
                          inference_seconds=inference_seconds, offline_direct_scoring_seconds=scoring_seconds,
                          skipped=pack["skipped"])
            costs.append(timing)
            print(case["track"], case_key(case), len(batches), round(scoring_seconds, 2), flush=True)
    raw = DEST / "development.raw.json.gz"
    raw.write_bytes(gzip.compress(json.dumps(dict(rows=rows, costs=costs), allow_nan=False).encode(), mtime=0))
    summary = summarize(rows, cfg["bootstrap_seed"])
    write_json(DEST / "development.summary.json", dict(tracks=summary, raw_sha256=digest(raw),
        fit_sha256=digest(DEST / "fit.json"), observed_history_ns=(cfg["prefix_frames"] - 1) * cfg["stride_ns"],
        retained_history_ns=(cfg["retained_frames"] - 1) * cfg["stride_ns"],
        development_overlap="R2/R3 reuse canonical training protein groups and use independent trajectories. "
                            "Unseen-protein track excludes training clusters.",
        worker_seconds={k: sum(row.get(k, 0.) for row in costs) for k in (
            "prepare_seconds", "inference_seconds", "offline_direct_scoring_seconds")},
        device="CPU", torch_threads=torch.get_num_threads(), evaluation_workers=workers,
        phase_02_go=False, independent_free_rollout="NOT_RUN", confirmation_test="NOT_RUN"))


def summarize(rows, seed):
    out = {}
    rng = np.random.default_rng(seed)
    for track in TRACKS:
        track_rows = [row for row in rows if row["track"] == track]
        out[track] = {}
        for family in sorted({row["family"] for row in track_rows}):
            group = [row for row in track_rows if row["family"] == family]
            contrasts = {}
            for control in ("pooled", "blind", "direct_ast", "wrong_family", "wrong_region", "oracle_bank"):
                paired = defaultdict(list)
                switches = []
                for row in group:
                    if control not in row["scores"]:
                        continue
                    a, b = (row["scores"][mode] for mode in ("attention", control))
                    paired[row["cluster"]].append([a["loss"], b["loss"], a["future"], b["future"]])
                    if control in row["selected"]:
                        switches.append(row["selected"]["attention"]["index"] != row["selected"][control]["index"])
                if not paired:
                    continue
                values = np.asarray([np.mean(paired[c], axis=0) for c in sorted(paired)])
                pairs = len(values)
                draws = rng.integers(0, pairs, size=(5000, pairs))
                loss_delta = values[:, 0] - values[:, 1]
                future_delta = values[:, 2] - values[:, 3]
                contrasts[control] = dict(
                    cluster_count=pairs, query_count=sum(map(len, paired.values())),
                    hard_action_change_rate=float(np.mean(switches)) if switches else None,
                    loss_attention=float(values[:, 0].mean()), loss_control=float(values[:, 1].mean()),
                    loss_delta=float(loss_delta.mean()),
                    loss_ci95=np.quantile(loss_delta[draws].mean(1), [.025, .975]).tolist(),
                    future_risk_delta=float(future_delta.mean()),
                    future_risk_ci95=np.quantile(future_delta[draws].mean(1), [.025, .975]).tolist(),
                )
            out[track][family] = contrasts
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "fit", "evaluate"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "register":
        register()
    elif args.stage == "fit":
        fit(args.workers)
    else:
        evaluate(args.workers)


if __name__ == "__main__":
    main()
