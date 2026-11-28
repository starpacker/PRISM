"""Freeze, extract and learn whole-chain first-action proposals on five ATLAS tasks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.context_projector import GainRanker
from prism.v2.labels import circular_initial_core, label_future
from prism.v2.operators import execute
from prism.v2.proposer_probes import closure_gain, task_risk
from prism.v2.region_proposer import RegionProposer, candidate_bank, query_features
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rotamer
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts.v2_replay_benchmark import task_for
from scripts.v2_replay_t03_taskspec import dsl as rotamer_dsl
from scripts.v2_train_open_relational_projector import writez
from scripts.v2_benchmark_atlas_second_add import read_gzip

DEST = Path("results/benchmark/atlas_region_proposer_v1")
SCALING = Path("results/benchmark/atlas_cluster_scaling_v1/config.json")
PROTOCOLS = Path("results/benchmark/replay_v1.config.json")
R3 = Path("results/benchmark/projector_atlas_r3_v1.config.json")
CANONICAL = Path("data/splits/global_canonical.json")
FAMILIES = ("T01", "T02", "T03", "T04", "T11")
CONFIG = DEST / "config.json"
ARMS = ("learned", "static", "task_blind")
SIZES = (30, 60, 120)


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return coverage._digest(path)


def freeze():
    panel = read(SCALING)
    train = panel["cases"]
    dev = [c for c in read(controls.FROZEN_CONFIG)["cases"] if c["track"] != "train"]
    dev += read(R3)["cases"]
    canonical = {r["system"]: r for r in read(CANONICAL)["systems"] if r["dataset"] == "ATLAS"}
    train_clusters = {c["cluster"] for c in train}
    for c in train + dev:
        actual = canonical[c["system"]]
        expected = "validation" if c["track"] == "validation_protein" else "train"
        if actual["split"] != expected or actual["cluster"] != c["cluster"]:
            raise ValueError("candidate source violates canonical split")
        if c["track"] == "validation_protein" and c["cluster"] in train_clusters:
            raise ValueError("unseen protein overlaps training clusters")
        if c["track"] not in ("train", "validation_protein") and c["replica"] == 1:
            raise ValueError("replica validation reused an R1 trajectory")
    if len(train_clusters) != 120 or len({c["xtc"] for c in train + dev}) != len(train + dev):
        raise ValueError("unexpected split denominator or trajectory overlap")
    sources = [SCALING, PROTOCOLS, controls.FROZEN_CONFIG, R3, CANONICAL, Path(__file__),
               Path("prism/v2/region_proposer.py"), Path("prism/v2/proposer_probes.py"),
               Path("scripts/v2_benchmark_atlas_rotamer.py"), Path("scripts/v2_replay_t03_taskspec.py")]
    config = dict(schema="prism-atlas-region-proposer-v1", freeze_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), sources={str(p): file_hash(p) for p in sources},
        train=train, development=dev, levels=panel["levels"], families=list(FAMILIES), anchor_limit=16,
        decision_origin=20, score_fit_origins=[80, 426, 5], score_held_origins=[570, 946, 5],
        actual_hold_ns=.2, states_per_layout=3, stride_ns=.1, horizon_ns=5, bootstrap_seed=20261128,
        weighting="equal-task-family, then independent canonical cluster, task and candidate",
        scope="Shared single-coordinate region proposals. Each candidate uses three physical samples. "
              "Offline per-source probes assess representation and closure. Independent forecast models do not fit on these development tracks.",
        diagnostic="task risk + .25 * geometry reconstruction + .05 * clip(closure NLL gain,0,5); "
                   "original native horizon, event rules and risk eligibility. Continuous diagnostics use normalized squared error. "
                   "Event risk uses Brier on full identifiable onset CDF except T04 terminal event. "
                   "Probe outcomes are quarantined from deployment; original benchmark evaluation remains separate.",
        probes="Fit frames 80:425 and measure 570:945 with disjoint windows. Closure compares each "
               "candidate's three retained values with and without present values of up to eight other legal coordinates.")
    coverage._write(CONFIG, config)


def protocols():
    items = read(PROTOCOLS)["protocols"]
    return items["atlas-t01-p2"], items["atlas-t11-expanded-dev"]


def task_list(root, case, n_residues, specs):
    distance_protocol, global_protocol = specs
    n_residues = int(n_residues)
    for i in range(2):
        yield "T01", task_for(distance_protocol, i, n_residues, 300)
    for query in case["queries"]:
        yield query["family"], parse_task(query["task"])
    for query in rotamer.native_queries(root, case):
        yield "T03", parse_task(rotamer_dsl(query))
    yield "T11", task_for(global_protocol, 0, n_residues, 300)


def encode_signal(x, kind):
    return np.stack((np.sin(x), np.cos(x)), axis=-1) if kind == "torsion" else np.asarray(x)[..., None]


def responses(family, task, values, origins):
    pred = task.prediction
    if pred.type == "path":
        y = encode_signal(values[origins[:, None] + np.arange(1, task.horizon_frames + 1)], task.observable.op)
        return origins, y.reshape(len(origins), -1)

    if family == "T04":
        rows = coverage.contact_windows(values, origins, task)
        return np.array([r["start"] for r in rows], dtype=int), np.array(
            [[r["event_lead"] is not None] for r in rows], dtype=float).reshape(-1, 1)
    if family == "T11":
        origins = origins[values[origins] <= pred.threshold]
    if family == "T03":
        origins = np.array([i for i in origins if circular_initial_core(
            task, values[i + 1 - task.protocol.history_frames:i + 1]) is not None], dtype=int)
    leads = np.arange(1, task.horizon_frames - task.dwell_frames + 2)
    onset = [label_future(task, values, int(o)).event_frame for o in origins]
    events = np.array([task.horizon_frames + 1 if value is None else value - origin
                       for origin, value in zip(origins, onset, strict=True)])
    return origins, (leads[None] >= events[:, None]).astype(float)


def extract(job):
    root, case, cfg = job
    key = f"{case['system']}_{case['replica']}"
    output = DEST / case["track"] / (key + ".json.gz")
    if output.is_file():
        existing = read_gzip(output)
        if existing["config_sha256"] != cfg["sha256"]:
            raise ValueError("cached measurement belongs to a different experiment")
        return case["track"], key, len(existing["tasks"])
    began = perf_counter()
    rep, stride = kernel.geometry(root, case)
    trajectory = atlas.build_structure(rep, np.arange(0, rep.n_frames, stride))
    if trajectory.n_frames < 996:
        raise ValueError(f"{key} lacks complete frozen time blocks")
    ref = replace(trajectory, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    origin = cfg["decision_origin"]
    observed = replace(trajectory, xyz_nm=trajectory.xyz_nm[:origin + 1])
    candidates = candidate_bank(ref, limit=cfg["anchor_limit"])
    programs = [c.node for c in candidates]
    positions = [c.atoms for c in candidates]
    values = np.stack([execute(node, trajectory) for node in programs])
    dimensions = [2 if node.op == "torsion" else 1 for node in programs]
    encoded = np.zeros((*values.shape, 2))
    for i, node in enumerate(programs):
        encoded[i, :, :dimensions[i]] = encode_signal(values[i], node.op)
    train, held = (np.arange(*cfg[k]) for k in ("score_fit_origins", "score_held_origins"))
    context = np.rint(np.linspace(0, len(programs) - 1, min(8, len(programs)))).astype(int)
    closure = closure_gain(encoded, dimensions, train, held, context)
    task_rows, skipped = [], []
    n_residues = np.count_nonzero(ref.atom_name == "CA")
    for family, task in task_list(root, case, n_residues, protocols()):
        target = execute(task.observable, trajectory)
        train_rows, y_train = responses(family, task, target, train)
        held_rows, y_held = responses(family, task, target, held)
        if min(len(train_rows), len(held_rows)) < 8:
            skipped.append(dict(family=family, id=task.id, fit=len(train_rows), held=len(held_rows)))
            continue
        reconstructed, future = task_risk(encoded, encode_signal(target, task.observable.op),
            train_rows, held_rows, y_train, y_held, event=task.prediction.type != "path")
        probe_loss = future + .25 * reconstructed + .05 * np.clip(closure, 0., 5.)
        arms = dict(learned={}, static={"static_only": True}, task_blind={"task_blind": True})
        features = {name: query_features(task, ref, observed, candidates, values=values[:, :origin + 1], **opts)
                    .astype("float32").tolist() for name, opts in arms.items()}
        task_rows.append(dict(family=family, task=task.raw, task_sha256=task.hash, fit_origins=train_rows.tolist(),
                              score_origins=held_rows.tolist(), outcome_hash=sha256(y_held.tobytes()).hexdigest(),
                              features=features, geometry=reconstructed.tolist(), future=future.tolist(),
                              closure=closure.tolist(), loss=probe_loss.tolist()))
    if coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("trajectory changed during extraction")
    pack = dict(system=case["system"], cluster=case["cluster"], replica=case["replica"], track=case["track"],
                config_sha256=cfg["sha256"], measured_frames=trajectory.n_frames, candidates=[
        dict(id=i, name=c.name, operator=c.node.op,
             atoms=[[str(ref.chain_id[k]), int(ref.residue_index[k]), str(ref.atom_name[k])] for k in positions[i]],
             physical_prefix_sha256=sha256(values[i, :origin+1].tobytes()).hexdigest())
        for i, c in enumerate(candidates)], tasks=task_rows, skipped=skipped,
        probe_context=context.tolist(), seconds=perf_counter() - began)
    output.parent.mkdir(exist_ok=True)
    writez(output, pack)
    return case["track"], key, len(task_rows)


def frozen():
    cfg = read(CONFIG)
    if any(file_hash(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("registered experiment source changed")
    return dict(cfg, sha256=file_hash(CONFIG))


def collect(partition, workers):
    cfg = frozen()
    if partition == "development" and not (DEST / "fit.json").is_file():
        raise ValueError("freeze the learned checkpoint before measuring independent development trajectories")
    cases = cfg[partition]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for role, key, count in pool.map(extract, ((deploy.source_root(), case, cfg) for case in cases)):
            print(role, key, count, flush=True)


def state(model, cfg, arm):
    return dict(anchor_limit=cfg["anchor_limit"], static_only=arm == "static", task_blind=arm == "task_blind",
                ranker={k: (getattr(model, k).tolist() if k != "intercept" else model.intercept)
                        for k in ("coef", "scale", "mean", "intercept")})


def packs(cases, config):
    for c in cases:
        path = DEST / c["track"] / f"{c['system']}_{c['replica']}.json.gz"
        row = read_gzip(path)
        if row["config_sha256"] != config["sha256"]:
            raise ValueError("measurements failed source fingerprint validation")
        yield row


def fit():
    begin = perf_counter()
    cfg = frozen()
    fitted, counts = {}, {}
    all_data = list(packs(cfg["train"], cfg))
    for size in SIZES:
        training = [p for p in all_data if p["cluster"] in cfg["levels"][str(size)]]
        entries = [(p["cluster"], r) for p in training for r in p["tasks"]]
        same = Counter((c, r["family"]) for c, r in entries)
        groups = Counter(f for c, f in same)
        obs = [len(t["loss"]) for c, t in entries]
        weight = np.concatenate([np.full(n, 1 / (n * same[c, t["family"]] * groups[t["family"]]))
                                 for (c, t), n in zip(entries, obs, strict=True)])
        # Match the statistical problem to ranking within a query. Uniform shifts never alter its optimal candidate.
        gains = np.concatenate([np.mean(t["loss"]) - np.asarray(t["loss"]) for _, t in entries])
        counts[str(size)] = dict(sources=len(training), tasks=len(entries), candidates=sum(obs),
                                 families=dict(Counter(t["family"] for _, t in entries)))
        fitted[str(size)] = {}
        for arm in ARMS:
            features = np.concatenate([np.asarray(t["features"][arm], dtype="float32") for _, t in entries])
            model = GainRanker.fit(features, gains, weight, ridge=.02)
            fitted[str(size)][arm] = state(model, cfg, arm)
    coverage._write(DEST / "fit.json", dict(models=fitted, counts=counts, config_sha256=cfg["sha256"],
        training_worker_seconds=sum(c["seconds"] for c in all_data), fit_seconds=perf_counter() - begin))
    print(counts, flush=True)


def evaluate():
    cfg = frozen()
    fit = read(DEST / "fit.json")
    if fit["config_sha256"] != cfg["sha256"]:
        raise ValueError("a different checkpoint was substituted after development admission")
    predictions = []
    for pack in packs(cfg["development"], cfg):
        rows = pack["tasks"]
        models = {f"{n}_{arm}": RegionProposer.from_state(fit["models"][str(n)][arm]).ranker
                  for n in SIZES for arm in ARMS}
        choices = [{key: int(model.predict(np.asarray(row["features"][key.split("_", 1)[1]], dtype="float32")).argmax())
                    for key, model in models.items()} for row in rows]
        for i, task in enumerate(rows):
            candidate = dict(choices[i])
            swapped = next((j for j in range(i + 1, i + len(rows))
                            if rows[j % len(rows)]["family"] != task["family"]), None)
            if swapped is not None:
                candidate["wrong_task"] = choices[swapped % len(rows)]["120_learned"]
            x = np.asarray(task["features"]["static"])
            candidate.update(nearest=int(x[:, 5].argmin()), retrospective_oracle=int(np.argmin(task["loss"])))
            evaluated = {name: {field: task[field][a] for field in ("geometry", "future", "closure", "loss")}
                         for name, a in candidate.items()}
            predictions.append(dict(cluster=pack["cluster"], system=pack["system"], track=pack["track"],
                                    replica=pack["replica"], family=task["family"], task_sha256=task["task_sha256"],
                                    choices={name: pack["candidates"][a] for name, a in candidate.items()}, scores=evaluated))
    writez(DEST / "development_scores.json.gz", predictions)
    result = {}
    for track in sorted({r["track"] for r in predictions}):
        result[track] = {}
        for family in FAMILIES:
            rows = [r for r in predictions if r["track"] == track and r["family"] == family and "wrong_task" in r["scores"]]
            if not rows:
                continue
            by_cluster = defaultdict(list)
            for row in rows:
                by_cluster[row["cluster"]].append(row)
            methods = ("120_learned", "30_learned", "60_learned", "120_static", "120_task_blind", "wrong_task", "nearest",
                       "retrospective_oracle")
            data = {name: {field: np.array([np.mean([r["scores"][name][field] for r in group])
                                           for group in by_cluster.values()])
                           for field in ("geometry", "future", "closure", "loss")} for name in methods}
            indices = np.random.default_rng(cfg["bootstrap_seed"]).integers(
                len(by_cluster), size=(5000, len(by_cluster)))
            comparison = {}
            for other in methods[1:]:
                delta = data["120_learned"]["loss"] - data[other]["loss"]
                comparison[other] = dict(delta=float(delta.mean()),
                    ci95=np.quantile(delta[indices].mean(axis=1), [0.025, .975]).tolist())
            result[track][family] = dict(tasks=len(rows), clusters=len(by_cluster),
                means={name: {field: float(v.mean()) for field, v in fields.items()} for name, fields in data.items()},
                loss_delta_vs=comparison)
    coverage._write(DEST / "summary.json", dict(rows=len(predictions), tracks=result,
        fit_sha256=file_hash(DEST / "fit.json"), score_sha256=file_hash(DEST / "development_scores.json.gz")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train_measure", "fit", "development_measure", "evaluate"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    try:
        if args.stage.endswith("_measure"):
            return collect("train" if args.stage == "train_measure" else "development", args.workers)
        {"freeze": freeze, "fit": fit, "evaluate": evaluate}[args.stage]()
    except Exception:
        dest = DEST / (args.stage + ".failure.json")
        if not dest.exists():
            coverage._write(dest, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
