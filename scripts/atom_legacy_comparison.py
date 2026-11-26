"""Run after atom-alignment evaluation: compare archived forecasters at 16 ns."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import time

import h5py
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from prism.data import md_group
from prism.instability_data import TASKS, backbone, event_outcome, load_dataset
from prism.predictive_routing import PredictiveRouter
from scripts.analyze_atom_alignment import bootstrap_ci
from scripts.evaluate_mdcath_instability import crps, direct_predictions, forecast
from scripts.run_atom_alignment import ART, CFG, MANIFEST, REG, RESULT, ROOT, save, sha
from scripts.train_mdcath_instability import protocol
from scripts.train_projection_exploration import experiment

HORIZON = 16
FOLDS = ("unseen_protein", "replica")
ROUTER = Path("artifacts/mdcath_predictive_routing")
DIRECT = Path("artifacts/mdcath_instability")


def validate_atom_run(artifact_dir, result_dir):
    lock = artifact_dir / "frozen.json"
    evaluation = result_dir / "evaluation.json"
    scores = result_dir / "scores.csv.gz"
    if not all(p.is_file() for p in (lock, evaluation, scores)):
        raise RuntimeError("legacy comparison requires frozen.json, evaluation.json and scores.csv.gz")
    expected = json.loads(lock.read_bytes())
    if not expected or any(sha(artifact_dir / name) != digest for name, digest in expected.items()):
        raise ValueError("atom checkpoints differ from freeze")
    if json.loads(evaluation.read_bytes())["split"] != sha(MANIFEST):
        raise ValueError("evaluated atom split changed")
    if REG["config_sha"] != sha(Path("configs/atom_alignment.toml")) or CFG["horizon_ns"] != HORIZON:
        raise ValueError("atom configuration changed")


def aligned_rows(path):
    cases = {}
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            if row["method"] != "aligned" or row["fold"] not in FOLDS or int(row["task"]) > 3:
                continue
            key = (row["fold"], row["protein"], int(row["replica"]), int(row["temp"]),
                   int(row["task"]), int(row["time"]))
            seed, y = int(row["seed"]), float(row["target"])
            entry = cases.setdefault(key, {"cluster": row["cluster"], "scores": {}, "target": y})
            if entry["target"] != y or entry["cluster"] != row["cluster"] or seed in entry["scores"]:
                raise ValueError(f"inconsistent atom scoring rows: {key}")
            entry["scores"][seed] = float(row["score"])
    if not cases or any(set(e["scores"]) != set(CFG["seeds"]) for e in cases.values()):
        raise ValueError("missing aligned method seed/case")
    return cases


def verified_target(labels, origin, task, expected):
    window = labels[origin:origin + HORIZON + 1, task]
    if len(window) != HORIZON + 1 or not np.isfinite(window).all():
        raise ValueError("legacy window is ineligible")
    if task == 3:
        eligible, target = event_outcome(labels[:, task], origin, HORIZON, .25, 3)
        if not eligible:
            raise ValueError("legacy decision frame is ineligible")
    else:
        target = window[-1]
    if not np.isclose(float(target), expected, rtol=1.e-6, atol=1.e-7):
        raise ValueError(f"atom and historical target disagree ({expected}, {target})")
    return True


def paired(rows):
    """Equal weight per sequence cluster; average proteins and matched starts first."""
    proteins = defaultdict(list)
    valid = [row for row in rows if np.isfinite([row["aligned"], row["legacy"]]).all()]
    for row in valid:
        proteins[row["cluster"], row["protein"]].append([row["aligned"], row["legacy"]])
    clusters = defaultdict(list)
    for (cluster, _), values in proteins.items():
        clusters[cluster].append(np.mean(values, axis=0))
    result = {"cases": len(rows), "failed_cases": len(rows) - len(valid),
              "proteins": len(proteins), "clusters": len(clusters)}
    if not clusters:
        return {**result, "aligned": None, "legacy": None, "legacy_minus_aligned": None, "ci95": None}
    means = np.array([np.mean(v, axis=0) for _, v in sorted(clusters.items())])
    delta = means[:, 1] - means[:, 0]
    return {**result, "aligned": float(means[:, 0].mean()), "legacy": float(means[:, 1].mean()),
            "legacy_minus_aligned": float(delta.mean()),
            "ci95": bootstrap_ci(delta, 20261126) if len(delta) > 1 else None}


def load_legacy(train_hash, cfg):
    old_test, schedule, old_test_hash = experiment(predictive=True)
    if old_test["parent_sha256"] != train_hash:
        raise ValueError("historical test manifest changed")
    fit = json.loads((ROUTER / "fit.json").read_bytes())
    info = json.loads((DIRECT / "fit.json").read_bytes())
    if (fit["train_registry_sha256"] != train_hash or fit["test_registry_sha256"] != old_test_hash
            or info["registry_sha256"] != train_hash):
        raise ValueError("historical fit manifests disagree")
    models = {}
    for seed in schedule["seeds"]:
        name = f"context_{seed}"
        path = ROUTER / f"{name}.pt"
        if sha(path) != fit["arms"][name]["sha256"]:
            raise ValueError(f"historical weights changed: {path}")
        model = PredictiveRouter(cfg["groups"], cfg["slots"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[seed] = model.eval()
    file = DIRECT / "direct.joblib"
    if sha(file) != info["direct_hash"]:
        raise ValueError("historical direct baseline changed")
    baselines = {HORIZON: joblib.load(file)[HORIZON]}
    return models, baselines, fit, info


def historical_traces(fold, stop, cfg):
    rows = []
    for record in REG["folds"][fold]:
        # The atom split stores source filenames and cluster IDs without backbone arrays.
        with h5py.File(ROOT / record["file"], "r") as f:
            rows.append({**record, "backbone": backbone(md_group(f))})
    return load_dataset(ROOT, rows, CFG["temperatures"], [CFG["test_replica"]], stop, cfg["groups"])


def run_predictions(cases, models, baselines, cfg):
    raw_rows, costs = [], {}
    for fold in FOLDS:
        keys = sorted(k for k in cases if k[0] == fold)
        start = time.perf_counter()
        traces = historical_traces(fold, max(k[-1] for k in keys) + HORIZON + 1, cfg)
        by_id = {(tr.name, tr.replica, tr.temperature): tr for tr in traces}
        costs[fold + ".load_geometry"] = time.perf_counter() - start
        for task in range(4):
            subset = [k for k in keys if k[-2] == task]
            if not subset:
                continue
            items = [(by_id[k[1:4]], k[-1]) for k in subset]
            for k, (tr, t) in zip(subset, items, strict=True):
                verified_target(tr.labels, t, task, cases[k]["target"])
            outputs = {}
            for seed, model in models.items():
                start = time.perf_counter()
                predictions, _, risks = forecast(model, items, task, cfg)
                values = risks if task == 3 else predictions
                outputs["context", seed] = [sample[:, -1] for sample in values]
                costs[f"{fold}.{task}.context_{seed}"] = time.perf_counter() - start
            if task == 3:
                start = time.perf_counter()
                direct = direct_predictions(baselines, items, cfg)[HORIZON]
                for method in ("coordinate_direct", "observable_direct"):
                    outputs[method, "fixed"] = direct[method]
                costs[f"{fold}.3.directs"] = time.perf_counter() - start
            for ix, key in enumerate(subset):
                row = cases[key]
                y = row["target"]
                for (method, seed), array in outputs.items():
                    prediction = np.atleast_1d(array[ix])
                    mean_prediction = float(prediction.mean())
                    score = (mean_prediction-y)**2 if task == 3 else crps(prediction, y)
                    raw_rows.append(dict(fold=fold, protein=key[1], cluster=row["cluster"], replica=key[2],
                                         temp=key[3], task=task, time=key[-1], target=y, method=method,
                                         seed=seed, prediction=mean_prediction, legacy=score,
                                         aligned=float(np.mean(list(row["scores"].values())))))
            print(fold, TASKS[task], len(subset), flush=True)
    return raw_rows, costs


def summarize(raw):
    grouped = defaultdict(list)
    for r in raw:
        key = tuple(r[k] for k in ("fold", "protein", "cluster", "replica", "temp", "task", "time", "method"))
        grouped[key].append(r)
    by_method = defaultdict(list)
    for rows in grouped.values():
        r = {**rows[0], "legacy": float(np.mean([v["legacy"] for v in rows]))}
        for origin in ("all", "2ns"):
            if origin == "all" or r["time"] == 2:
                by_method[r["fold"], r["task"], r["method"], origin].append(r)
    return [{"fold": f, "task": t, "method": m, "starts": o, **paired(rows)}
            for (f,t,m,o), rows in sorted(by_method.items())]


def aligned_cost(folder, seeds):
    chosen = json.loads((folder/"selection.json").read_bytes())["aligned"]["chosen"]
    costs = {}
    for family in ("original","rich"):
        root = folder/"rich" if family == "rich" else folder
        costs[family] = {}
        for seed in seeds:
            fit = json.loads((root/f"aligned_{seed}.json").read_bytes())
            costs[family][seed] = {"seconds":fit["seconds"], "updates":fit["updates"]}
    return {"selected_family":chosen, "family_by_seed":costs,
            "all_aligned_candidates_seconds":sum(v["seconds"] for fits in costs.values() for v in fits.values())}


def main():
    validate_atom_run(ART, RESULT)
    cohort, cfg, _, train_hash = protocol()
    if train_hash != REG["inputs"]["mdcath_instability_cohort"]:
        raise ValueError("legacy and atom upstream splits disagree")
    train_groups = {r["cluster"] for r in cohort["train"]}
    if train_groups & {r["cluster"] for r in REG["folds"]["unseen_protein"]}:
        raise ValueError("historical-training overlap on unseen proteins")
    destination = RESULT / "legacy_comparison.json"
    try:
        models, baselines, fit, info = load_legacy(train_hash, cfg)
    except FileNotFoundError as e:
        save(destination, {"status": "missing_legacy_artifact", "filename": e.filename})
        return
    cases = aligned_rows(RESULT / "scores.csv.gz")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        raw, costs = run_predictions(cases, models, baselines, {**cfg, "horizons_ns": [HORIZON]})
    raw_file = RESULT / "legacy_scores.csv.gz"
    temporary = raw_file.with_suffix(".tmp.gz")
    with gzip.open(temporary, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    temporary.replace(raw_file)
    old_train = cohort["train"]
    atom_train = REG["folds"]["train"]
    old_domains = {r["system"] for r in old_train}
    model_provenance = {name: {"sha256": item["sha256"], "fit_seconds": item["seconds"]}
                        for name,item in fit["arms"].items() if name.startswith("context_")}
    save(destination, {
        "status": "scored", "scores_sha256": sha(raw_file), "atom_scores_sha256": sha(RESULT / "scores.csv.gz"),
        "atom_split_sha256": sha(MANIFEST), "legacy_split_sha256": train_hash,
        "metrics": {"0/1/2": "endpoint CRPS", "3": "16ns first-passage Brier"},
        "selection": "Historical context arm fixed from MDCATH_PROJECTION_EXPLORATION.md before comparison.",
        "contrast": "Historical score minus aligned score. Positive values favor aligned. Seed scores averaged before cluster pairing.",
        "interval": "10,000 cluster bootstrap draws, 95% percentile interval, equal protein and cluster weights.",
        "history": "Both see observations at t-2,t-1,t ns. Legacy uses frame-zero reference, 12 geometry groups and 6 latent slots. Its archived E1 hazard readout also conditions on initial latent position/motion, context, origin and lead. Legacy E1 direct receives geometry history or privileged DSSP history plus temperature and time.",
        "starts": CFG["eval_starts"], "registered_prior_routing_start_ns": 2, "horizon_ns": HORIZON,
        "draws": {"historical_context": cfg["draws"], "aligned": CFG["draws"]},
        "training": {"historical_domains": len(old_train), "aligned_domains": len(atom_train),
                     "overlap_domains": sum(r["system"] in old_domains for r in atom_train),
                     "historical_replicas": cfg["train_replicas"], "aligned_replicas": CFG["train_replicas"],
                     "temperatures_K": cfg["temperatures"], "frames_per_trace_cap": cfg["frames"],
                     "historical_train_traces": fit["traces"], "historical_router": model_provenance,
                     "historical_router_data_seconds": fit["load_seconds"], "historical_direct_sha256": info["direct_hash"],
                     "historical_direct_fit_seconds_all_horizons": info["direct_fit_seconds"],
                     "historical_direct_train_windows_16ns": int(baselines[HORIZON]["train_windows"]),
                     "historical_context_updates_per_seed": fit["config"]["epochs"]*fit["config"]["updates_per_epoch"],
                     "aligned_candidate_costs": aligned_cost(ART,CFG["seeds"])},
        "protocol_overlap": {fold: {"domains": len(REG["folds"][fold]),
                                    "historical_training_domains": sum(r["system"] in old_domains for r in REG["folds"][fold])}
                             for fold in FOLDS},
        "cost_seconds_cpu": costs, "comparisons": summarize(raw),
    })


if __name__ == "__main__":
    main()
