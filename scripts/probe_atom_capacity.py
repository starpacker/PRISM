"""Development-only post-hoc probes of the original frozen atom encoder and GLE."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch

from prism.atom_data import TASKS
from prism.atom_model import AtomModel
from scripts import run_atom_alignment as ex


SEED = 26112852
LIMIT = 1500
DRAWS = 24
METHODS = ("history_z", "generated_z", "observable", "static")
SETTINGS = dict(max_iter=45, max_leaf_nodes=7, max_bins=48, min_samples_leaf=15,
                l2_regularization=2., early_stopping=False, random_state=SEED)
LEVELS = (np.arange(8) + .5) / 8


def current_values(q, t):
    if q.task in ex.CONT or q.task in (3, 6, 7, 9):
        return {"value": float(q.y[t])}
    if q.task == 8:
        return {k: float(y) for k, y in zip(("loss_A", "loss_B"), q.components[t], strict=True)}
    return {}


def read_cases(fold):
    if fold == "train":
        rows = ex.cases(ex.read("train", ex.CFG["train_replicas"]), train=True)
        rng = np.random.default_rng(SEED)
        indices = [rng.choice(index, min(LIMIT, len(index)), replace=False)
                   for index in ex.training_set_index(rows)]
        return [rows[i] for i in sorted(np.concatenate(indices))], [len(i) for i in ex.training_set_index(rows)]
    if fold == "validation":
        rows = ex.cases(ex.read("validation", [ex.CFG["validation_replica"]]))
        return rows, [len(i) for i in ex.training_set_index(rows)]
    raise ValueError("Capacity probes only use the development splits")


@torch.no_grad()
def extract(fold, model, checkpoint):
    rows, eligible = read_cases(fold)
    clusters = {r["system"]: r["cluster"] for r in ex.REG["folds"][fold]}
    all_x = defaultdict(list)
    records = []
    tensors = {}
    def save(name):
        def hook(_, inputs, output):
            tensors[name] = output
        return hook

    encoder_hook = model.encoder.register_forward_hook(save("history_z"))
    dynamics_hook = model.dynamics.register_forward_hook(save("paths"))
    torch.manual_seed(SEED + int(fold == "validation"))
    try:
        for begin in range(0, len(rows), ex.CFG["batch_size"]):
            part = rows[begin:begin+ex.CFG["batch_size"]]
            x = ex.batch(part, "cpu")
            pred, _, _ = model(*x, draws=DRAWS, horizon=16)
            obs = np.asarray([ex.obs_feature(row) for row in part])
            static = obs[:, :3]
            history = tensors["history_z"].flatten(1).numpy()
            paths = tensors["paths"].mean(1).flatten(1).numpy()
            all_x["history_z"].append(np.column_stack([static, history]))
            all_x["generated_z"].append(np.column_stack([static, paths]))
            all_x["observable"].append(obs)
            all_x["static"].append(static)
            original = ex.decode(pred, x[4], checkpoint["mean"], checkpoint["scale"]).numpy()
            target = np.array([row[3] for row in part])
            scores = ex.score(original, target, x[4].numpy())
            for (tr, q, t, y), s in zip(part, scores, strict=True):
                records.append(dict(protein=tr.protein, cluster=clusters[tr.protein], replica=tr.replica,
                                    temp=tr.temp, origin_ns=t, task=q.task, query=q.key, target=y,
                                    current=current_values(q, t), original_score=float(s)))
    finally:
        encoder_hook.remove()
        dynamics_hook.remove()
    return {k: np.concatenate(v) for k, v in all_x.items()}, records, eligible


def predict_distribution(x, y, dev, task):
    if task in ex.CONT:
        columns = []
        for q in LEVELS:
            fit = HistGradientBoostingRegressor(loss="quantile", quantile=q, **SETTINGS).fit(x, y)
            columns.append(fit.predict(dev))
        return np.column_stack(columns)
    if np.all(y == y[0]):
        return np.full((len(dev), 1), y[0])
    fit = HistGradientBoostingClassifier(**SETTINGS).fit(x, y)
    return fit.predict_proba(dev)[:, 1:2]


def cluster_mean(rows, values):
    by_protein = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        by_protein[row["cluster"], row["protein"]].append(value)
    by_cluster = defaultdict(list)
    for (cluster, _), scores in by_protein.items():
        by_cluster[cluster].append(float(np.mean(scores)))
    return float(np.mean([np.mean(v) for v in by_cluster.values()]))


def fit_task(task, train, dev):
    train_x, train_rows, _ = train
    dev_x, dev_rows, _ = dev
    it = np.array([i for i, row in enumerate(train_rows) if row["task"] == task], dtype=int)
    iv = np.array([i for i, row in enumerate(dev_rows) if row["task"] == task], dtype=int)
    rows = [dev_rows[i] for i in iv]
    train_y = np.array([train_rows[i]["target"] for i in it])
    dev_y = np.array([r["target"] for r in rows])
    summary = dict(task=TASKS[task], train=len(it), validation=len(iv),
                   clusters=len({r["cluster"] for r in rows}), score={}, current_r2_train_constant={})
    if not len(it) or not rows:
        summary["status"] = "absent training or validation cases"
        return summary
    summary["score"]["original_readout"] = cluster_mean(rows, [r["original_score"] for r in rows])
    for name in METHODS:
        pred = predict_distribution(train_x[name][it], train_y, dev_x[name][iv], task)
        scores = ex.score(pred, dev_y, np.full(len(rows), task))
        summary["score"][name] = cluster_mean(rows, scores)
        for row, prediction, score in zip(rows, pred, scores, strict=True):
            row.setdefault("future_probe", {})[name] = dict(forecast=prediction.tolist(), score=float(score))
    for key in rows[0]["current"]:
        train_now = np.array([train_rows[i]["current"][key] for i in it])
        dev_now = np.array([r["current"][key] for r in rows])
        center = float(train_now.mean())
        null_mse = cluster_mean(rows, (dev_now - center)**2)
        detail = {"train_mean": center, "constant_mse": null_mse}
        for name in ("history_z","static"):
            fit = HistGradientBoostingRegressor(**SETTINGS).fit(train_x[name][it], train_now)
            pred = fit.predict(dev_x[name][iv])
            mse = cluster_mean(rows, (dev_now-pred)**2)
            detail[name] = {"mse": mse, "r2": 1-mse/null_mse if null_mse else None}
            for row, estimate in zip(rows, pred, strict=True):
                row.setdefault("current_probe", {}).setdefault(key, {})[name] = float(estimate)
        summary["current_r2_train_constant"][key] = detail
    return summary


def main():
    started = time.monotonic()
    seed = ex.CFG["seeds"][0]
    path = ex.ART / f"aligned_{seed}.pt"
    sha = ex.sha(path)
    lock = json.loads((ex.ART / "frozen.json").read_bytes())
    if lock[path.name] != sha or ex.REG["config_sha"] != ex.sha(Path("configs/atom_alignment.toml")):
        raise ValueError("Development probe requires the frozen original checkpoint and split config")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = AtomModel().eval()
    model.load_state_dict(checkpoint["model"])
    timed = {}
    with threadpool_limits(limits=3):
        torch.set_num_threads(3)
        train = extract("train", model, checkpoint)
        timed["train_features"] = time.monotonic()-started
        print("training features", len(train[1]), round(timed["train_features"], 2), flush=True)
        t = time.monotonic()
        dev = extract("validation", model, checkpoint)
        timed["validation_features"] = time.monotonic()-t
        print("validation features", len(dev[1]), round(timed["validation_features"], 2), flush=True)
        t = time.monotonic()
        summaries = {}
        for task in range(len(TASKS)):
            summaries[str(task)] = fit_task(task, train, dev)
            print(TASKS[task], summaries[str(task)]["score"], flush=True)
        timed["probe_fits_and_predictions"] = time.monotonic()-t
    protocol = dict(split_sha256=ex.sha(ex.MANIFEST), original_checkpoint=str(path), checkpoint_sha256=sha,
                    checkpoint_step=checkpoint["step"], fit_seed=seed, probe_seed=SEED, cap_per_task=LIMIT,
                    continuous_quantiles=LEVELS.tolist(), probe_settings=SETTINGS, draws=DRAWS, cpu_threads=3,
                    features={"static":"temperature, decision time and residue count; task-specific fits",
                              "history_z":"three observed frames, eight coordinates per frame under one frozen atom support",
                              "generated_z":"all sixteen generated steps and eight coordinates, averaged over 24 GLE draws",
                              "observable":"same three-frame observable history and differences as primary observable control, plus component histories for order"},
                    phases={"train":"96 original training domains, replicas 0/1, eligible seen queries",
                            "validation":"16 validation domains, replica 3, full eligible seen-query panel"},
                    estimand="Equal cases within protein, equal proteins within sequence cluster, equal clusters",
                    current="Validation R² = 1 - model MSE / training-mean predictor MSE on the matched forecast-eligible cases. Capacity diagnostic.",
                    versions={"git":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                              "script_sha256":ex.sha(Path(__file__)), "torch":str(torch.__version__)})
    result = dict(protocol=protocol, seconds=timed, eligible_train_counts=train[2],
                  train_domains=len({r["protein"] for r in train[1]}), validation_domains=len({r["protein"] for r in dev[1]}),
                  tasks=summaries, validation_rows=dev[1])
    output = ex.RESULT / "capacity_probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",",":"), allow_nan=False) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    main()
