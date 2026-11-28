"""Fit the R1-only representation critic on the same conditional-ADD layouts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from prism.v3.conditional_aux_event_probe import event_features
from prism.v3.t03_critics import fit_probe, predict_probe, scored_cdf
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_conditional_aux_repr_v1")
CONFIG = DEST / "config.json"


def freeze():
    cfg, _ = parent.registered()
    if not (parent.DEST / "fit.json").exists():
        raise FileNotFoundError("the conditional layout selector must be sealed first")
    paths = (parent.CONFIG, parent.DEST / "fit.json", Path("scripts/v3_atlas_conditional_auxiliary.py"),
             Path("scripts/v3_atlas_conditional_aux_event_probe.py"),
             Path("prism/v3/conditional_aux_event_probe.py"), Path("prism/v3/t03_critics.py"))
    coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        inputs={str(p): parent.base.file_hash(p) for p in paths},
        outcomes_sha256=cfg["labels_sha256"], arms=parent.ARMS, bootstrap_seed=20261205,
        rule="Same fixed layouts and known initial core as the auxiliary free rollouts. Fit one "
             "regularized multinomial onset law per arm on native R1 origins. No per-protein "
             "development probe refits. Fit reads no development selection or outcome.",
        training_replay="Reuse original layout selection with a single path solely to check physical inputs. "
                        "Generated training paths and their scores are unused by the probe.",
    ))


def registered():
    cfg = parent.base.read(CONFIG)
    if any(parent.base.file_hash(Path(p)) != version for p, version in cfg["inputs"].items()):
        raise ValueError("conditional representation protocol sources changed")
    return cfg


def initialize(cfg):
    parent.install({**cfg, "draws": 1, "seeds": cfg["seeds"][:1]}, fit=True)


def vectors(row):
    return {arm: event_features(layout["operator"], layout["physical_history"], row["initial_basin"])
            for arm, layout in row["arms"].items()}


def training_rows(case):
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("representation fitting only admits R1 training trajectories")
    started = perf_counter()
    root = parent.deploy.source_root()
    sites = parent.base.rotamer.native_queries(root, case)
    prefix_rows = parent.forecast_case((case, sites))[0]
    native, step = parent.base.kernel.geometry(root, case)
    structure = atlas.build_structure(native, np.arange(0, native.n_frames, step))
    tasks = [parse_task(parent.base.rotamer_dsl(q)) for q in sites]
    labels = {t.id: (t, execute(t.observable, structure)) for t in tasks}
    data = []
    for row in prefix_rows:
        task, y = labels[row["query"]]
        label = label_future(task, y, row["origin"])
        onset = label.event_frame - row["origin"] if label.event else task.horizon_frames
        data.append((vectors(row), onset))
    return case["cluster"], data, perf_counter() - started


def fit(workers):
    cfg = registered()
    layout_cfg, roster = parent.registered()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(layout_cfg,)) as pool:
        parts = list(pool.map(training_rows, roster["train"]))
    data = [row for _, values, _ in parts for row in values]
    probes = {}
    for arm in cfg["arms"]:
        probes[arm] = fit_probe([features[arm] for features, _ in data], [onset for _, onset in data])
    coverage._write(DEST / "fit.json", dict(
        config_sha256=parent.base.file_hash(CONFIG), probes=probes,
        training=[dict(cluster=cluster, windows=len(rows), positive=sum(onset < 50 for _, onset in rows), seconds=t)
                  for cluster, rows, t in parts],
        wall_seconds=perf_counter() - started, windows=len(data), failures=[],
    ))
    print("R1 representation fit", len(data), "windows; wall_seconds", perf_counter() - started, flush=True)


def forecast():
    cfg = registered()
    fit_path = DEST / "fit.json"
    state = parent.base.read(fit_path)
    if state["config_sha256"] != parent.base.file_hash(CONFIG):
        raise ValueError("unexpected representation checkpoint")
    layout_path = parent.DEST / "forecast.json.gz"
    source = read_gzip(layout_path)
    if source["fit_sha256"] != parent.base.file_hash(parent.DEST / "fit.json"):
        raise ValueError("wrong sealed layout forecasts")
    started = perf_counter()
    windows = [vectors(row) for row in source["rows"]]
    cdfs = {arm: predict_probe(state["probes"][arm], np.stack([x[arm] for x in windows]))
            for arm in cfg["arms"]}
    outcome = [dict(identity=parent.key(row), cluster=row["cluster"],
                    cdf={arm: values[i].tolist() for arm, values in cdfs.items()})
               for i, row in enumerate(source["rows"])]
    output = DEST / "forecast.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, dict(layout_sha256=parent.base.file_hash(layout_path), fit_sha256=parent.base.file_hash(fit_path),
                        rows=outcome, wall_seconds=perf_counter() - started))
    print("sealed representation forecasts", len(outcome), flush=True)


def score():
    cfg = registered()
    path = DEST / "forecast.json.gz"
    prediction = read_gzip(path)
    if (prediction["fit_sha256"] != parent.base.file_hash(DEST / "fit.json")
            or prediction["layout_sha256"] != parent.base.file_hash(parent.DEST / "forecast.json.gz")
            or cfg["outcomes_sha256"] != parent.base.file_hash(parent.LABELS)):
        raise ValueError("unexpected source or reference version")
    known = {parent.key(row): row["event_lead"] for row in read_gzip(parent.LABELS)["rows"]}
    groups = defaultdict(lambda: defaultdict(list))
    raw = []
    for row in prediction["rows"]:
        identity = tuple(row["identity"])
        onset = known[identity]
        value = {arm: float(scored_cdf(np.asarray(row["cdf"][arm])[None], onset)[0]) for arm in cfg["arms"]}
        groups[identity[0]][row["cluster"]].append(value)
        raw.append(dict(identity=identity, cluster=row["cluster"], scores=value))
    if set(known) != {tuple(r["identity"]) for r in raw} or len(raw) != len(known):
        raise ValueError("representation forecast lost registered T03 origins")
    results = {}
    for track, data in groups.items():
        means = {arm: np.array([np.mean([row[arm] for row in group]) for group in data.values()])
                 for arm in cfg["arms"]}
        bootstrap = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(data), size=(5000, len(data)))
        diffs = {arm: means["attention"] - means[arm] for arm in cfg["arms"] if arm != "attention"}
        results[track] = dict(clusters=len(data), windows=sum(map(len, data.values())),
            brier={arm: float(values.mean()) for arm, values in means.items()},
            attention_minus={arm: dict(delta=float(values.mean()),
                ci95=np.quantile(values[bootstrap].mean(axis=1), [.025, .975]).tolist())
                for arm, values in diffs.items()})
    output = DEST / "scores.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, raw)
    coverage._write(DEST / "summary.json", dict(config_sha256=parent.base.file_hash(CONFIG),
        forecast_sha256=parent.base.file_hash(path), scores_sha256=parent.base.file_hash(output),
        tracks=results, failures=[]))
    print(results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.workers)
    else:
        {"freeze": freeze, "forecast": forecast, "score": score}[args.stage]()
