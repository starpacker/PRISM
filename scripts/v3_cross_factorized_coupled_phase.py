"""Cross the factorized T03 layouts with a frozen bidirectional phase kernel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v3.t03_critics import scored_cdf
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts import v3_score_factorized_auxiliary as selection
from scripts import v3_score_t03_coupled_phase as phase
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_factorized_coupled_phase_v1")
CONFIG = DEST / "config.json"
FORECAST = DEST / "forecasts.json.gz"
SEAL = DEST / "seal.json"
ARM = {"factorized": "attention", "factorized_blocked": "attention_blocked"}
ARMS = (*selection.ARMS, "factorized_blocked")


def freeze():
    cfg = parent.base.read(selection.DEST / "seal.json")
    if cfg["forecast_sha256"] != parent.base.file_hash(selection.FORECAST):
        raise ValueError("factorized layouts are not sealed")
    original, _ = parent.registered()
    paths = (Path("scripts/v3_cross_factorized_coupled_phase.py"), selection.FORECAST, selection.DEST / "seal.json",
             phase.FIT, phase.CONFIG, phase.phase_run.MODEL, Path("prism/v3/coupled_phase.py"),
             Path("scripts/v3_score_t03_coupled_phase.py"), parent.SITE_REGISTRY)
    parent.coverage._write(CONFIG, dict(
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p): parent.base.file_hash(p) for p in paths}, arms=ARMS,
        outcomes_sha256=original["labels_sha256"], seeds=original["seeds"], draws=original["draws"],
        horizon_frames=50, bootstrap_seed=20261208,
        task="Original T03 21-frame prefix, three seeds, 49-lead CDF Brier and same 2,961 development windows.",
        comparison="Freeze new and legacy layout identities first, then reuse the 120-R1 bidirectional phase "
                   "checkpoint without refit. Same phase innovation across arms. Block both messages at "
                   "the factorized layout and same realized inputs. H4 and H3+H1 have the same physical "
                   "float64 slots plus the same single persistent phase flag. No new evaluation coordinates read.",
    ))


def registered():
    cfg = parent.base.read(CONFIG)
    if any(parent.base.file_hash(Path(name)) != version for name, version in cfg["sources"].items()):
        raise ValueError("changed crossed factorization artifact")
    return cfg


def compatible(row):
    record = {k: row[k] for k in ("system", "cluster", "track", "replica", "origin", "query")}
    record.update(initial_basin=row["basin"], target_atoms=row["arms"]["target3"]["atom_addresses"][0])
    record["arms"] = {}
    for arm, layout in row["arms"].items():
        record["arms"][ARM.get(arm, arm)] = {**layout, "physical_history": layout["retained"]}
    return record


def forecast(workers):
    cfg = registered()
    _, roster = parent.registered()
    site_registry = {(c["track"],c["system"],c["replica"]): c["queries"]
                     for c in parent.base.read(parent.SITE_REGISTRY)["cases"] if c["track"]!="train"}
    windows = defaultdict(list)
    for row in read_gzip(selection.FORECAST)["rows"]:
        if row["family"] == "T03":
            windows[parent.key(row)[:3]].append(compatible(row))
    generator_cfg = {**cfg, "arms": [ARM.get(arm, arm) for arm in ARMS]}
    arguments = ((case, windows[key], site_registry[key], generator_cfg) for case in roster["development"]
                 if (key := (case["track"],case["system"],case["replica"])) in windows)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=phase.initialize_forecast) as pool:
        jobs = list(pool.map(phase.forecast_case, arguments))
    rows = []
    names = {value: key for key, value in ARM.items()}
    for generated, _, _ in jobs:
        for item in generated:
            item["arms"] = {names.get(k,k): row for k, row in item["arms"].items()}
            rows.append(item)
    if len(rows) != 2961 or len({parent.key(r) for r in rows}) != len(rows):
        raise ValueError("crossed forecasts lost registered T03 windows")
    if FORECAST.exists():
        raise FileExistsError(FORECAST)
    timings = Counter()
    for _, timing, _ in jobs:
        timings.update({names.get(k,k): v for k,v in timing.items()})
    writez(FORECAST, dict(rows=rows, config_sha256=parent.base.file_hash(CONFIG),
        wall_seconds=perf_counter()-started, worker_seconds=sum(t for _, _, t in jobs),
        arm_worker_seconds=dict(timings), failures=[]))
    parent.coverage._write(SEAL, dict(forecast_sha256=parent.base.file_hash(FORECAST), windows=len(rows)))
    print("crossed T03 forecasts", len(rows), "by",len(ARMS),"arms; wall_seconds",perf_counter()-started,flush=True)


def score():
    cfg = registered()
    if not all(phase.check_committed(path) for path in (CONFIG, FORECAST, SEAL)):
        raise ValueError("commit crossed forecasts before reading outcomes")
    if (parent.base.read(SEAL)["forecast_sha256"] != parent.base.file_hash(FORECAST)
            or parent.base.file_hash(parent.LABELS) != cfg["outcomes_sha256"]):
        raise ValueError("invalid crossed forecast seal or labels")
    saved = read_gzip(FORECAST)
    known = {parent.key(row): row["event_lead"] for row in read_gzip(parent.LABELS)["rows"]}
    if set(known) != {parent.key(r) for r in saved["rows"]}:
        raise ValueError("outcome eligibility changed")
    rows, groups = [], defaultdict(lambda: defaultdict(list))
    for record in saved["rows"]:
        identity = parent.key(record)
        onset = known[identity]
        arms = record["arms"]
        if arms["factorized_blocked"]["mapping_sha256"] != arms["factorized"]["mapping_sha256"]:
            raise ValueError("message ablation must share the exact physical layout")
        scores = {arm: float(scored_cdf(data["cdf"],onset).mean()) for arm,data in arms.items()}
        changed = (arms["factorized_blocked"]["path_sha256"] != arms["factorized"]["path_sha256"])
        rates = {arm: float(np.mean([sample["core_transition_fraction"] for sample in data["physical"]]))
                 for arm,data in arms.items()}
        result = dict(identity=identity, cluster=record["cluster"], onset=onset, scores=scores,
                      message_changes_path=changed, rates=rates)
        rows.append(result)
        groups[record["track"]][record["cluster"]].append(result)
    summary = {}
    for track, clusters in groups.items():
        means = {arm: np.array([np.mean([r["scores"][arm] for r in group]) for group in clusters.values()])
                 for arm in ARMS}
        bootstrap = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(clusters),size=(5000,len(clusters)))
        delta = {arm: means["factorized"]-v for arm,v in means.items() if arm!="factorized"}
        summary[track] = dict(
            windows=sum(map(len,clusters.values())), clusters=len(clusters),
            scores={arm: float(array.mean()) for arm,array in means.items()},
            factorized_minus={arm: dict(delta=float(d.mean()),
                ci95=np.quantile(d[bootstrap].mean(1),[.025,.975]).tolist()) for arm,d in delta.items()},
            core_change={arm: float(np.mean([np.mean([r["rates"][arm] for r in group])
                                            for group in clusters.values()])) for arm in ARMS},
            message_changes_path=sum(r["message_changes_path"] for group in clusters.values() for r in group),
        )
    raw = DEST / "scores.json.gz"
    if raw.exists():
        raise FileExistsError(raw)
    writez(raw, rows)
    parent.coverage._write(DEST / "summary.json", dict(tracks=summary, failures=[],
        score_sha256=parent.base.file_hash(raw), forecast_sha256=parent.base.file_hash(FORECAST)))
    for track, value in summary.items():
        print(track, value["scores"], value["factorized_minus"]["target4"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "forecast":
        forecast(args.workers)
    else:
        {"freeze":freeze,"score":score}[args.stage]()
