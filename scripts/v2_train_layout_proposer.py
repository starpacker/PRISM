"""Train the second physical proposal at equal persistent state cost."""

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
from prism.v2.layout_proposer import (
    ProgressiveLayout, action_pairs, choose_layout, joint_probe, mapping_for, pair_features, physical_encodings,
)
from prism.v2.operators import execute
from prism.v2.sidechain_proposer import SidechainRegionProposer, expanded_bank, fit_region_ranker
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_region_proposer as base
from scripts import v2_train_sidechain_proposer as side
from scripts.v2_train_open_relational_projector import writez

DEST = side.DEST.with_name("atlas_progressive_layout_v1")
CUTS = (0., .02, .05, .1, .25, .5, 1., 1e9)


def build_plan():
    prior, cfg = side.configuration()
    sources = [side.DEST / "config.json", side.DEST / "fit.json", Path(__file__),
               Path("prism/v2/layout_proposer.py")]
    clusters = sorted(prior["levels"]["120"], key=lambda s: sha256(f"20261128:{s}".encode()).digest())
    coverage._write(DEST / "config.json", dict(commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p): base.file_hash(p) for p in sources}, parent_sha256=cfg["sha256"],
        folds={cluster: i % 5 for i, cluster in enumerate(clusters)}, cuts=CUTS, seed=20261128,
        candidates="Top six legal variables by the expanded matched-region ranker, all 30 ordered pairs. "
                   "Training shortlist chosen by first-action ranker that excluded that cluster.",
        state="Three physical samples total. Singleton retains H=3. Ordered pairs retain (2,1). "
              "Original task dimensional and operator budgets apply. A one-variable task cannot admit a pair.",
        stage="Fit pair loss improvement with normalized family risks on R1. "
              "Choose STOP margin from R1 cluster-out-of-fold pair predictions. ",
        validation="Reused development tracks and temporal diagnostic probes. "
                   "No canonical test trajectory or independent free-rollout scoring."))


def registered():
    prior, parent = side.configuration()
    config = base.read(DEST / "config.json")
    if (config["parent_sha256"] != parent["sha256"]
            or any(base.file_hash(Path(name)) != h for name, h in config["sources"].items())):
        raise ValueError("frozen layout registration changed")
    return prior, parent, dict(config, sha256=base.file_hash(DEST / "config.json"))


def first_folds():
    prior, parent, cfg = registered()
    all_rows = [side.load(c, parent) for c in prior["train"]]
    models = {}
    for fold in range(5):
        selected = [row for row in all_rows if cfg["folds"][row[0]["cluster"]] != fold]
        absolute, matched = side.assemble(selected, expanded=True)
        ranker = fit_region_ranker(absolute, matched, match_weight=.5)
        models[str(fold)] = base.state(ranker, prior, "learned")
    coverage._write(DEST / "first_folds.json", dict(config_sha256=cfg["sha256"], models=models))


def archive_path(case):
    return DEST / case["track"] / f"{case['system']}_{case['replica']}.npz"


def archive_load(case, cfg):
    with np.load(archive_path(case), allow_pickle=False) as source:
        info = json.loads(source["meta"].item())
        if info["config_sha256"] != cfg["sha256"]:
            raise ValueError("pair archive mismatches registration")
        return info, source["features"], source["scores"]


def produce(args):
    case, prior, parent, cfg, first = args
    out = archive_path(case)
    if out.exists():
        return case["system"], len(archive_load(case, cfg)[0]["tasks"])
    clock = perf_counter()
    meta, x, scores = side.load(case, parent)
    root = deploy.source_root()
    rep, stride = base.kernel.geometry(root, case)
    trajectory = atlas.build_structure(rep, np.arange(0, rep.n_frames, stride))
    reference = replace(trajectory, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    candidates = expanded_bank(reference, limit=prior["anchor_limit"])
    origin = prior["decision_origin"] + 1
    values = np.stack([execute(c.node, trajectory) for c in candidates])
    if ([sha256(row[:origin].tobytes()).hexdigest() for row in values]
            != [r["prefix_sha256"] for r in meta["candidates"]]):
        raise ValueError("layout and first-action archives disagree about the physical candidate bank")
    series = physical_encodings(values, candidates)
    dimensions = [2 if c.node.op == "torsion" else 1 for c in candidates]
    fit, held = (np.arange(*prior[k]) for k in ("score_fit_origins", "score_held_origins"))
    context = np.rint(np.linspace(0, meta["n_backbone"]-1, min(8, meta["n_backbone"]))).astype(int)
    selection = SidechainRegionProposer.from_state(first).ranker.predict(x)
    rows, features, measurements = [], [], []
    count = 0
    for i, item in enumerate(meta["tasks"]):
        task = parse_task(item["task"])
        ranked = [int(j) for j in np.argsort(-selection[i], kind="stable")
                  if task.budget.allows(mapping_for(candidates, (j,)), 2 * task.protocol.stride_ns)]
        if not ranked:
            continue
        top = ranked[0]
        options = action_pairs(candidates, ranked, task.budget, task.protocol.stride_ns)
        if options:
            truth = execute(task.observable, trajectory)
            fit_indices, fit_target = base.responses(item["family"], task, truth, fit)
            held_indices, held_target = base.responses(item["family"], task, truth, held)
            if fit_indices.tolist() != item["fit"] or held_indices.tolist() != item["held"]:
                raise ValueError("layout task support changed")
            fields = joint_probe(series, options, dimensions, context, fit, held, fit_indices, held_indices,
                base.encode_signal(truth, task.observable.op), fit_target, held_target,
                event=task.prediction.type != "path")
            features.extend(pair_features(x[i], series[:, :origin], candidates, options))
            measurements.extend(fields)
        rows.append(dict(family=item["family"], task_sha256=item["hash"], single=top,
            single_score=scores[i, top].tolist(), offset=count, n_pairs=len(options), pairs=options))
        count += len(options)

    if coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("raw trajectory identity changed during layout probing")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".partial")
    info = dict(config_sha256=cfg["sha256"], cluster=case["cluster"], system=case["system"],
                track=case["track"], replica=case["replica"], tasks=rows, seconds=perf_counter()-clock,
                n_candidates=len(candidates))
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, meta=json.dumps(info, allow_nan=False),
                            features=np.asarray(features, dtype=np.float32), scores=np.asarray(measurements))
    temporary.replace(out)
    return case["system"], len(rows), count


def collect(partition, workers):
    prior, parent, cfg = registered()
    if partition == "train":
        checkpoint = base.read(DEST / "first_folds.json")
        if checkpoint["config_sha256"] != cfg["sha256"]:
            raise ValueError("wrong cross-fitted first-action weights")
        states = [checkpoint["models"][str(cfg["folds"][c["cluster"]])] for c in prior[partition]]
    else:
        checkpoint = base.read(DEST / "fit.json")
        if checkpoint["config_sha256"] != cfg["sha256"]:
            raise ValueError("paired layout weights must be frozen first")
        state = base.read(side.DEST / "fit.json")["models"]["expanded_matched"]
        states = [state] * len(prior[partition])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for output in pool.map(produce, ((c, prior, parent, cfg, state)
                                        for c, state in zip(prior[partition], states, strict=True))):
            print(*output, flush=True)


def model_data(cases, cfg):
    rows = []
    for c in cases:
        info, x, y = archive_load(c, cfg)
        for task in info["tasks"]:
            start, end = task["offset"], task["offset"] + task["n_pairs"]
            rows.append((dict(task, cluster=c["cluster"], system=c["system"], track=c["track"],
                              replica=c["replica"]), x[start:end], y[start:end]))
    return rows


def fit_model(data):
    rows = [(t, x, y) for t, x, y in data if len(x)]
    by_family = defaultdict(list)
    for t, _, _ in rows:
        by_family[t["family"]].append(t["single_score"][-1])
    scale = {f: max(float(np.median(group)), 1e-6) for f, group in by_family.items()}
    cells = Counter((t["family"], t["cluster"]) for t, _, _ in rows)
    groups = Counter(f for f, _ in cells)
    weights = np.concatenate([np.full(len(x), 1/(len(x)*groups[t["family"]]*cells[t["family"],t["cluster"]]))
                              for t, x, _ in rows])
    x = np.concatenate([x for _, x, _ in rows])
    utility = np.concatenate([(t["single_score"][-1]-y[:, -1])/scale[t["family"]] for t, _, y in rows])
    return GainRanker.fit(x, utility, weights, ridge=.02), scale


def apply(data, model, threshold):
    for task, x, y in data:
        gain = model.predict(x) if len(x) else ()
        chosen, action = choose_layout(task["single"], task["pairs"], gain, threshold)
        primary = np.array(task["single_score"])
        selected = y[task["pairs"].index(list(chosen))] if action != "STOP" else primary
        oracle = y[y[:, -1].argmin()] if len(y) and y[:, -1].min() < primary[-1] else primary
        forced = y[np.argmax(gain)] if len(gain) else primary
        retained = (3,) if action == "STOP" else (2, 1)
        yield dict(**{k:task[k] for k in ("family", "cluster", "system", "track", "replica", "task_sha256", "n_pairs")},
                   chosen=chosen, first=task["single"], action=action, history=retained,
                   scores=dict(single=primary.tolist(), progressive=selected.tolist(),
                               forced_pair=forced.tolist(), retrospective_oracle=oracle.tolist()))


def npdict(value):
    return {k: getattr(value, k).tolist() if k != "intercept" else value.intercept
            for k in ("mean", "scale", "coef", "intercept")}


def fit():
    clock = perf_counter()
    prior, _, cfg = registered()
    data = model_data(prior["train"], cfg)
    grid = defaultdict(list)
    for fold in range(5):
        training = [r for r in data if cfg["folds"][r[0]["cluster"]] != fold]
        held = [r for r in data if cfg["folds"][r[0]["cluster"]] == fold]
        model, scale = fit_model(training)
        for cut in cfg["cuts"]:
            records = list(apply(held, model, cut))
            by_cell = defaultdict(list)
            for r in records:
                if r["family"] in scale:
                    by_cell[r["family"], r["cluster"]].append(
                        (r["scores"]["progressive"][-1] - r["scores"]["single"][-1]) / scale[r["family"]])
            grid[cut].extend((f, float(np.mean(y))) for (f, _), y in by_cell.items())

    def macro(cut):
        by_family = defaultdict(list)
        for f, number in grid[cut]:
            by_family[f].append(number)
        return float(np.mean([np.mean(group) for group in by_family.values()]))

    results = [(cut, macro(cut)) for cut in cfg["cuts"]]
    best = min(results, key=lambda pair: (pair[1], -pair[0]))[0]
    model, scale = fit_model(data)
    coverage._write(DEST / "fit.json", dict(config_sha256=cfg["sha256"], ranker=npdict(model), scale=scale,
        threshold=best, threshold_grid=results, tasks=len(data), pairs=sum(len(x) for _, x, _ in data),
        seconds=perf_counter()-clock, first_folds_sha256=base.file_hash(DEST/"first_folds.json")))
    print("layout",len(data),sum(len(x) for _,x,_ in data),best,results,flush=True)


def load_checkpoints():
    model = base.read(DEST / "fit.json")
    first = base.read(side.DEST / "fit.json")["models"]["expanded_matched"]
    return ProgressiveLayout(SidechainRegionProposer.from_state(first),
        GainRanker(*(np.asarray(model["ranker"][k]) for k in ("mean", "scale", "coef")),
                   float(model["ranker"]["intercept"])), model["threshold"])


def evaluate():
    prior, _, cfg = registered()
    fitted = load_checkpoints()
    rows = list(apply(model_data(prior["development"], cfg), fitted.pair, fitted.threshold))
    path = DEST / "development.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path, rows)
    results = {}
    for track in sorted({r["track"] for r in rows}):
        for family in base.FAMILIES:
            eligible = [r for r in rows if r["track"] == track and r["family"] == family]
            by_cluster = defaultdict(list)
            for r in eligible:
                by_cluster[r["cluster"]].append(r)
            random = np.random.default_rng(cfg["seed"]).integers(len(by_cluster), size=(5000, len(by_cluster)))
            means, comparisons = {}, {}
            reference = np.array([np.mean([r["scores"]["single"] for r in group], axis=0)
                                  for group in by_cluster.values()])
            for arm in ("single", "progressive", "forced_pair", "retrospective_oracle"):
                score = np.array([np.mean([r["scores"][arm] for r in group], axis=0)
                                  for group in by_cluster.values()])
                means[arm] = score.mean(axis=0).tolist()
                delta = score-reference
                comparisons[arm] = dict(mean=delta.mean(axis=0).tolist(),
                    ci95=np.quantile(delta[random].mean(axis=1), [.025, .975], axis=0).T.tolist())
            results[track+"/"+family] = dict(tasks=len(eligible), clusters=len(by_cluster),
                tasks_with_pairs=sum(r["n_pairs"]>0 for r in eligible), means=means, versus_single=comparisons,
                actions=dict(Counter(r["action"] for r in eligible)))
    coverage._write(DEST / "summary.json", dict(rows=len(rows), threshold=fitted.threshold,
        config_sha256=cfg["sha256"], fit_sha256=base.file_hash(DEST/"fit.json"),
        rows_sha256=base.file_hash(path), fields=side.FIELDS, tracks=results))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "first_folds", "train_measure", "fit", "development_measure", "evaluate"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    try:
        if args.stage.endswith("_measure"):
            collect(args.stage.split("_")[0], args.workers)
        else:
            {"freeze": build_plan, "first_folds": first_folds, "fit": fit, "evaluate": evaluate}[args.stage]()
    except Exception:
        log = DEST / (args.stage + ".failure.json")
        if not log.exists():
            coverage._write(log, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
