"""Train and audit side-chain proposals using matched-region supervision."""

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
from prism.v2.operators import execute
from prism.v2.proposer_probes import closure_gain, task_risk
from prism.v2.region_proposer import candidate_bank
from prism.v2.sidechain_proposer import SidechainRegionProposer, expanded_bank, feature_rows, fit_region_ranker
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_region_proposer as base
from scripts.v2_audit_region_task_swap import paired_scope
from scripts.v2_train_open_relational_projector import writez

DEST = base.DEST.with_name("atlas_sidechain_proposer_v1")
FIELDS = ("geometry", "future", "closure", "loss")
ARMS = {"backbone": (False, 0.), "backbone_matched": (False, .5),
        "expanded": (True, 0.), "expanded_matched": (True, .5)}
EVAL_ARMS = tuple(ARMS) + ("expanded_indirect", "expanded_matched_indirect", "candidate_oracle")


def freeze():
    prior = base.frozen()
    sources = [base.CONFIG, Path(__file__), Path("prism/v2/sidechain_proposer.py"),
               Path("scripts/v2_audit_region_task_swap.py"), Path("prism/v2/operators.py")]
    coverage._write(DEST / "config.json", dict(
        inherited_config_sha256=prior["sha256"],
        sources={str(path): base.file_hash(path) for path in sources},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        arms={k: dict(expanded=exp, matched_weight=w) for k, (exp, w) in ARMS.items()},
        registration="Same 120 R1, 51 development protein R1, and 30 each R2 and R3. Reused development diagnostics.",
        sample="Original real task labels, 2 ns initialization, and disjoint temporal probe blocks. "
               "Fit current observable, future task, and conditional dynamics with the original three physical samples.",
        closure="Keep each source's original eight candidate coordinates as additional probe context for both banks.",
        contrast="Group by matched observable, task family, event rule, duration and torsion type. "
                 "Pair adjacent distinct targets in canonical ordering, including the wraparound; "
                 "fit differences of centered utilities at the same candidate index.",
        seed=prior["bootstrap_seed"], bootstrap_samples=5000))


def configuration():
    prior = base.frozen()
    path = DEST / "config.json"
    cfg = base.read(path)
    if (cfg["inherited_config_sha256"] != prior["sha256"]
            or any(base.file_hash(Path(p)) != h for p, h in cfg["sources"].items())):
        raise ValueError("frozen side-chain experiment sources changed")
    return prior, dict(cfg, sha256=base.file_hash(path))


def file_for(case):
    return DEST / case["track"] / f"{case['system']}_{case['replica']}.npz"


def load(case, cfg):
    with np.load(file_for(case), allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        if meta["config_sha256"] != cfg["sha256"]:
            raise ValueError("wrong candidate archive")
        return meta, data["features"], data["metrics"]


def extract(args):
    case, prior, cfg = args
    target = file_for(case)
    if target.exists():
        return case["system"], len(load(case, cfg)[0]["tasks"])
    root = deploy.source_root()
    tick = perf_counter()
    rep, stride = base.kernel.geometry(root, case)
    trajectory = atlas.build_structure(rep, np.arange(0, rep.n_frames, stride))
    ref = replace(trajectory, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    origin = prior["decision_origin"] + 1
    prefix = replace(trajectory, xyz_nm=trajectory.xyz_nm[:origin])
    limit = prior["anchor_limit"]
    candidates = expanded_bank(ref, limit=limit)
    previous = candidate_bank(ref, limit=limit)
    if candidates[:len(previous)] != previous:
        raise ValueError("expanded candidates did not preserve the registered backbone IDs")
    values = np.stack([execute(c.node, trajectory) for c in candidates])
    series = np.zeros((*values.shape, 2))
    dims = [2 if c.node.op == "torsion" else 1 for c in candidates]
    for i, c in enumerate(candidates):
        series[i, :, :dims[i]] = base.encode_signal(values[i], c.node.op)
    fit, held = (np.arange(*prior[k]) for k in ("score_fit_origins", "score_held_origins"))
    context = np.rint(np.linspace(0, len(previous)-1, min(8, len(previous)))).astype(int)
    closure = closure_gain(series, dims, fit, held, context)
    records, features, metrics = [], [], []
    for family, task in base.task_list(root, case, np.count_nonzero(ref.atom_name == "CA"), base.protocols()):
        truth = execute(task.observable, trajectory)
        train_at, first = base.responses(family, task, truth, fit)
        test_at, second = base.responses(family, task, truth, held)
        if min(len(train_at), len(test_at)) < 8:
            continue
        current, future = task_risk(series, base.encode_signal(truth, task.observable.op),
                                    train_at, test_at, first, second, event=task.prediction.type != "path")
        risk = future + .25 * current + .05 * np.clip(closure, 0., 5.)
        records.append(dict(family=family, hash=task.hash, task=task.raw, fit=train_at.tolist(),
                            held=test_at.tolist(), outcome_hash=sha256(second.tobytes()).hexdigest()))
        features.append(feature_rows(task, ref, prefix, candidates, values=values[:, :origin]))
        metrics.append(np.column_stack((current, future, closure, risk)))

    if coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("trajectory changed during extraction")
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(config_sha256=cfg["sha256"], **{k: case[k] for k in ("system", "track", "replica", "cluster")},
        n_backbone=len(previous), tasks=records, worker_seconds=perf_counter()-tick,
        candidates=[dict(name=c.name, op=c.node.op, atoms=[[str(ref.chain_id[i]), int(ref.residue_index[i]),
                          str(ref.atom_name[i])] for i in c.atoms],
                         prefix_sha256=sha256(values[j, :origin].tobytes()).hexdigest())
                    for j, c in enumerate(candidates)])
    temporary = target.with_name(target.name + ".partial")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, meta=json.dumps(meta, allow_nan=False),
                            features=np.stack(features).astype(np.float32), metrics=np.stack(metrics))
    temporary.replace(target)
    return case["system"], len(records)


def collect(partition, workers):
    prior, cfg = configuration()
    if partition == "development":
        fit = base.read(DEST / "fit.json")
        if fit["config_sha256"] != cfg["sha256"]:
            raise ValueError("freeze the training checkpoint before development scoring")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(extract, ((c, prior, cfg) for c in prior[partition])):
            print(*result, flush=True)


def region_groups(tasks):
    by_scope = defaultdict(list)
    for i, task in enumerate(tasks):
        by_scope[task["family"], paired_scope(task["task"])].append(i)
    return [sorted(indices, key=lambda i: json.dumps(tasks[i]["task"]["observable"], sort_keys=True))
            for indices in by_scope.values() if len(indices) >= 2]


def assemble(archives, *, expanded):
    cells = Counter((meta["cluster"], t["family"]) for meta, x, y in archives for t in meta["tasks"])
    cluster_counts = Counter(family for _, family in cells)
    contrasts, entries = [], []
    for meta, x, y in archives:
        count = len(meta["candidates"]) if expanded else meta["n_backbone"]
        x, y = x[:, :count], -y[:, :count, -1]
        y = y - y.mean(axis=1, keepdims=True)
        families = [t["family"] for t in meta["tasks"]]
        weights = [1 / (cluster_counts[f] * cells[meta["cluster"], f]) for f in families]
        entries.extend(zip(x, y, weights, strict=True))
        for group in region_groups(meta["tasks"]):
            pair_ids = sorted({tuple(sorted(pair)) for pair in zip(group, group[1:] + group[:1], strict=True)})
            for a, b in pair_ids:
                contrasts.append((x[a] - x[b], y[a] - y[b],
                                  weights[a] * len(group) / len(pair_ids)))
    return entries, contrasts


def fit():
    clock = perf_counter()
    prior, cfg = configuration()
    data = [load(case, cfg) for case in prior["train"]]
    fitted = {}
    count = None
    for expansion in (False, True):
        absolute, paired = assemble(data, expanded=expansion)
        for name, (active, k) in ARMS.items():
            if active != expansion:
                continue
            model = fit_region_ranker(absolute, paired, match_weight=k)
            fitted[name] = base.state(model, prior, "learned")
        if expansion:
            count = dict(tasks=len(absolute), candidate_rows=sum(len(x) for x, _, _ in absolute),
                         matched_task_pairs=len(paired), matched_candidate_differences=sum(len(x) for x, _, _ in paired),
                         families=dict(Counter(t["family"] for meta, x, y in data for t in meta["tasks"])))
    coverage._write(DEST / "fit.json", dict(models=fitted, counts=count, config_sha256=cfg["sha256"],
        workers_seconds=sum(meta["worker_seconds"] for meta, _, _ in data), elapsed_s=perf_counter()-clock,
        training_sha256={str(file_for(case)): base.file_hash(file_for(case)) for case in prior["train"]}))
    print(count, flush=True)


def evaluate():
    prior, cfg = configuration()
    fit = base.read(DEST / "fit.json")
    models = {k: SidechainRegionProposer.from_state(value).ranker for k, value in fit["models"].items()}
    rows = []
    for case in prior["development"]:
        meta, x, metrics = load(case, cfg)
        tasks = meta["tasks"]
        legal = x[:, :, -1] == 0
        options = {}
        for method, model in models.items():
            expanded = ARMS[method][0]
            scores = model.predict(x if expanded else x[:, :meta["n_backbone"]])
            options[method] = scores.argmax(axis=1)
            if expanded:
                if not legal.any(axis=1).all():
                    raise ValueError("indirect control has an empty action set")
                options[method + "_indirect"] = np.where(legal, scores, -np.inf).argmax(axis=1)
        options["candidate_oracle"] = metrics[:, :, -1].argmin(axis=1)
        swap = {}
        for group in region_groups(tasks):
            swap.update(zip(group, group[1:] + group[:1], strict=True))
        for i, task in enumerate(tasks):
            ids = {name: int(options[name][i]) for name in EVAL_ARMS}
            wrong = {name: int(options[name][swap[i]]) for name in EVAL_ARMS if i in swap and name != "candidate_oracle"}
            admissible = {name: candidate for name, candidate in wrong.items()
                          if not name.endswith("_indirect") or legal[i, candidate]}
            # A wrong-task exact program can be excluded by the receiving task's restriction.
            for name in wrong.keys() - admissible.keys():
                source_scores = models[name.removesuffix("_indirect")].predict(x[swap[i]])
                admissible[name] = int(np.where(legal[i] & legal[swap[i]], source_scores, -np.inf).argmax())
            rows.append(dict(**{k: meta[k] for k in ("system", "track", "replica", "cluster")},
                family=task["family"], task_hash=task["hash"], swap_hash=tasks[swap[i]]["hash"] if i in swap else None,
                ids=ids, swapped_ids=admissible, direct={k: not bool(legal[i, j]) for k, j in ids.items()},
                scores={name: metrics[i, j].tolist() for name, j in ids.items()},
                swapped_scores={name: metrics[i, j].tolist() for name, j in admissible.items()},
                expanded_exact_available=bool(np.any(~legal[i])), backbone_exact_available=bool(np.any(~legal[i, :meta["n_backbone"]]))))
    path = DEST / "development_rows.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path, rows)
    coverage._write(DEST / "summary.json", dict(config_sha256=cfg["sha256"],
        fit_sha256=base.file_hash(DEST / "fit.json"), rows_sha256=base.file_hash(path), rows=len(rows),
        tracks=summarize(rows, cfg)))


def summarize(rows, cfg):
    result = {}
    for role in sorted({r["track"] for r in rows}):
        for family in base.FAMILIES:
            group = [r for r in rows if r["track"] == role and r["family"] == family]
            by_cluster = defaultdict(list)
            for r in group:
                by_cluster[r["cluster"]].append(r)
            positions = np.random.default_rng(cfg["seed"]).integers(
                len(by_cluster), size=(cfg["bootstrap_samples"], len(by_cluster)))

            def estimates(scores, weights):
                scores = np.asarray(scores)
                return dict(mean=scores.mean(axis=0).tolist(),
                            ci95=np.quantile(scores[weights].mean(axis=1), [.025, .975], axis=0).T.tolist())

            means = {key: np.array([np.mean([r["scores"][key] for r in g], axis=0)
                                    for g in by_cluster.values()]) for key in EVAL_ARMS}
            comparisons = {f"{a}_minus_{b}": estimates(means[a]-means[b], positions) for a, b in
                [("expanded", "backbone"), ("expanded_matched", "expanded"), ("expanded_matched", "backbone"),
                 ("backbone_matched", "backbone"), ("expanded_matched_indirect", "expanded_indirect")]}
            swappable = [[r for r in g if r["swapped_scores"]] for g in by_cluster.values()]
            swappable = [g for g in swappable if g]
            if swappable:
                indices = np.random.default_rng(cfg["seed"]).integers(
                    len(swappable), size=(cfg["bootstrap_samples"], len(swappable)))
                swaps = {key: estimates([np.mean([np.asarray(r["scores"][key])-r["swapped_scores"][key]
                          for r in g], axis=0) for g in swappable], indices)
                         for key in EVAL_ARMS if key != "candidate_oracle"}
            else:
                swaps = {}
            result[role + "/" + family] = dict(tasks=len(group), clusters=len(by_cluster), fields=FIELDS,
                means={key: value.mean(axis=0).tolist() for key, value in means.items()}, paired=comparisons,
                region_correct_minus_swapped=swaps, swap_tasks=sum(map(len, swappable)),
                direct_selected={key: sum(r["direct"][key] for r in group) for key in EVAL_ARMS},
                direct_available=dict(expanded=sum(r["expanded_exact_available"] for r in group),
                                      backbone=sum(r["backbone_exact_available"] for r in group)))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train_measure", "fit", "development_measure", "evaluate"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    try:
        if args.stage in ("train_measure", "development_measure"):
            collect(args.stage.split("_", 1)[0], args.workers)
        else:
            {"freeze": freeze, "fit": fit, "evaluate": evaluate}[args.stage]()
    except Exception:
        log = DEST / (args.stage + ".failure.json")
        if not log.exists():
            coverage._write(log, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
