"""Fit separate within-operator and cross-fitted operator heads on ATLAS R1 only."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.context_projector import GainRanker
from prism.v2.sidechain_proposer import fit_region_ranker
from prism.v3 import factorized_auxiliary as factor
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts import v3_atlas_conditional_auxiliary_t04 as contacts
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_factorized_auxiliary_v1")
CONFIG = DEST / "config.json"
MODEL = DEST / "fit.json"
UTILITY = parent.DEST / "r1_probe.json.gz"
MODES = ("attention", "pooled", "blind")


def freeze():
    """Freeze group folds and utility archive before new learning or prediction."""
    prior, roster = parent.registered()
    cases = roster["train"]
    clusters = sorted({c["cluster"] for c in cases}, key=lambda c: parent.seed_for(c, 20261207))
    if len(clusters) != 120 or any(c["track"] != "train" or c["replica"] != 1 for c in cases):
        raise ValueError("unexpected native R1 cohort")
    sources = [Path(__file__).resolve().relative_to(Path.cwd()), Path("prism/v3/factorized_auxiliary.py"),
               Path("scripts/v3_score_factorized_auxiliary.py"), UTILITY, parent.CONFIG,
               parent.DEST / "fit.json", parent.DEST / "dynamics.json",
               contacts.CONFIG, parent.SITE_REGISTRY, Path("scripts/v3_atlas_conditional_auxiliary_t04.py"),
               Path("scripts/v3_atlas_conditional_auxiliary.py")]
    parent.coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(p): parent.base.file_hash(p) for p in sources},
        seed=20261207, folds={c: i % 5 for i, c in enumerate(clusters)},
        region_ridge=.05, operator_ridge=.08, modes=MODES, kinds=factor.OPERATORS,
        phases=["within-type region operator centred observed Brier", "one held-cluster offer per type",
                "fit between-type rank on the selected offers' measured R1 risk"],
        weighting="Equal task family then cluster then query; equal candidate weight per legal operator.",
        fixed_type="Choose a task-family type on R1 using equal cluster means of held-fold region offers.",
        target_budget="Identical task-specific target H3, H3 plus one auxiliary vs target H4. 0.1 ns grid, 5 ns.",
        source_contract="Reuse R1 chronological auxiliary utility archive; recompute all descriptors from "
                        "the first 21 native training frames and static references. Selection and kernel "
                        "perform no held-data fitting.",
        outcomes=dict(T03=prior["labels_sha256"], T04=parent.base.read(contacts.CONFIG)["outcomes_git_blobs"]),
        held_counts=dict(T03=2961, T04=4943), observed_frames=21,
        scope="Native ATLAS development, unseen clusters and independent R2/R3. Confirmation and test untouched.",
    ))


def registered():
    cfg = parent.base.read(CONFIG)
    if any(parent.base.file_hash(Path(path)) != digest for path, digest in cfg["source_sha256"].items()):
        raise ValueError("a frozen factorized source changed")
    return cfg


@dataclass(frozen=True)
class TrainingQuery:
    cluster: str
    family: str
    task: str
    operators: tuple
    matrices: dict
    risks: np.ndarray
    baseline: float
    candidate_ids: np.ndarray


def get_case(argument):
    case, measured = argument
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("selector training is R1 only")
    start = perf_counter()
    root = parent.deploy.source_root()
    replica, stride = parent.base.kernel.geometry(root, case)
    prefix = atlas.build_structure(replica, np.arange(parent.CFG["observed_frames"]) * stride)
    reference = replace(prefix, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = parent.raw_tasks(root, case, train=True)
    candidates, kinds, values, refs, targets = parent.physical_tables(reference, prefix, tasks)
    context = parent.static_context(reference, tasks, candidates, kinds)
    by_id = {row["task"]: row for row in measured["probes"]}
    queries = []
    for (family, task), ctx, (target, _) in zip(tasks, context, targets, strict=True):
        if task.hash not in by_id:
            continue
        row = by_id[task.hash]
        features, mask = parent.features(task, target, values, kinds, refs, ctx)
        if row["family"] != family or not np.array_equal(np.flatnonzero(mask), row["eligible"]):
            raise ValueError(f"{case['system']} no longer matches its archived candidate identities")
        risks = np.asarray(row["risk"])
        if len(risks) != mask.sum() or not np.isfinite(risks).all():
            raise ValueError("nonfinite or unaligned candidate utility")
        queries.append(TrainingQuery(case["cluster"], family, task.hash, tuple(np.asarray(kinds)[mask]),
            {key: value[mask] for key, value in features.items()}, risks, row["longer"], np.flatnonzero(mask)))
    if len(queries) != len(by_id) or parent.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("incomplete training rebind or native trajectory changed")
    return queries, perf_counter() - start


def query_weights(rows):
    count = Counter((row.cluster, row.family) for row in rows)
    groups = Counter(family for _, family in count)
    return np.asarray([1 / (count[row.cluster, row.family] * groups[row.family]) for row in rows])


def fit_regions(rows, mode, ridge):
    weights = query_weights(rows)
    collected = defaultdict(list)
    for row, weight in zip(rows, weights, strict=True):
        operators = np.asarray(row.operators)
        for kind in factor.OPERATORS:
            subset = operators == kind
            if np.sum(subset) >= 2:
                collected[kind].append((row.matrices[mode][subset], row.baseline - row.risks[subset], weight))
    return {kind: fit_region_ranker(collected[kind], [], match_weight=0., ridge=ridge)
            for kind in factor.OPERATORS}


def params(model):
    return {k: np.asarray(getattr(model, k)).tolist() for k in ("mean", "scale", "coef", "intercept")}


def restore(value):
    return GainRanker(*(np.asarray(value[k]) for k in ("mean", "scale", "coef")), float(value["intercept"]))


def train(workers):
    stamp = registered()
    cfg, roster = parent.registered()
    measured = {row["cluster"]: row for row in read_gzip(UTILITY)}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=parent.install, initargs=(cfg,)) as pool:
        parts = list(pool.map(get_case, ((case, measured[case["cluster"]]) for case in roster["train"])))
    data = [row for rows, _ in parts for row in rows]
    group_weight = {(r.cluster, r.task): w for r, w in zip(data, query_weights(data), strict=True)}
    model, archive = {}, []
    for mode in stamp["modes"]:
        offers = []
        for fold in range(5):
            fitted = fit_regions([r for r in data if stamp["folds"][r.cluster] != fold], mode, stamp["region_ridge"])
            for row in data:
                if stamp["folds"][row.cluster] != fold:
                    continue
                x = row.matrices[mode]
                proposed = factor.propose_regions(x, row.operators, np.ones(len(x), dtype=bool), fitted)
                kinds, design = factor.operator_rows(x, proposed)
                indices = np.array([proposed[kind].candidate for kind in kinds])
                offers.append((row, kinds, design, indices, fold))
        if len(offers) != len(data):
            raise ValueError("each query needs a single held-out region offer vector")
        entries = [(matrix, row.baseline - row.risks[indices], group_weight[row.cluster, row.task])
                   for row, _, matrix, indices, _ in offers if len(indices) > 1]
        operator = fit_region_ranker(entries, [], match_weight=0., ridge=stamp["operator_ridge"])
        native = fit_regions(data, mode, stamp["region_ridge"])
        fixed = {}
        for family in parent.FAMILIES:
            risks = defaultdict(lambda: defaultdict(list))
            for row, kinds, _, ids, _ in offers:
                if row.family == family:
                    for kind, index in zip(kinds, ids, strict=True):
                        risks[kind][row.cluster].append(row.risks[index]-row.baseline)
            fixed[family] = sorted(factor.OPERATORS, key=lambda k: (
                np.mean([np.mean(values) for values in risks[k].values()]) if risks[k] else np.inf, k))
        model[mode] = dict(regions={k: params(v) for k, v in native.items()}, operator=params(operator),
                           fixed_order=fixed)
        for row, kinds, _, ids, fold in offers:
            archive.append(dict(mode=mode, cluster=row.cluster, family=row.family, task=row.task,
                fold=fold, baseline=row.baseline, operators=list(kinds),
                candidate_indices=row.candidate_ids[ids].tolist(),
                risks=row.risks[ids].tolist()))
    path = DEST / "held_r1_offers.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path, archive)
    parent.coverage._write(MODEL, dict(config_sha256=parent.base.file_hash(CONFIG),
        held_r1_offers_sha256=parent.base.file_hash(path), models=model,
        training_queries=dict(Counter(r.family for r in data)), canonical_clusters=len(measured),
        candidates=sum(len(r.operators) for r in data), wall_seconds=perf_counter()-started,
        preparation_worker_seconds=sum(t for _,t in parts), failures=[]))
    print("R1 training",dict(Counter(r.family for r in data)),len(archive),"cross-fitted operator offer vectors",flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        train(args.workers)
