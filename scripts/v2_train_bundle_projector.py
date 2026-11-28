"""Fit and audit v2.0 BUNDLE actions using the frozen, physical R1 rollout archive."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2.bundle_projector import bundle_features, choose_bundle
from prism.v2.context_projector import GainRanker
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_second_add as archive
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_open_relational_projector as native
from scripts import v2_train_progressive_projector as greedy

DEST = native.OUT.parent / "atlas_bundle_projector_v1"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_files():
    fit = json.loads((native.OUT / "fit.json").read_text())
    jobs = {native.OUT / "jobs" / name: h for name, h in fit["job_sha256"].items()}
    if len(jobs) != 30 or any(digest(path) != h for path, h in jobs.items()):
        raise ValueError("BUNDLE requires the original 30 physical R1 archives")
    paths = [Path(__file__), Path("prism/v2/bundle_projector.py"),
             Path("prism/v2/progressive_projector.py"), Path(greedy.__file__),
             native.OUT / "config.json", native.OUT / "fit.json"]
    return {str(path.resolve().relative_to(coverage.ROOT)): digest(path) for path in [*paths, *jobs]}


def freeze():
    DEST.mkdir(exist_ok=False)
    config = dict(schema="prism-bounded-physical-bundle-v1", sources=source_files(),
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  data="Existing ATLAS R1 fold-excluded rollout archives only: 30 sources, 687 task windows.",
                  label="Use the original physical proper score for each already-scored pair. Joint utility = STOP loss minus pair loss. Keep the original mapping and history allocation.",
                  normalization="Family STOP scale computed solely on the fitting critic clusters at each nested split.",
                  gate_grid=list(greedy.GRID),
                  measures="Paired balanced score: BUNDLE policy minus greedy ADD/STOP and versus target history. Report per task and R1 canonical cluster bootstrap, plus action counts.",
                  fallback="Retain greedy choice when the strongest supported pair fails the BUNDLE threshold or has lower estimated gain. Tie goes to greedy.",
                  qualification="R1 critic diagnostic. Archived dynamics for a fitting row excluded its own fold, but may have trained on another held critic fold. No independent development or test trajectories ingested.",
                  bootstrap_seed=controls.BOOTSTRAP_SEED, bootstrap_draws=5000)
    coverage._write(DEST / "config.json", config)


def pair_edges(record):
    starts = {edge["destination"]: edge for edge in record["features"] if edge["stage"] == 0}
    return [(edge["destination"], edge["signature"],
             bundle_features(starts[edge["source"]]["features"], edge["features"]))
            for edge in record["features"] if edge["stage"] == 1]


def normalize(records):
    by_family = defaultdict(list)
    for record in records:
        by_family[record["identity"]["family"]].append(record)
    scales = {family: max(float(np.average([r["loss"]["target"] for r in group],
                                           weights=greedy.weights(group))), 1e-12)
              for family, group in by_family.items()}
    return scales, [dict(r, features=[dict(edge, gain=edge["raw_gain"] / scales[r["identity"]["family"]])
                                    for edge in r["features"]]) for r in records]


def fit_critics(records):
    scales, normalized = normalize(records)
    greedy_state = native.versioned(greedy.fit(normalized))
    support = defaultdict(set)
    for record in records:
        for _, key, _ in record["pairs"]:
            support[key].add(record["identity"]["cluster"])
    counts = {key: len(groups) for key, groups in support.items() if len(groups) >= greedy.MIN_CLUSTERS}
    features, gains, weights = [], [], []
    for record, weight in zip(records, greedy.weights(records), strict=True):
        scale = scales[record["identity"]["family"]]
        pairs = [(route, x) for route, key, x in record["pairs"] if key in counts]
        for route, x in pairs:
            features.append(x)
            gains.append((record["loss"]["target"] - record["loss"][route]) / scale)
            weights.append(weight / len(pairs))
    ranker = (GainRanker.fit(np.stack(features), np.asarray(gains), np.asarray(weights),
                             ridge=context.GAIN_RIDGE) if features else None)
    return greedy_state, ranker, counts, scales


def predict(records, fitted):
    greedy_state, ranker, support, _ = fitted
    for record, estimated in greedy.predict(records, greedy_state):
        options = [(route, x) for route, key, x in record["pairs"] if key in support]
        gains = (dict(zip((route for route, _ in options),
                          ranker.predict(np.stack([x for _, x in options])).tolist(), strict=True))
                 if options else {})
        yield record, estimated, gains


def decision(estimated, pairs, greedy_thresholds, bundle_threshold):
    selected, steps = greedy.route(estimated, greedy_thresholds)
    prior = ["target", *steps]
    gain = sum(estimated[a, b] for a, b in zip(prior[:-1], prior[1:], strict=True))
    bundle = choose_bundle(pairs, greedy_gain=gain, threshold=bundle_threshold)
    return selected, bundle if bundle is not None else selected


def split(records):
    for fold in sorted({r["fold"] for r in records}):
        yield fold, [r for r in records if r["fold"] != fold], [r for r in records if r["fold"] == fold]


def calibrate(records):
    inner = []
    for _, train, held in split(records):
        models = fit_critics(train)
        for row, g, b in predict(held, models):
            inner.append((row, g, b, models[3][row["identity"]["family"]]))
    weights = greedy.weights([r for r, _, _, _ in inner])
    scaled_loss = [(dict(r, loss={k: v / scale for k, v in r["loss"].items()}), g)
                   for r, g, _, scale in inner]
    per_family_unit = {r["identity"]["family"]: 1. for r, _, _, _ in inner}
    thresholds, _ = greedy.calibrated(scaled_loss, per_family_unit)
    grid = []
    for threshold in greedy.GRID:
        names = [decision(g, b, thresholds, threshold) for r, g, b, _ in inner]
        losses = [r["loss"][name] / scale for (r, _, _, scale), (_, name) in zip(inner, names, strict=True)]
        changes = sum(a != b for a, b in names)
        grid.append(dict(threshold=threshold, loss=float(np.average(losses, weights=weights)), bundles=changes))
    best = min(grid, key=lambda row: (row["loss"], row["bundles"], -row["threshold"]))
    return thresholds, best["threshold"], grid


def score(records, config):
    report = {}
    for family in sorted({r["identity"]["family"] for r in records}):
        rows = [r for r in records if r["identity"]["family"] == family]
        clusters = sorted({r["identity"]["cluster"] for r in rows})
        metrics = dict(windows=len(rows), clusters=len(clusters), decisions=dict(Counter(r["length"] for r in rows)),
                       bundles=sum(r["choices"]["greedy"] != r["choices"]["bundle"] for r in rows))
        samples = np.random.default_rng(config["bootstrap_seed"]).integers(len(clusters),
                     size=(config["bootstrap_draws"], len(clusters)))
        means = {arm: np.array([np.mean([r["scores"][arm] for r in rows if r["identity"]["cluster"] == c])
                               for c in clusters]) for arm in rows[0]["scores"]}
        metrics["scores"] = {arm: float(values.mean()) for arm, values in means.items()}
        for baseline in ("greedy", "stop"):
            delta = means["bundle"] - means[baseline]
            metrics["bundle_minus_" + baseline] = dict(mean=float(delta.mean()),
                ci95=np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist())
        report[family] = metrics
    return report


def train():
    started = perf_counter()
    config_path = DEST / "config.json"
    cfg = json.loads(config_path.read_text())
    if cfg["sources"] != source_files() or (DEST / "fit.json").exists():
        raise ValueError("BUNDLE source differs from the frozen experiment")
    files = sorted((native.OUT / "jobs").glob("*.json.gz"))
    records = [r for path in files for r in archive.read_gzip(path)["rows"]]
    for row in records:
        row["pairs"] = pair_edges(row)
    if len(records) != 687 or len({r["identity"]["cluster"] for r in records}) != 22:
        raise ValueError("unexpected ATLAS R1 risk set")
    results, calibration = [], {}
    for fold, other, held in split(records):
        models = fit_critics(other)
        gcut, bcut, grid = calibrate(other)
        calibration[str(fold)] = dict(greedy=gcut, bundle=bcut, grid=grid)
        for r, g, b in predict(held, models):
            gpath, bpath = decision(g, b, gcut, bcut)
            _, raw = decision(g, b, gcut, 0.)
            chosen = dict(greedy=gpath, bundle=bpath, raw_bundle=raw, stop="target")
            results.append(dict(identity=r["identity"], fold=fold, choices=chosen,
                                scores={arm: r["loss"][path] for arm, path in chosen.items()},
                                length=0 if bpath == "target" else bpath.count("+") + 1,
                                supported_pairs=len(b), greedy_thresholds=gcut, bundle_threshold=bcut))
    policy, ranker, support, scales = fit_critics(records)
    policy["thresholds"], threshold, grid = calibrate(records)
    serial = (dict(mean=ranker.mean.tolist(), scale=ranker.scale.tolist(), coef=ranker.coef.tolist(),
                   intercept=ranker.intercept) if ranker is not None else None)
    native.writez(DEST / "r1_critic_oof.json.gz", results)
    coverage._write(DEST / "fit.json", dict(config_sha256=digest(config_path), policy=policy,
        bundle=dict(support=support, ranker=serial, threshold=threshold), loss_scales=scales,
        calibration_grid=grid, outer_calibration=calibration))
    coverage._write(DEST / "summary.json", dict(by_family=score(results, cfg), rows=len(results),
        pair_programs=sum(len(r["pairs"]) for r in records), supported_patterns=len(support),
        seconds=perf_counter() - started, fit_sha256=digest(DEST / "fit.json"),
        scores_sha256=digest(DEST / "r1_critic_oof.json.gz"), original_seed_contract=native.DRAWS))
    print(json.dumps(json.loads((DEST / "summary.json").read_text()), indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else train)()
