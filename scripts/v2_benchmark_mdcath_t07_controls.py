"""Score causal regional DSSP histories against the frozen mdCATH T07 development benchmark."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.dynamics import TokenDynamics, generate_batch
from scripts import v2_benchmark_atlas_controls as scoring
from scripts import v2_benchmark_mdcath_t07 as coverage


COVERAGE_CONFIG = coverage.DEST / "mdcath_t07_coverage_v2_config.json"
COVERAGE_RESULT = coverage.DEST / "mdcath_t07_coverage_v2_raw.json"
PARENT_HASHES = ("088e1a2f3b75d8f8e1612cfe0afcf7a3bcd1c563fb98312f1278a32e80407a62",
                 "770c02eacb7a38184b23d957e89a4e1e050419c8f5d698838ddb244269a2fef5")
IDENTITY = ("track", "cluster", "system", "temperature_k", "replica")
DEVELOPMENT = "validation_protein"
LAGS = (1, 3)
SEEDS = scoring.SEEDS
SAMPLES = scoring.ROLLOUT_SAMPLES
RIDGE = scoring.RIDGE
HGB = dict(max_iter=128, learning_rate=.07, max_leaf_nodes=15, min_samples_leaf=20,
           l2_regularization=1.0, early_stopping=False, random_state=20261204)


def load_inputs():
    paths = (COVERAGE_CONFIG, COVERAGE_RESULT)
    hashes = tuple(coverage._digest(path) for path in paths)
    protocol, registered = (json.loads(path.read_bytes()) for path in paths)
    _, _, label_hashes = coverage._load_parent()
    if (hashes != PARENT_HASHES or registered["config_sha256"] != hashes[0]
            or registered["failures"] or registered["freeze_failures"]
            or protocol["parent"]["source_sha256"] != label_hashes
            or protocol["parent"]["canonical_sha256"] != coverage._digest(coverage.CANONICAL)
            or protocol["schema"] != coverage.SCHEMA or protocol["metric"] != "window Brier"
            or protocol["label"]["threshold"] != coverage.THRESHOLD
            or protocol["label"]["dwell_frames"] != coverage.DWELL):
        raise ValueError("frozen T07 coverage, labels or canonical split changed")
    groups = {role: set(ids) for role, ids in protocol["groups"].items()}
    if set(groups) != {"train", DEVELOPMENT} or groups["train"] & groups[DEVELOPMENT]:
        raise ValueError("the frozen T07 sequence groups must be disjoint train and development")
    for domain in protocol["domains"]:
        if domain["cluster"] not in groups[domain["track"]]:
            raise ValueError("a T07 domain changed split")
    return protocol, registered, {str(p.relative_to(coverage.ROOT)): h for p, h in zip(paths, hashes, strict=True)}


def encode_loss(loss, region_size):
    """Use a half-count logit while retaining the original discrete count support."""
    loss = np.asarray(loss, dtype=float)
    counts = loss * region_size
    rounded = np.rint(counts)
    if (region_size < 1 or not np.isfinite(loss).all() or np.any((loss < 0) | (loss > 1))
            or not np.allclose(counts, rounded, rtol=0., atol=8 * np.finfo(np.float32).eps * region_size)):
        raise ValueError("observed fractions are not valid residue counts")
    return np.log(rounded + .5) - np.log(region_size - rounded + .5)


def event_probabilities(paths, region_size):
    if paths.ndim != 4 or paths.shape[-1] != 1 or not np.isfinite(paths).all():
        raise ValueError("expected finite univariate regional rollout paths")
    counts = np.rint(expit(paths[..., 0]) * (region_size + 1) - .5)
    frames = counts / region_size >= coverage.THRESHOLD
    hits = sliding_window_view(frames, coverage.DWELL, axis=-1).all(axis=-1).any(axis=-1)
    return hits.mean(axis=-1)


def pair_windows(values, starts, expected, *, width, horizon):
    if any(origin < width - 1 for origin in starts):
        raise ValueError("a registered origin has incomplete observed history")
    labels = coverage.event_labels(values, starts, horizon)
    if any(expected[name] != payload for name, payload in labels.items()):
        raise ValueError("regional T07 risk set or event onset changed")
    origins = np.asarray(labels["eligible_origins"], dtype=int)
    indices = origins[:, None] - width + 1 + np.arange(width)
    history = values[indices]
    onset = dict(labels["positive_onset_frames"])
    return origins, history, [onset.get(origin) for origin in origins]


def cases(root, protocol, registered, *, track, workers, timings):
    expected = {tuple(row[k] for k in IDENTITY): row for row in registered["rows"] if row["track"] == track}
    if len(expected) != sum(row["track"] == track for row in registered["rows"]):
        raise ValueError("duplicate T07 source identity")
    domains = [domain for domain in protocol["domains"] if domain["track"] == track]
    width, horizon = coverage.window_grid(protocol)

    def read(domain):
        started = perf_counter()
        sources = list(coverage.native_series(root, domain, protocol))
        return domain, sources, perf_counter() - started

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for domain, sources, duration in pool.map(read, domains):
            timings[f"{track}_file_read_worker_s"] += duration
            started = perf_counter()
            groups = [q for q in domain["queries"] if not q["heldout_query"]]
            output = []
            for source, dssp in sources:
                previous = expected.pop(tuple(source[k] for k in IDENTITY))
                if any(previous[field] != value for field, value in source.items()):
                    raise ValueError("frozen T07 trajectory metadata changed")
                starts = coverage.origin_grid(protocol, track, len(dssp))
                for region, prior in zip(groups, previous["queries"], strict=True):
                    if (prior["query"], prior["code"], prior["candidate_origins"]) != (
                            region["query"], region["code"], len(starts)):
                        raise ValueError("frozen T07 queries or origins changed")
                    values = coverage.regional_loss(dssp, region)
                    windows = pair_windows(values, starts, prior, width=width, horizon=horizon)
                    output.append((source, region, values, np.asarray(starts), windows))
            timings[f"{track}_projection_label_pair_s"] += perf_counter() - started
            yield from output
    if expected:
        raise ValueError(f"{len(expected)} frozen T07 source rows were missed")


def direct_features(history, size, code, lag):
    static = np.broadcast_to((np.log(size), float(code == "H")), (len(history), 2))
    return np.concatenate((history[:, -lag:], static), axis=1)


def fit_models(examples, width, timings):
    blocks, candidates, outcomes = defaultdict(list), defaultdict(list), defaultdict(list)
    for source, region, values, starts, (_, history, onsets) in examples:
        if source["track"] != "train":
            raise ValueError("T07 fits may only use training series")
        temp, code, size = source["temperature_k"], region["code"], len(region["residues"])
        z = encode_loss(values, size)
        indices = starts[:, None] - width + 1 + np.arange(width + 1)
        blocks[temp, code].append(z[indices, None])
        candidates[temp].append(direct_features(history, size, code, width))
        outcomes[temp, code].extend(o is not None for o in onsets)
        outcomes[temp].extend(o is not None for o in onsets)

    rollout, direct, climatology, counts = {}, {}, {}, {}
    for (temp, code), samples in sorted(blocks.items()):
        block = np.concatenate(samples)
        for lag in LAGS:
            tick = perf_counter()
            rollout[temp, code, lag] = TokenDynamics.fit(block[:, -lag-1:-1], block[:, -1:], ridge=RIDGE)
            timings[f"fit_var{lag}_s"] += perf_counter() - tick
        climatology[temp, code] = float(np.mean(outcomes[temp, code]))
        counts[f"var:{temp}:{code}"] = len(block)
    for temp, samples in sorted(candidates.items()):
        features = np.concatenate(samples)
        target = np.asarray(outcomes[temp], dtype=bool)
        if len(np.unique(target)) != 2:
            raise ValueError("a direct T07 training stratum lacks one event class")
        for lag in LAGS:
            tick = perf_counter()
            direct[temp, lag] = HistGradientBoostingClassifier(**HGB).fit(features[:, -(lag + 2):], target)
            timings[f"fit_hgb{lag}_s"] += perf_counter() - tick
        counts[f"direct:{temp}"] = len(target)
    return rollout, direct, climatology, counts


def forecast(history, size, code, temp, window_keys, *, horizon, rollout, direct, climatology, timings):
    """Forecast from regional prefix counts and known region/temperature only."""
    tick = perf_counter()
    encoded = encode_loss(history, size)[..., None]
    keys = [int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], "little") for key in window_keys]
    timings["prepare_inference_s"] += perf_counter() - tick
    probabilities = defaultdict(list)
    for seed in SEEDS:
        tick = perf_counter()
        noise = np.stack([np.random.default_rng(np.random.SeedSequence([seed, k])).normal(
            size=(horizon, SAMPLES, 1)) for k in keys]).swapaxes(1, 2)
        timings["innovations_s"] += perf_counter() - tick
        for lag in LAGS:
            tick = perf_counter()
            paths = generate_batch(rollout[temp, code, lag], encoded[:, -lag:], noise)
            probabilities[f"target_var{lag}"].append(event_probabilities(paths, size))
            timings[f"rollout_readout_var{lag}_s"] += perf_counter() - tick
    for lag in LAGS:
        tick = perf_counter()
        probability = direct[temp, lag].predict_proba(direct_features(history, size, code, lag))[:, 1]
        probabilities[f"direct_hgb{lag}"] = [probability]
        timings[f"infer_hgb{lag}_s"] += perf_counter() - tick
    probabilities["no_transition"] = [np.zeros(len(history))]
    probabilities["train_climatology"] = [np.full(len(history), climatology[temp, code])]
    return {name: np.stack(values, axis=1) for name, values in probabilities.items()}


def evaluate(examples, horizon, rollout, direct, climatology, timings):
    rows = []
    for source, region, _, _, (origins, history, onsets) in examples:
        if not len(origins):
            continue
        if source["track"] != DEVELOPMENT:
            raise ValueError("T07 evaluation must use the frozen development role")
        key = tuple(source[k] for k in IDENTITY)
        windows = [(*key, region["query"], int(origin)) for origin in origins]
        predictions = forecast(history, len(region["residues"]), region["code"], source["temperature_k"],
                               windows, horizon=horizon, rollout=rollout, direct=direct,
                               climatology=climatology, timings=timings)
        for i, (origin, onset) in enumerate(zip(origins, onsets, strict=True)):
            truth = onset is not None
            rows.append(dict({k: source[k] for k in IDENTITY}, query=region["query"], family="T07",
                             kind=region["code"], region_size=len(region["residues"]), origin=int(origin),
                             history=history[i].tolist(), event_lead=None if onset is None else int(onset - origin),
                             scores={k: float(np.mean((p[i] - truth)**2)) for k, p in predictions.items()},
                             probabilities={k: p[i].tolist() for k, p in predictions.items()}))
    return rows


def summarize(rows, archive_summary, temperatures):
    rng = np.random.default_rng(scoring.BOOTSTRAP_SEED)
    summary = {}
    for temp in temperatures:
        subset = [row for row in rows if row["temperature_k"] == temp]
        registered = archive_summary[f"{DEVELOPMENT}:{temp}:all"]
        if (len(subset) != registered["eligible_query_windows"]
                or sum(row["event_lead"] is not None for row in subset) != registered["positive_query_windows"]):
            raise ValueError("T07 scores and registered denominators disagree")
        arms = scoring.summarize(subset)[DEVELOPMENT]
        cluster_scores = {k: np.asarray(v["cluster_scores"]) for k, v in arms["T07"].items()}
        n = len(cluster_scores["train_climatology"])
        draws = rng.integers(n, size=(5000, n))
        contrasts = {}
        pairs = [(arm, "train_climatology") for arm in ("target_var3", "direct_hgb3")]
        pairs += [("target_var3", "target_var1"), ("direct_hgb3", "direct_hgb1"), ("target_var3", "direct_hgb3")]
        for method, other in pairs:
            delta = cluster_scores[method] - cluster_scores[other]
            contrasts[f"{method}-{other}"] = dict(mean=float(delta.mean()),
                ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
        summary[str(temp)] = dict(coverage=registered, scores=arms, paired=contrasts)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(suffix) for name, suffix in (
        ("config", ".config.json"), ("fit", ".fit.json"), ("direct", ".direct.joblib"),
        ("raw", ".raw.json.gz"), ("summary", ".summary.json"), ("failure", ".failure.json"),
    )}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    protocol, registered, parents = load_inputs()
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    width, horizon = coverage.window_grid(protocol)
    names = ("scripts/v2_benchmark_mdcath_t07_controls.py", "scripts/v2_benchmark_mdcath_t07.py",
             "scripts/v2_benchmark_atlas_controls.py", "scripts/v2_benchmark_task_coverage.py",
             "prism/v2/dynamics.py", "prism/data.py", "prism/instability_data.py")
    config = dict(schema="prism-mdcath-t07-controls-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={n: coverage._digest(coverage.ROOT / n) for n in names},
        scope="frozen T07 unseen development domains; no independent-replica or confirmation evaluation",
        metric="registered onset probability Brier with a >=0.25 three-frame dwell",
        history_frames=width, history_ns=protocol["history_ns"], stride_ns=protocol["stride_ns"],
        horizon_frames=horizon, horizon_ns=protocol["horizon_ns"], temperatures=protocol["temperatures"],
        lags=LAGS, ridge=RIDGE, seeds=SEEDS, samples_per_seed=SAMPLES, workers=args.workers,
        dynamic_fit="all complete frozen train origins, Gaussian VAR by temperature and static DSSP class",
        dynamic_value="half-count logit of lost residue count, decoded to the nearest legal count",
        direct_fit="eligible training windows only, per temperature; history, static class and log region length",
        climatology_fit="eligible training windows per temperature and static class", direct_hgb=HGB,
        bootstrap_seed=scoring.BOOTSTRAP_SEED)
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    timings = defaultdict(float)
    start = perf_counter()
    try:
        train = cases(root, protocol, registered, track="train", workers=args.workers, timings=timings)
        rollout, direct, climatology, train_counts = fit_models(train, width, timings)
        print("frozen T07 training complete", train_counts, flush=True)
        dev = cases(root, protocol, registered, track=DEVELOPMENT, workers=args.workers, timings=timings)
        rows = evaluate(dev, horizon, rollout, direct, climatology, timings)
        summary = summarize(rows, registered["summary"], protocol["temperatures"])
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(),
                                             elapsed_s=perf_counter() - start, timings_s=dict(timings)))
        raise
    joblib.dump(direct, paths["direct"], compress=3)
    latent = {f"{temp}:{code}:{lag}": {k: v.tolist() if isinstance(v, np.ndarray) else v
                                       for k, v in vars(model).items()}
              for (temp, code, lag), model in rollout.items()}
    coverage._write(paths["fit"], dict(config_sha256=digest, train_counts=train_counts, dynamics=latent,
        direct_sha256=coverage._digest(paths["direct"]),
        train_climatology={f"{temp}:{code}": rate for (temp, code), rate in climatology.items()}))
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
            writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())
    coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]),
        raw_sha256=coverage._digest(paths["raw"]), failures=[], elapsed_s=perf_counter() - start,
        timings_s=dict(timings), by_temperature=summary))
    for temp, group in summary.items():
        print(temp, {k: round(v["macro_score"], 6) for k, v in group["scores"]["T07"].items()})


if __name__ == "__main__":
    main()
