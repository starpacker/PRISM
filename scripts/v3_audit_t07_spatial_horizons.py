"""Test whether residue positions help predict the future T07 physical coordinate."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from scripts import v3_audit_t07_spatial_memory as spatial


DEST = spatial.DEST.with_name("mdcath_v3_t07_spatial_horizons_v1")
CONFIG, LABELS, PRED, RAW, SUMMARY, AUDIT = (DEST / f for f in
    ("config.json", "future_bins.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
read, readz, write, digest = spatial.read, spatial.readz, spatial.write, spatial.digest
ARMS = ("target_h3", "spatial", "swap", "swap_refit")
LEADS = (1, 4, 8)
EDGES = (1e-12, .125, .25, .5, .75)


def freeze():
    cfg, _, _ = spatial.registered()
    files = [spatial.CONFIG, spatial.PREFIX, Path(__file__), *map(Path, cfg["sources"])]
    write(CONFIG, dict(commit=spatial.origin.prior.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        folds=cfg["sequence_folds"], temperatures=cfg["temperatures"], seed=cfg["seed"], draws=cfg["bootstrap_draws"],
        leads_ns=LEADS, bins=EDGES, floor=1e-7, ridge_c=.25,
        design="Use the same 21,596 native R1 risk windows and previously frozen prefixes. At each fixed lead in ns, "
               "score a six-class distribution over the future value of the unchanged regional DSSP loss. Compare "
               "H3 to H3 plus the four latest addressable spatial statistics. The physical probe state is "
               "24 or 56 bytes of float64 scalars.",
        comparison="Fit held-sequence quadratic multinomial probes with identical solver, normalization and regularization. "
                   "Use native residue ordering, a fixed-weight count-preserving address/correspondence intervention, "
                   "and a refitted intervention with the same estimator. Compare NLL in nats and multiclass Brier.",
        gate="A useful probe improvement requires >=0.01 nats point reduction in NLL vs H3 and refitted swap, "
             "interval excluding zero after balancing nine temperature-lead pairs, and consistent point direction in "
             "both training replicas. This diagnostic does not establish closure of a deployed layout.",
        scope="Train groups only. No dynamics, independent development or confirmation access.",
    ))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("physical forecast registration changed")
    return cfg


def future_case(job):
    cfg, protocol, case, item = job
    t07 = spatial.T07
    if protocol["stride_ns"] != 1.:
        raise ValueError("lead frames must match the registered one-nanosecond grid")
    regions = {q["query"]: q for q in case["queries"] if not q["heldout_query"]}
    starts = {(tr["temp"], tr["replica"], tr["query"]): np.array(tr["origins"], dtype=int) for tr in item["traces"]}
    result = []
    for source, native in t07.native_series(spatial.origin.root(), case, protocol):
        temp, replica = source["temperature_k"], source["replica"]
        for name, region in regions.items():
            sequence = t07.regional_loss(native, region).astype(float)
            locations = starts[temp, replica, name]
            if np.any(sequence[locations] >= t07.THRESHOLD):
                raise ValueError("native future evaluator received an ineligible initial state")
            leads = sequence[locations[:, None] + np.asarray(cfg["leads_ns"])]
            values = np.searchsorted(cfg["bins"], leads, side="right")
            result.extend(([case["cluster"], temp, replica, name, int(origin)], y.tolist())
                          for origin, y in zip(locations, values, strict=True))
    return result


def labels(workers):
    cfg = registered()
    spatial.committed(CONFIG)
    _, protocol, cases = spatial.registered()
    input_rows = {r["cluster"]: r for r in readz(spatial.PREFIX)["records"]}
    jobs = [(cfg, protocol, case, input_rows[case["cluster"]]) for case in cases]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future = [row for group in pool.map(future_case, jobs) for row in group]
    if len(future) != 21596 or len({tuple(key) for key, _ in future}) != len(future):
        raise ValueError("future probes do not exactly cover original T07 risk windows")
    spatial.seal_gzip(LABELS, dict(config=digest(CONFIG), rows=future, workers=workers, wall_s=perf_counter()-started))


def design(corpus, arm):
    if arm == "target_h3":
        return spatial.features(corpus, (3, 0, None))
    support = "swap" if arm.startswith("swap") else "main"
    return spatial.features(corpus, (3, len(spatial.ROLES), None), support)


def probabilities(model, values, cfg):
    order = model.classes_
    raw = np.full((len(values), len(cfg["bins"])+1), cfg["floor"])
    raw[:, order] += model.predict_proba(values)
    return raw / raw.sum(axis=1, keepdims=True)


def model_predictions(models, corpus, cfg):
    return {arm: np.stack([probabilities(model, design(corpus, arm), cfg)
                           for model in models["spatial" if arm == "swap" else arm]], axis=1)
            for arm in ARMS}


def fit_fold(job):
    cfg, temp, corpus, outcomes, held = job
    started = perf_counter()
    fit = spatial.origin.select_rows(corpus, cfg["folds"], set(range(5))-{held})
    test = spatial.origin.select_rows(corpus, cfg["folds"], {held})
    if set(fit["ids"]) != set(outcomes) or set(test["ids"]) & set(outcomes):
        raise ValueError("physical forecast saw a held sequence label")
    y = np.asarray([outcomes[k] for k in fit["ids"]])
    trained = {}
    for arm in ("target_h3", "spatial", "swap_refit"):
        x = design(fit, arm)
        trained[arm] = [make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                      LogisticRegression(C=cfg["ridge_c"], max_iter=500)).fit(x, y[:, i])
                        for i in range(len(cfg["leads_ns"]))]
    path = DEST / "models" / f"{temp}_fold{held}.joblib"
    joblib.dump(trained, path, compress=3)
    prediction = model_predictions(trained, test, cfg)
    return dict(temp=temp, fold=held, ids=test["ids"], fit_groups=sorted({k[0] for k in fit["ids"]}),
                model=str(path), model_sha256=digest(path), prediction={a: p.tolist() for a, p in prediction.items()},
                seconds=perf_counter()-started)


def predict(workers):
    cfg = registered()
    for path in (CONFIG, LABELS):
        spatial.committed(path)
    labels = readz(LABELS)
    if labels["config"] != digest(CONFIG):
        raise ValueError("wrong physical future source")
    outcomes = {tuple(key): y for key, y in labels["rows"]}
    prefixes = readz(spatial.PREFIX)["records"]
    data = {temp: spatial.assemble(prefixes, temp) for temp in cfg["temperatures"]}
    jobs = [(cfg, temp, corpus, {k: outcomes[k] for k in corpus["ids"] if cfg["folds"][k[0]] != held}, held)
            for temp, corpus in data.items() for held in range(5)]
    (DEST / "models").mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(fit_fold, jobs))
    spatial.seal_gzip(PRED, dict(config=digest(CONFIG), labels=digest(LABELS), folds=folds,
        workers=workers, wall_s=perf_counter()-started, worker_s=sum(fold["seconds"] for fold in folds)))


def risks(p, y):
    y_onehot = np.eye(p.shape[-1])[y]
    return -np.sum(y_onehot*np.log(p), axis=-1), np.sum((p-y_onehot)**2, axis=-1)


def summary(cfg, rows):
    result = {}
    for temp in cfg["temperatures"]:
        for replica in (None, 0, 1):
            window = [r for r in rows if r["key"][1] == temp and (replica is None or r["key"][2] == replica)]
            nll = spatial.origin.prior.equal_clusters((r["key"][0], [r["nll"][a] for a in ARMS]) for r in window)
            brier = spatial.origin.prior.equal_clusters((r["key"][0], [r["brier"][a] for a in ARMS]) for r in window)
            draws = np.random.default_rng(cfg["seed"]).integers(len(nll), size=(cfg["draws"], len(nll)))
            sampled = nll[draws].mean(1)
            means = nll.mean(0)
            for i, lead in enumerate(cfg["leads_ns"]):
                interval = 1-.05/(len(cfg["leads_ns"])*len(cfg["temperatures"])) if replica is None else .95
                alpha = (1-interval)/2
                contrasts = {arm: dict(delta=float(means[1,i]-means[j,i]),
                                       ci=np.quantile(sampled[:,1,i]-sampled[:,j,i], [alpha,1-alpha]).tolist())
                             for j, arm in enumerate(ARMS) if j != 1}
                tag = f"{temp}/{replica if replica is not None else 'pooled'}/{lead}ns"
                result[tag] = dict(windows=len(window), clusters=len(nll),
                    bins=np.bincount([r["outcomes"][i] for r in window], minlength=len(cfg["bins"])+1).tolist(),
                    nll=dict(zip(ARMS, means[:,i].tolist(), strict=True)), interval=interval,
                    brier=dict(zip(ARMS, brier.mean(0)[:,i].tolist(), strict=True)), spatial_minus=contrasts)
    return result


def score():
    cfg, predictions = registered(), readz(PRED)
    spatial.committed(PRED)
    if (predictions["config"], predictions["labels"]) != (digest(CONFIG), digest(LABELS)):
        raise ValueError("physical probability lineage changed")
    truth = {tuple(key): y for key, y in readz(LABELS)["rows"]}
    rows = []
    for fold in predictions["folds"]:
        ids = list(map(tuple, fold["ids"]))
        if any(cfg["folds"][key[0]] != fold["fold"] or key[0] in fold["fit_groups"] for key in ids):
            raise ValueError("invalid held sequence for physical score")
        y = np.asarray([truth.pop(k) for k in ids])
        nll, brier = {}, {}
        for a, p in fold["prediction"].items():
            nll[a], brier[a] = risks(np.asarray(p), y)
        rows.extend(dict(key=key, outcomes=y[i].tolist(), nll={a: nll[a][i].tolist() for a in ARMS},
                         brier={a: brier[a][i].tolist() for a in ARMS}) for i, key in enumerate(ids))
    if truth:
        raise ValueError("physical prediction coverage is incomplete")
    spatial.seal_gzip(RAW, rows)
    write(SUMMARY, dict(raw_sha256=digest(RAW), predictions_sha256=digest(PRED), windows=len(rows), tracks=summary(cfg, rows)))


def verify():
    cfg, predictions = registered(), readz(PRED)
    raw, aggregate = readz(RAW), read(SUMMARY)
    if (aggregate["raw_sha256"], aggregate["predictions_sha256"], aggregate["tracks"]) != (
            digest(RAW), digest(PRED), summary(cfg, raw)):
        raise ValueError("physical score aggregate did not replay")
    keyed = {tuple(r["key"]): r for r in raw}
    truth = {tuple(k): y for k, y in readz(LABELS)["rows"]}
    packed = readz(spatial.PREFIX)
    data = {temp: spatial.assemble(packed["records"], temp) for temp in cfg["temperatures"]}
    count = 0
    for f in predictions["folds"]:
        model = Path(f["model"])
        if digest(model) != f["model_sha256"]:
            raise ValueError("physical probe checkpoint changed")
        test = spatial.origin.select_rows(data[f["temp"]], cfg["folds"], {f["fold"]})
        if test["ids"] != list(map(tuple, f["ids"])):
            raise ValueError("physical probe assessment identities changed")
        y = np.asarray([truth.pop(k) for k in test["ids"]])
        for a, probability in model_predictions(joblib.load(model), test, cfg).items():
            np.testing.assert_array_equal(probability, f["prediction"][a])
            nll, brier = risks(probability, y)
            np.testing.assert_array_equal(nll, [keyed[key]["nll"][a] for key in test["ids"]])
            np.testing.assert_array_equal(brier, [keyed[key]["brier"][a] for key in test["ids"]])
            count += probability.size
    if truth:
        raise ValueError("physical probabilities did not fully replay")
    write(AUDIT, dict(windows=len(keyed), exact_probability_replays=count, exact=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "labels", "predict", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("labels", "predict"):
        {"labels": labels, "predict": predict}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score, "verify": verify}[args.stage]()
