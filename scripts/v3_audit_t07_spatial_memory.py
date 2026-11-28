"""Group-held T07 probe of which residues lose structure at a fixed loss count."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v3.t07_spatial_memory import ROLES, spatial_layout, spatial_signals
from scripts import v3_audit_t07_geometry as origin
from scripts.v3_audit_t07_backbone import committed


DEST = origin.DEST.with_name("mdcath_v3_t07_spatial_memory_v1")
CONFIG, PREFIX, PRED, SCORE, SUMMARY, AUDIT = (DEST / name for name in
    ("config.json", "prefixes.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
MODELS = DEST / "models"
COMPACT = ((2, 1), (1, 2))
ARMS = ("target_h3", "target_tuned", "compact", "compact_swap", "compact_swap_refit",
        "intact", "intact_swap", "intact_swap_refit", "wide", "wide_swap")
PRIMARY = (("compact", "target_h3"), ("compact", "target_tuned"), ("compact", "compact_swap"),
           ("compact", "compact_swap_refit"), ("intact", "target_h3"), ("intact", "intact_swap"),
           ("intact", "intact_swap_refit"), ("wide", "target_h3"), ("wide", "wide_swap"))
T07 = origin.t07
read, readz, write, writez, digest = origin.native.read, origin.native.read_gzip, origin.write, origin.native.writez, origin.digest


def freeze():
    cfg, _, _ = origin.registered()
    files = [origin.CONFIG, Path(__file__), Path("prism/v3/t07_spatial_memory.py"), *map(Path, cfg["sources"])]
    cfg.update(commit=origin.prior.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        roles=ROLES, allocations=COMPACT, metric_comparisons=PRIMARY,
        design="Project within-region native DSSP deficits at the existing three observed times. Use two sector positions, "
               "the longest continuous loss run, signed sequence moment and same-residue loss retention as visibility probes. "
               "Fits and candidates are separate for each temperature. Retain all native risk windows.",
        comparisons="Compact 24-byte allocation selects one candidate and matched target history on an inner held fold. "
                    "Intact target H3 plus one latest geometric statistic is a 32-byte diagnostic. Wide H3 plus all four "
                    "latest stats is 56 bytes. Float64 accounting excludes common static region length and type. "
                    "Count-preserving controls vary the addressed subregion, sequence order or lagged correspondence. "
                    "Run both fixed-weight intervention and refitted control for compact and intact candidates.",
        decision="Within each temperature the main cohort contrast is compact versus tuned target history. Other contrasts "
                 "localize signal. For promotion require >=0.01 improvement and 98.33% paired interval below zero on the "
                 "pooled comparison, repeat improvement at both training replicas and compare refitted swap. "
                 "Any prefix with at least one observed deficit is a separate predeclared subgroup, scored descriptively.",
        validation="Representation only. No trajectory generation, external development or confirmation access.")
    write(CONFIG, cfg)


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != hashed for p, hashed in cfg["sources"].items()):
        raise ValueError("frozen spatial-memory protocol sources changed")
    return cfg, *origin.registered()[1:]


def query_seed(cfg, case, query):
    return int.from_bytes(sha256(f"{cfg['seed']}:{case['cluster']}:{query}".encode()).digest()[:8], "big")


def project_case(job):
    cfg, protocol, case = job
    started = perf_counter()
    path = origin.root() / case["file"]
    if T07._tag(path) != case["file_stat"]:
        raise ValueError("native mdCATH source changed")
    width, _ = T07.window_grid(protocol)
    if width != 3 or case["track"] != "train":
        raise ValueError("unexpected T07 observation contract")
    queries = [q for q in case["queries"] if not q["heldout_query"]]
    result, programs, frames_used = [], {}, 0
    with h5py.File(path, "r") as handle:
        domain = origin.md_group(handle)
        _, _, addresses = origin.ca_reference(domain, case)
        for q in queries:
            members = q["residues"]
            if [list(addresses[i]) for i in members] != q["pdb_residue_keys"] or not np.all(np.diff(members) == 1):
                raise ValueError("registered T07 addresses no longer bind a contiguous region")
            programs[q["query"]] = dict(addresses=q["pdb_residue_keys"],
                layout=spatial_layout(len(members), seed=query_seed(cfg, case, q["query"])),
                code=q["code"], residues=members)
        for temp in cfg["temperatures"]:
            for replica in case["replicas"]:
                series = domain[str(temp)][str(replica)]
                raw = series["dssp"]
                if raw.shape != (series.attrs["numFrames"], len(addresses)):
                    raise ValueError("native DSSP region ordering changed")
                n = min(protocol["max_frames"], len(raw))
                starts = np.array(T07.origin_grid(protocol, "train", n))
                prefixes = starts[:, None] - np.arange(width-1, -1, -1)
                authorized, inverse = np.unique(prefixes, return_inverse=True)
                frames_used += len(authorized)
                records = raw[authorized]
                if not np.isin(records, T07.DSSP_SYMBOLS).all():
                    raise ValueError("invalid DSSP in permitted prefix")
                frames = records.astype("S1")[inverse.reshape(prefixes.shape)]
                for q in queries:
                    state_codes = (b"H", b"G", b"I") if q["code"] == "H" else (b"E", b"B")
                    members = q["residues"]
                    loss = ~np.isin(frames[..., members], state_codes)
                    native = T07.regional_loss(records.astype("S1"), q)[inverse.reshape(prefixes.shape)]
                    if not np.array_equal(loss.mean(axis=-1).astype("float32"), native):
                        raise ValueError("binary field did not reproduce the native task coordinate")
                    keep = native[:, -1] < T07.THRESHOLD
                    actual, alternate = spatial_signals(loss[keep], programs[q["query"]]["layout"])
                    result.append(dict(temp=temp, replica=replica, query=q["query"], origins=starts[keep].tolist(),
                                       target=native[keep].tolist(), main=actual.tolist(), swap=alternate.tolist()))
    if T07._tag(path) != case["file_stat"]:
        raise ValueError("DSSP changed during read-only projection")
    return dict(cluster=case["cluster"], system=case["system"], programs=programs, traces=result,
                frames=frames_used, seconds=perf_counter()-started)


def extract(workers):
    cfg, protocol, cases = registered()
    started = perf_counter()
    results = origin.prior.parallel(project_case, ((cfg, protocol, case) for case in cases), workers)
    seal = dict(config_sha256=digest(CONFIG), records=results, workers=workers,
                wall_s=perf_counter()-started, worker_s=sum(r["seconds"] for r in results))
    seal_gzip(PREFIX, seal)
    print(f"sealed observed prefixes for {len(results)} source/sequence groups", flush=True)


def seal_gzip(path, record):
    if path.exists():
        raise FileExistsError(path)
    writez(path, record)


def assemble(records, temp):
    identities, shapes, history, actual, alternate = [], [], [], [], []
    for item in records:
        for trace in item["traces"]:
            if trace["temp"] != temp or not trace["origins"]:
                continue
            shape = item["programs"][trace["query"]]
            ids = [(item["cluster"], temp, trace["replica"], trace["query"], start) for start in trace["origins"]]
            identities.extend(ids)
            shapes.extend([(np.log(len(shape["residues"])), float(shape["code"] == "H"))] * len(ids))
            history.extend(trace["target"])
            actual.extend(trace["main"])
            alternate.extend(trace["swap"])
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate original risk window")
    return dict(ids=identities, shape=np.asarray(shapes), target=np.asarray(history),
                main=np.asarray(actual), swap=np.asarray(alternate))


def features(data, layout, source="main"):
    n_target, n_aux, role = layout
    x = np.column_stack((data["shape"], data["target"][:, -n_target:]))
    if n_aux:
        observations = data[source]
        aux = observations[:, :, -1] if role is None else observations[:, role, -n_aux:]
        x = np.column_stack((x, aux))
    return x


def fit(cfg, data, y, layout, source="main"):
    return HistGradientBoostingClassifier(**cfg["hgb"]).fit(features(data, layout, source), y)


def select(cfg, calibration, train, outcome):
    y = np.array([outcome[k] is not None for k in train["ids"]], dtype=int)
    held_y = np.array([outcome[k] is not None for k in calibration["ids"]], dtype=int)
    weights = Counter(k[0] for k in calibration["ids"])
    weight = [1 / weights[k[0]] for k in calibration["ids"]]
    options = {"target_tuned": [(h, 0, None) for h in (1, 2, 3)],
               "compact": [(*a, i) for a in COMPACT for i in range(len(ROLES))],
               "intact": [(3, 1, i) for i in range(len(ROLES))]}
    scores, chosen = {}, {}
    for arm, layouts in options.items():
        evaluated = []
        for layout in layouts:
            model = fit(cfg, train, y, layout)
            probability = model.predict_proba(features(calibration, layout))[:, 1]
            evaluated.append((float(np.average((probability-held_y)**2, weights=weight)), layout))
        scores[arm] = evaluated
        chosen[arm] = min(evaluated, key=lambda r: r[0])[1]
    return chosen | {"target_h3": (3, 0, None), "wide": (3, len(ROLES), None)}, scores


def inference(snapshot, test):
    preds = {arm: model.predict_proba(features(test, snapshot["layouts"][arm]))[:, 1]
             for arm, model in snapshot["models"].items()}
    for arm in ("compact", "intact", "wide"):
        x = features(test, snapshot["layouts"][arm], "swap")
        preds[f"{arm}_swap"] = snapshot["models"][arm].predict_proba(x)[:, 1]
        if arm in snapshot["matched"]:
            preds[f"{arm}_swap_refit"] = snapshot["matched"][arm].predict_proba(x)[:, 1]
    return {arm: preds[arm] for arm in ARMS}


def fold_fit(job):
    cfg, temp, data, outcome, held = job
    started = perf_counter()
    groups = set(range(5)) - {held}
    calibration = (held + 1) % 5
    subset = lambda folds: origin.select_rows(data, cfg["sequence_folds"], folds)
    train, test = subset(groups), subset({held})
    if set(outcome) != set(train["ids"]) or set(outcome) & set(test["ids"]):
        raise ValueError("held protein outcomes entered fitting or calibration")
    layouts, risk = select(cfg, subset({calibration}), subset(groups-{calibration}), outcome)
    y = np.array([outcome[k] is not None for k in train["ids"]], dtype=int)
    models = {arm: fit(cfg, train, y, layout) for arm, layout in layouts.items()}
    matched = {arm: fit(cfg, train, y, layouts[arm], "swap") for arm in ("compact", "intact")}
    snapshot = dict(config=digest(CONFIG), layouts=layouts, models=models, matched=matched)
    model_file = MODELS / f"{temp}_fold{held}.joblib"
    joblib.dump(snapshot, model_file, compress=3)
    prediction = inference(snapshot, test)
    return dict(temp=temp, held=held, calibration=calibration, fit_groups=sorted({k[0] for k in train["ids"]}),
        ids=test["ids"], active=np.any(test["target"] > 0, axis=1).tolist(), layouts=layouts, calibration_risk=risk,
        model=str(model_file), model_sha256=digest(model_file), fit_windows=len(y), fit_events=int(y.sum()),
        prediction={arm: array.tolist() for arm, array in prediction.items()}, seconds=perf_counter()-started)


def predict(workers):
    cfg, _, _ = registered()
    for path in (CONFIG, PREFIX):
        committed(path)
    if PRED.exists():
        raise FileExistsError(PRED)
    packed = readz(PREFIX)
    if packed["config_sha256"] != digest(CONFIG):
        raise ValueError("prefix belongs to a different experiment")
    data = {t: assemble(packed["records"], t) for t in cfg["temperatures"]}
    labels = origin.locked_label_index()
    if set(labels) != {key for d in data.values() for key in d["ids"]}:
        raise ValueError("prefix eligibility diverged from the original registered labels")
    jobs = [(cfg, t, d, {k: labels[k] for k in d["ids"] if cfg["sequence_folds"][k[0]] != held}, held)
            for t, d in data.items() for held in range(5)]
    MODELS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(fold_fit, jobs))
    seal_gzip(PRED, dict(config_sha256=digest(CONFIG), prefix_sha256=digest(PREFIX), records=result,
             workers=workers, wall_s=perf_counter()-start, worker_s=sum(r["seconds"] for r in result)))


def analyze(cfg, rows):
    results = {}
    for temp in cfg["temperatures"]:
        for replica in (None, 0, 1):
            for subgroup in ("all", "observed_deficit"):
                group = [r for r in rows if r["key"][1] == temp and (replica is None or r["key"][2] == replica)
                         and (subgroup == "all" or r["active"])]
                risks = origin.prior.equal_clusters((r["key"][0], [r["loss"][a] for a in ARMS]) for r in group)
                rng = np.random.default_rng(cfg["seed"])
                draws = risks[rng.integers(len(risks), size=(cfg["bootstrap_draws"], len(risks)))].mean(1)
                paired = {}
                for a, b in PRIMARY:
                    i, j = ARMS.index(a), ARMS.index(b)
                    interval = cfg["primary_interval"] if (a, b) == ("compact", "target_tuned") and replica is None and subgroup == "all" else .95
                    low = (1 - interval) / 2
                    paired[f"{a}-{b}"] = dict(delta=float((risks[:, i]-risks[:, j]).mean()),
                        ci=np.quantile(draws[:, i]-draws[:, j], [low, 1-low]).tolist(), interval=interval)
                results[f"{temp}/{'pooled' if replica is None else f'replica{replica}'}/{subgroup}"] = dict(
                    windows=len(group), clusters=len(risks), positive_windows=sum(r["onset"] is not None for r in group),
                    episodes=len({(*r["key"][:4], r["onset"]) for r in group if r["onset"] is not None}),
                    means=dict(zip(ARMS, risks.mean(0).tolist(), strict=True)), paired=paired)
    return results


def score():
    cfg, _, _ = registered()
    for path in (CONFIG, PREFIX, PRED):
        committed(path)
    archive = readz(PRED)
    if (archive["config_sha256"], archive["prefix_sha256"]) != (digest(CONFIG), digest(PREFIX)):
        raise ValueError("frozen inference lineage changed")
    labels = origin.locked_label_index()
    rows = []
    for fold in archive["records"]:
        for i, (key, active) in enumerate(zip(fold["ids"], fold["active"], strict=True)):
            key = tuple(key)
            if cfg["sequence_folds"][key[0]] != fold["held"] or key[0] in fold["fit_groups"]:
                raise ValueError("held sequence leaked into its probe")
            onset = labels.pop(key)
            values = {a: (fold["prediction"][a][i]-(onset is not None))**2 for a in ARMS}
            rows.append(dict(key=key, active=active, onset=onset, loss=values))
    if labels:
        raise ValueError("a native T07 risk window was not scored")
    seal_gzip(SCORE, rows)
    write(SUMMARY, dict(prediction_sha256=digest(PRED), scores_sha256=digest(SCORE),
                        total=len(rows), tracks=analyze(cfg, rows)))


def verify(workers):
    cfg, protocol, cases = registered()
    prefixes, forecasts, outcome = (readz(path) for path in (PREFIX, PRED, SCORE))
    truth = origin.locked_label_index()
    keyed = {tuple(r["key"]): r for r in outcome}
    if len(keyed) != len(outcome) or set(keyed) != set(truth):
        raise ValueError("native verification denominator differs")
    summary = read(SUMMARY)
    if (summary["prediction_sha256"], summary["scores_sha256"], summary["tracks"]) != (
            digest(PRED), digest(SCORE), analyze(cfg, outcome)):
        raise ValueError("registered summary failed to replay")
    started = perf_counter()
    native = origin.prior.parallel(project_case, ((cfg, protocol, case) for case in cases), workers)
    for new, old in zip(native, prefixes["records"], strict=True):
        if any(new[k] != old[k] for k in new if k != "seconds"):
            raise ValueError("native DSSP or registered residue address changed")
    checked = 0
    for temp in cfg["temperatures"]:
        data = assemble(native, temp)
        for f in (item for item in forecasts["records"] if item["temp"] == temp):
            file = Path(f["model"])
            if digest(file) != f["model_sha256"]:
                raise ValueError("T07 spatial-memory model does not match the sealed estimator")
            test = origin.select_rows(data, cfg["sequence_folds"], {f["held"]})
            ids = test["ids"]
            if ids != list(map(tuple, f["ids"])):
                raise ValueError("native fold coverage changed")
            probabilities = inference(joblib.load(file), test)
            targets = np.array([truth[k] is not None for k in ids])
            for name in ARMS:
                p = probabilities[name]
                np.testing.assert_array_equal(p, f["prediction"][name])
                np.testing.assert_allclose((p-targets)**2, [keyed[k]["loss"][name] for k in ids], atol=2e-16, rtol=0.)
            checked += len(ids)
    write(AUDIT, dict(trajectories=len(cases)*3*2, exact_probabilities=checked*len(ARMS), windows=checked,
        gathered_observed_frames=sum(r["frames"] for r in native), models=len(forecasts["records"]),
        wall_s=perf_counter()-started))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "extract", "predict", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("freeze", "score"):
        {"freeze": freeze, "score": score}[args.stage]()
    else:
        {"extract": extract, "predict": predict, "verify": verify}[args.stage](args.workers)
