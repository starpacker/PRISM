"""Measure native Q3 future information retained by the R1 history filters."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from prism.v3 import q3_closure as probe
from prism.v3.q3_directional_memory import initialize as directional
from prism.v3.q3_partition_memory import initialize as symmetric
from scripts import v3_q3_multiscale_closure as native
from scripts import v3_rollout_q3_directional_memory as rollout


q3, readz, digest, write = rollout.q3, rollout.readz, rollout.digest, rollout.write
DEST = rollout.DEST.with_name("atlas_v3_q3_directional_information_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
LEADS = (1, 10, 50)
ARMS = ("baseline", "longer", "directional", "selected", "baseline_hard", "selected_hard")
PAIRS = (("baseline", "longer"), ("baseline", "directional"), ("baseline", "selected"),
         ("baseline", "baseline_hard"), ("selected", "selected_hard"))


def freeze():
    registry = rollout.registered()
    forecasts = rollout.checked()
    original, _, _ = native.registered()
    if original["leads"] != list(LEADS):
        raise ValueError("Q3 density diagnostic uses the original registered leads")
    sources = (Path(__file__), Path(probe.__file__), Path(rollout.__file__),
               Path("prism/v3/q3_directional_memory.py"), Path("prism/v3/q3_partition_memory.py"),
               native.CONFIG, native.TRAIN, rollout.CONFIG, rollout.FORECAST,
               *(Path(f["model"]) for f in forecasts["folds"]))
    write(CONFIG, dict(commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
        folds=registry["folds"], leads=LEADS, arms=ARMS, pairs=PAIRS, leaves=15, seed=20261129,
        bootstrap_draws=registry["bootstrap_draws"], width=registry["observed"], dt=registry["stride_ns"],
        test="For each original group-held fold, freeze the states from old and selected R1 rollouts. "
             "Predict true q,g on the same windows and at 0.1, 1 and 5 ns. No development reads. "
             "Use 15-leaf Gaussian probes, same three fit folds and separate R1 covariance fold. "
             "Compare base/longer/directional/selected and two full-hard-history controls. "
             "NLL contrasts are two-sided 98.33% paired bootstrap intervals across the registered three leads per contrast. "
             "Input hard histories use the exact same 21 frames. Scoring with held labels starts after predictions are sealed."))


def registered():
    c = q3.base.read(CONFIG)
    if any(digest(Path(p)) != v for p, v in c["sources"].items()):
        raise ValueError("frozen Q3 directional information input changed")
    return c


def designs(cfg, weights, rows, *, include_y):
    keys, _, data = native.table(rollout.NATIVE, rows, labels=include_y)
    history = data["history"].reshape(len(keys), cfg["width"], 2)
    static = data["base"][:, -1]
    half = dict(baseline=weights["offers"][rollout.NATIVE]["baseline"]["half"],
                **{a: weights["chosen"][a]["half"] for a in ARMS[1:4]})
    arrays = {}
    for arm, param in half.items():
        initialize = symmetric if np.ndim(param) == 1 else directional
        arrays[arm] = np.column_stack((initialize(history, cfg["dt"], param), static))
    for arm in ("baseline", "selected"):
        arrays[f"{arm}_hard"] = np.column_stack((arrays[arm], data["history"]))
    y = data["y"] if include_y else None
    return [list(k) for k in keys], arrays, y


def datasets(cfg, fold, records):
    w = readz(Path(fold["model"]))
    cohorts = (w["fit_groups"], w["calibration_groups"], w["held_groups"])
    groups = tuple(set(x) for x in cohorts)
    if any(x & y for i,x in enumerate(groups) for y in groups[i+1:]):
        raise ValueError("information probe split overlaps")
    return tuple(designs(cfg, w, [r for r in records if r["cluster"] in part], include_y=(i != 2))
                 for i, part in enumerate(groups))


def fit_fold(job):
    cfg, fold, records = job
    start = perf_counter()
    train, cal, held = datasets(cfg, fold, records)
    fitted, values = {}, {}
    for j, lead in enumerate(cfg["leads"]):
        fitted[str(lead)], values[str(lead)] = {}, {}
        for arm in ARMS:
            learner = probe.fit_probe(train[1][arm], train[2][:, j], cal[1][arm], cal[2][:, j],
                                      leaves=cfg["leaves"], seed=cfg["seed"])
            fitted[str(lead)][arm] = learner
            values[str(lead)][arm] = [x.tolist() for x in probe.predict_probe(learner, held[1][arm])]
    path = DEST/f"fit_{fold['index']}.joblib"
    with path.open("xb") as f:
        joblib.dump(fitted, f, compress=3)
    return dict(index=fold["index"], keys=held[0], forecasts=values, model=str(path), model_hash=digest(path),
                wall_s=perf_counter()-start)


def forecast():
    cfg, old = registered(), rollout.checked()
    q3.committed(CONFIG, native.TRAIN)
    start = perf_counter()
    rows = readz(native.TRAIN)["rows"]
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fit_fold, ((cfg, f, rows) for f in old["folds"])))
    q3.seal(PRED, dict(config=digest(CONFIG), folds=results, wall_s=perf_counter()-start))


def checked():
    raw = readz(PRED)
    q3.committed(PRED, *(Path(f["model"]) for f in raw["folds"]))
    if (raw["config"] != digest(CONFIG)
            or any(digest(Path(f["model"])) != f["model_hash"] for f in raw["folds"])):
        raise ValueError("Q3 directional information predictions or model changed")
    return raw


def scores(cfg, pred, records):
    keys, clusters, data = native.table(rollout.NATIVE, records, labels=True)
    truths = dict(zip(keys, zip(clusters, data["y"], strict=True), strict=True))
    entries = []
    for f in pred["folds"]:
        held = [truths.pop(tuple(k)) for k in f["keys"]]
        if any(cfg["folds"][group] != f["index"] for group, _ in held):
            raise ValueError("information scores read a fitting cluster")
        y = np.asarray([v for _, v in held])
        by_lead = {}
        for j, l in enumerate(cfg["leads"]):
            by_lead[str(l)] = {a: {k: v.tolist() for k,v in probe.density_scores(y[:, j], *params).items()}
                              for a, params in f["forecasts"][str(l)].items()}
        entries.append(dict(keys=f["keys"], clusters=[g for g, _ in held], scores=by_lead))
    if truths or sum(len(x["keys"]) for x in entries) != 3360:
        raise ValueError("information probe did not use all original R1 held windows")
    return entries


def summarize(cfg, rows):
    clusters = [g for r in rows for g in r["clusters"]]
    result = {}
    rng = np.random.default_rng(cfg["seed"])
    sample = rng.integers(len(set(clusters)), size=(cfg["bootstrap_draws"], len(set(clusters))))
    for lead in map(str, cfg["leads"]):
        values = {}
        for name in ("nll", "squared", "covered90"):
            values[name] = {a: q3.support.equal_clusters((g, x) for unit in rows for g,x in
                             zip(unit["clusters"], unit["scores"][lead][a][name], strict=True)) for a in ARMS}
        qa = values["nll"]
        gaps = {f"{a}-{b}": qa[a]-qa[b] for a, b in PAIRS}
        gaps["change_in_hard_history_gain"] = (qa["selected"]-qa["selected_hard"])-(qa["baseline"]-qa["baseline_hard"])
        result[lead] = dict(arms={a: dict(nll=float(qa[a].mean()), rmse=np.sqrt(values["squared"][a].mean(0)).tolist(),
                                        covered90=values["covered90"][a].mean(0).tolist()) for a in ARMS},
            paired={k: dict(delta=float(v.mean()), ci=np.quantile(v[sample].mean(1), [.05/6, 1-.05/6]).tolist())
                    for k,v in gaps.items()})
    return result


def score():
    cfg, pred = registered(), checked()
    begin = perf_counter()
    out = scores(cfg, pred, readz(native.TRAIN)["rows"])
    q3.seal(RAW, out)
    write(SUMMARY, dict(result=summarize(cfg, out), raw=digest(RAW), prediction=digest(PRED), wall_s=perf_counter()-begin))


def verify():
    cfg, pred = registered(), checked()
    q3.committed(RAW, SUMMARY)
    records = readz(native.TRAIN)["rows"]
    count = 0
    for f, prior in zip(pred["folds"], rollout.checked()["folds"], strict=True):
        _, _, held = datasets(cfg, prior, records)
        if f["keys"] != held[0]:
            raise ValueError("Q3 memory information forecasts changed held keys")
        model = joblib.load(f["model"])
        for l, arms in f["forecasts"].items():
            for a, result in arms.items():
                for x,y in zip(probe.predict_probe(model[l][a], held[1][a]), result, strict=True):
                    if not np.array_equal(x,y):
                        raise ValueError("Q3 directional closure density failed exact replay")
                count += len(held[0])
    raw = scores(cfg, pred, records)
    if raw != readz(RAW) or summarize(cfg, raw) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("Q3 memory information scores changed")
    write(AUDIT, dict(exact=True, windows=3360, joint_forecasts=count))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    args = parser.parse_args()
    {"freeze": freeze, "forecast": forecast, "score": score, "verify": verify}[args.stage]()
