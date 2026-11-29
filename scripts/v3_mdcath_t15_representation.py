"""Measure T15 subgroup information independently of the free-rollout kernel."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from prism import data
from prism.v3 import t15_representation as rep
from scripts import v3_mdcath_t15_native_contacts as old


io = old.io
DEST = old.DEST.with_name("mdcath_v3_t15_representation_v1")
CONFIG, STATIC, FIT, CAL, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "static.json.gz", "fit.joblib", "calibration.json", "forecasts.json.gz", "scores.json.gz",
    "summary.json", "audit.json"))
LAYOUTS = ("compact", "intact")
ARMS = tuple(f"{b}/{a}" for b in LAYOUTS for a in old.ROLES)


def freeze():
    parent = old.config()
    files = (Path(__file__), Path(rep.__file__), old.CONFIG, old.TRAIN, old.PREFIX, old.RAW, old.FIT, old.AUDIT)
    attrs = ("fit_clusters", "calibration_clusters", "temperatures", "horizon", "observed", "origins", "half_ns",
             "primary_origin", "draws", "minimum_relative_gain", "bootstrap_seed", "bootstrap_draws")
    io.WRITE(CONFIG, dict(**{k: parent[k] for k in attrs}, commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in files}, arms=ARMS,
        quantiles=rep.QUANTILES, training_stride=3,
        model=dict(max_iter=65, learning_rate=.1, max_leaf_nodes=15, min_samples_leaf=70,
                   l2_regularization=3., early_stopping=False, random_state=26112706),
        contract="All arms use common static graph features and frame clock, recomputed from the registered "
                 "frame-zero C-alpha reference and the same subgroup bindings. Compact reads the actual "
                 "20-byte deployed time or spatial state. Intact fixes all three target counts and permits "
                 "adding only the selected subgroup's current count and causal EMA. Fit all conditional "
                 "quantile probes within 128 original groups per temperature, and use an independent "
                 "32-group calibration contrast to select a fixed role. Use original primary endpoint CRPS "
                 "and all registered development windows. Fit labels only read fit trajectory endpoints. "
                 "Use quantum-rounded, monotone quantile interpolation and identical capacity per arm. "
                 "Old rollout scores are replayed separately. Do not open historical test or confirmation."))


def config():
    c = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != h for p, h in c["sources"].items()):
        raise ValueError("T15 independent-probe sources differ from frozen registration")
    return c


def static_source(job):
    c, _, name, info, reps, path, size, mtime = job
    addresses = np.asarray(info["backbone"])[:, 1]
    out = []
    with h5py.File(path, "r") as stream:
        g = data.md_group(stream)
        for t in c["temperatures"]:
            for r in reps:
                coords = g[str(t)][str(r)]["coords"]
                ca = coords[0].astype(np.float32)[addresses] * .1
                pairs, lengths = old.contact.native_edges(ca)
                separation = np.log1p(pairs[:, 1] - pairs[:, 0])
                fixed = old.contact.subgroups(pairs, lengths)
                selections = (np.arange(len(pairs)), *(fixed[a] for a in old.contact.ROLES))
                stats = [np.log(len(pairs))]
                for j in selections:
                    stats.extend((float(lengths[j].mean()), float(lengths[j].std()), float(separation[j].mean())))
                out.append(dict(key=[name, info["system"], t, r], capacity=len(pairs),
                    source_size=size, source_mtime_ns=mtime, graph=sha256(pairs.tobytes()).hexdigest(), features=stats))
    end = path.stat()
    if (end.st_size, end.st_mtime_ns) != (size, mtime):
        raise ValueError("T15 probe input changed while reading its reference frame")
    return out


def static_rows(workers):
    p = old.config()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for stage in ("train", "prefix") for package in pool.map(static_source, old.jobs(p, stage)) for r in package]
    parent = {old.identity(r): r for file in (old.TRAIN, old.PREFIX) for r in io.READZ(file)["rows"]}
    for r in rows:
        expected = parent.pop(tuple(r["key"]))
        if (expected["target_sha256"], expected["source_size"], expected["source_mtime_ns"], expected["capacity"]) != (
                r["graph"], r["source_size"], r["source_mtime_ns"], r["capacity"]):
            raise ValueError("common static T15 graph differs from original projection")
    if parent or len(rows) != 1584:
        raise ValueError("T15 probe static coverage changed")
    return rows


def project(workers):
    config()
    io.committed(CONFIG)
    start = perf_counter()
    static = static_rows(workers)
    io.seal(STATIC, dict(config=io.DIGEST(CONFIG), rows=static, wall_s=perf_counter()-start))


def packed(c, row, static, *, stage):
    total, groups = np.asarray(row["total"]), {a: np.asarray(v) for a, v in row["groups"].items()}
    n = row["capacity"]
    origins = np.asarray(c["origins"])
    if stage != "predict":
        available = len(total) - c["horizon"]
        origins = (np.arange(c["observed"]-1, available, c["training_stride"]) if stage == "fit"
                   else origins[origins < available])
        h = origins[:, None] + np.arange(1-c["observed"], 1)
        y = (total[origins+c["horizon"]] / n).astype(np.float32)
        total, groups = total[h], {a: x[h] for a, x in groups.items()}
    else:
        y = None
    common = np.column_stack((np.broadcast_to(static, (len(origins), len(static))), np.log1p(origins)))
    inputs = {f"{b}/{a}": rep.features(total, None if a == "time" else groups[a], n, c["half_ns"], common, b)
              for b in LAYOUTS for a in old.ROLES}
    stat = [dict(key=[*old.identity(row), int(i)], cluster=row["cluster"], capacity=n) for i in origins]
    return inputs, y, stat


def assemble(c, rows, static, stage):
    packages = [packed(c, r, static[old.identity(r)], stage=stage) for r in rows]
    x = {a: np.concatenate([d[a] for d, _, _ in packages]) for a in ARMS}
    y = np.concatenate([p[1] for p in packages]) if stage != "predict" else None
    return x, y, [r for _, _, rows_ in packages for r in rows_]


def fit_temperature(job):
    c, t, rows, static = job
    start = perf_counter()
    eligible = [r for r in rows if r["temperature"] == t]
    fit_keys, cal_keys = c["fit_clusters"], c["calibration_clusters"]
    if set(fit_keys) & set(cal_keys):
        raise ValueError("T15 probe fitting and calibration groups overlap")
    x, y, _ = assemble(c, [r for r in eligible if r["cluster"] in fit_keys], static, "fit")
    z, target, r = assemble(c, [r for r in eligible if r["cluster"] in cal_keys], static, "cal")
    n = np.asarray([s["capacity"] for s in r])
    select = [i for i, m in enumerate(r) if m["key"][-1] == c["primary_origin"]]
    heads, risks = {}, {}
    for a in ARMS:
        heads[a] = [HistGradientBoostingRegressor(loss="quantile", quantile=q, **c["model"]).fit(x[a], y)
                    for q in c["quantiles"]]
        end = rep.endpoint_counts(np.column_stack([q.predict(z[a]) for q in heads[a]]), n, c["draws"])
        scores = old.crps(end / n[:, None], target[:, None])
        grouped = defaultdict(list)
        for i in select:
            grouped[r[i]["cluster"]].append(scores[i])
        risks[a] = float(np.mean([np.mean(s) for s in grouped.values()]))
    chosen = {b: min((a for a in ARMS if a.startswith(b + "/")), key=risks.get) for b in LAYOUTS}
    return heads, dict(temperature=t, choices=chosen, primary_risks=risks, fit_windows=len(y),
                       calibration_windows=len(r), calibration_primary=len(select), elapsed_s=perf_counter()-start)


def archive_static():
    r = io.READZ(STATIC)
    if r["config"] != io.DIGEST(CONFIG):
        raise ValueError("probe static origin changed after seal")
    return {tuple(d["key"]): d["features"] for d in r["rows"]}


def build(c):
    train, static = io.READZ(old.TRAIN)["rows"], archive_static()
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(fit_temperature, ((c, t, train, static) for t in c["temperatures"])))
    return {str(k["temperature"]): model for model, k in parts}, [k for _, k in parts]


def fit():
    c = config()
    io.committed(CONFIG, STATIC, old.TRAIN, old.PREFIX, old.RAW)
    start = perf_counter()
    model, cal = build(c)
    with FIT.open("xb") as file:
        joblib.dump(model, file, compress=3)
    io.WRITE(CAL, dict(config=io.DIGEST(CONFIG), static=io.DIGEST(STATIC), model=io.DIGEST(FIT), rows=cal,
                       wall_s=perf_counter()-start))


def predict(c, models, cal):
    prefix, static = io.READZ(old.PREFIX)["rows"], archive_static()
    choices = {v["temperature"]: v["choices"] for v in cal}
    outputs = []
    for t in c["temperatures"]:
        x, _, records = assemble(c, [r for r in prefix if r["temperature"] == t], static, "predict")
        n = np.asarray([r["capacity"] for r in records])
        ends = {a: rep.endpoint_counts(np.column_stack([m.predict(x[a]) for m in models[str(t)][a]]), n, c["draws"])
                for a in ARMS}
        outputs.extend(r | {"endpoints": {a: v[i].tolist() for a,v in ends.items()}, "choices": choices[t]}
                       for i, r in enumerate(records))
    return sorted(outputs, key=lambda r: r["key"])


def forecast():
    c = config()
    io.committed(CONFIG, STATIC, FIT, CAL)
    cal = json.loads(CAL.read_bytes())
    if any(cal[k] != io.DIGEST(f) for k, f in (("model", FIT), ("config", CONFIG), ("static", STATIC))):
        raise ValueError("T15 probe calibration or model snapshot changed")
    start = perf_counter()
    rows = predict(c, joblib.load(FIT), cal["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), model=io.DIGEST(FIT), cal=io.DIGEST(CAL), rows=rows,
                      wall_s=perf_counter()-start))


def checked():
    io.committed(CONFIG, STATIC, FIT, CAL, PRED)
    p = io.READZ(PRED)
    if any(p[k] != io.DIGEST(f) for k, f in (("config", CONFIG), ("model", FIT), ("cal", CAL))):
        raise ValueError("sealed T15 direct endpoint prediction changed")
    return p


def scores(c, prediction, workers):
    truth, _, _ = old.collect(old.config(), "future", workers)
    records = {old.identity(r): r for r in truth}
    prior = {tuple(r["key"]): r for r in io.READZ(old.RAW)}
    result = []
    for r in prediction:
        k = tuple(r["key"])
        n = r["capacity"]
        t = records[k[:-1]]
        index = c["origins"].index(k[-1])
        value = float(np.float32(t["total"][index] / n))
        base = prior.pop(k)
        if value != base["value"] or n != base["capacity"] or t["total"][index] != base["actual_count"]:
            raise ValueError("T15 direct representation and rollout labels differ")
        risk, covered = {}, {}
        for a, counts in r["endpoints"].items():
            expected = np.asarray(counts) / n
            risk[a] = float(old.crps(expected, value))
            lo, hi = np.quantile(expected, [.1, .9])
            covered[a] = bool(lo <= value <= hi)
        risk.update({b + "/chosen": risk[a] for b,a in r["choices"].items()})
        result.append(dict(key=list(k), cluster=r["cluster"], target=value, coverage80=covered,
            risk=risk | {"rollout/" + a: v for a,v in base["risks"].items()}))
    if prior or len(result) != 432:
        raise ValueError("T15 representation scoring changed the original denominator")
    return result


def summarize(c, rows):
    outputs = {}
    for track in old.TRACKS:
        for t in (*c["temperatures"], "pooled"):
            for mode in ("primary", "all"):
                subset = [r for r in rows if r["key"][0] == track and (t == "pooled" or r["key"][2] == t)
                          and (mode == "all" or r["key"][-1] == c["primary_origin"])]
                arms = sorted(subset[0]["risk"])
                grouped = defaultdict(list)
                for r in subset:
                    grouped[r["cluster"]].append([r["risk"][a] for a in arms])
                m = np.asarray([np.mean(grouped[k], axis=0) for k in sorted(grouped)])
                sample = np.random.default_rng(c["bootstrap_seed"]).integers(len(m), size=(c["bootstrap_draws"], len(m)))
                mean = dict(zip(arms, m.mean(0).tolist(), strict=True))
                contrasts, margin = {}, []
                for b in (*LAYOUTS, "rollout"):
                    pairs = [(a, "time") for a in (*old.contact.ROLES, "chosen") if f"{b}/{a}" in arms]
                    pairs.append(("long", "swap"))
                    for a, peer in pairs:
                        first, second = f"{b}/{a}", f"{b}/{peer}"
                        d = m[:, arms.index(first)] - m[:, arms.index(second)]
                        interval = np.quantile(d[sample].mean(1), [.025, .975]).tolist()
                        gain = 1. - mean[first]/mean[second]
                        key = first + "-" + second
                        contrasts[key] = dict(delta=float(d.mean()), gain=gain, ci95=interval)
                        if gain >= c["minimum_relative_gain"] and interval[1] < 0.:
                            margin.append(key)
                coverage = {a: float(np.mean([r["coverage80"][a] for r in subset])) for a in ARMS}
                outputs[f"{track}/{t}/{mode}"] = dict(windows=len(subset), clusters=len(m), mean=mean,
                    contrasts=contrasts, margin=margin, coverage80=coverage)
    return outputs


def score(workers):
    c, p = config(), checked()
    start = perf_counter()
    values = scores(c, p["rows"], workers)
    io.seal(RAW, values)
    stats = summarize(c, values)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), results=stats, wall_s=perf_counter()-start))
    for k,v in stats.items():
        if k.endswith("pooled/primary"):
            print(k, v["mean"], v["margin"], flush=True)


def verify(workers):
    c, p = config(), checked()
    start = perf_counter()
    if io.READZ(STATIC)["rows"] != static_rows(workers):
        raise ValueError("T15 static reference did not replay")
    model, cal = build(c)
    old_cal = json.loads(CAL.read_bytes())["rows"]
    for a, b in zip(cal, old_cal, strict=True):
        if any(a[k] != b[k] for k in a if k != "elapsed_s"):
            raise ValueError("T15 calibrated fixed roles or training-loss results changed")
    for policies in (model, joblib.load(FIT)):
        if p["rows"] != predict(c, policies, cal):
            raise ValueError("T15 direct quantile outcomes did not replay")
    data_ = scores(c, p["rows"], workers)
    if data_ != io.READZ(RAW) or summarize(c, data_) != json.loads(SUMMARY.read_bytes())["results"]:
        raise ValueError("T15 native labels or representation outcomes did not replay")
    io.WRITE(AUDIT, dict(exact=True, windows=len(data_), probes=len(ARMS), quantile_models=len(ARMS)*len(c["quantiles"])*len(c["temperatures"]),
                         forecast_counts=len(data_)*len(ARMS)*c["draws"], wall_s=perf_counter()-start))
    print("exact T15 probe fit, endpoint, label and score replay", len(data_), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "fit", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("project", "score", "verify"):
        {"project": project, "score": score, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "forecast": forecast}[args.stage]()
