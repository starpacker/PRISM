"""Match T15 direct endpoint and free-path static/clock input contracts."""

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
from prism.v3 import t15_context_dynamics as ctx
from scripts import v3_mdcath_t15_representation as direct


old, io = direct.old, direct.io
DEST = old.DEST.with_name("mdcath_v3_t15_context_dynamics_v1")
CONFIG, FIT, CAL, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "fit.joblib", "calibration.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ROLES = ("base", *ctx.ROLES)
LEADS = (1, 4, 8, 16)
GAINS = ((.5, .5), (1., 0.), (0., 1.), (1., 1.))


def freeze():
    anchor = old.config()
    rep = direct.config()
    files = (Path(__file__), Path(ctx.__file__), Path("prism/v3/t11_shape_feedback.py"), old.CONFIG, old.TRAIN, old.PREFIX,
             old.FIT, old.PRED, old.RAW, direct.CONFIG, direct.STATIC, direct.FIT, direct.PRED)
    keys = ("temperatures", "origins", "primary_origin", "observed", "draws", "seeds", "horizon", "bootstrap_draws",
            "bootstrap_seed", "recursions", "fit_clusters", "calibration_clusters", "minimum_relative_gain")
    io.WRITE(CONFIG, dict(**{k: anchor[k] for k in keys}, commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in files}, graph_columns=13,
        dynamic_bytes=20, leads=LEADS, gain_grid=GAINS, direct_model=rep["model"], quantiles=rep["quantiles"],
        physical="Keep the exact 20-byte target-only chain. Add a regularized one-step residual mean and Gaussian "
                 "scale with four input scopes: deployed state alone, common static graph, known physical "
                 "elapsed time, or both. Time is the registered absolute trajectory age plus generated step, "
                 "never an event or a requested forecast horizon. Compare unit-strength roles alongside a "
                 "training-calibrated option using held 32-cluster physical CRPS across 1/4/8/16 ns. No capacity "
                 "or time search uses either development track.",
        representation="Train direct quantile endpoints with the same 20-byte state and same four information "
                       "scopes. Retain the previously sealed graph-plus-clock model exactly. Direct time uses "
                       "origin as log age; free paths use causal physical-time basis and a frozen linear drift. "
                       "Compare gaps as diagnostic, using exact target endpoint CRPS and original origin 2.",
        evaluation="Both original T15 tracks and all original 432 forecast windows. Seal endpoint and physical "
                   "lead paths before reference outcomes. Report independent tracks and preserve both historical "
                   "test and final confirmation. No biological or task labels enter evolution."))


def config():
    c = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != h for p, h in c["sources"].items()):
        raise ValueError("T15 matched context provenance changed")
    return c


def direct_inputs(x):
    short = x[:, :5]
    return dict(state=short, graph=x[:, :-1], clock=np.column_stack((short, x[:, -1])), joint=x)


def noise_for(c, r, origins, seed):
    noise = []
    for origin in origins:
        key = int.from_bytes(sha256(json.dumps([*old.identity(r), int(origin)]).encode()).digest()[:4], "little")
        noise.append(np.random.default_rng([seed, key]).normal(size=(c["draws"], c["horizon"], 2))[..., 0])
    return np.asarray(noise)


def candidate_grid(c):
    return [("base", [0., 0.]), *[(a, g) for a in ctx.ROLES for g in c["gain_grid"]]]


def physical_paths(c, baseline, fitted, r, graph, origins, target, seed, arm, gains):
    return ctx.rollout(baseline, fitted.get(arm), target, r["capacity"], np.asarray(graph[1:]), origins,
                       noise_for(c, r, origins, seed), gains)


def calibrate(c, old_cfg, base, fitted, eligible, statics):
    candidates = candidate_grid(c)
    risks = defaultdict(list)
    h = c["horizon"]
    target_leads = np.asarray(c["leads"])
    for r in eligible:
        total = np.asarray(r["total"])
        origins = np.asarray([o for o in c["origins"] if o + h < len(total)])
        observed = total[origins[:, None] + np.arange(1-c["observed"], 1)]
        truth = total[origins[:, None]+target_leads] / r["capacity"]
        graph = statics[old.identity(r)]
        n = r["capacity"]
        values = []
        draws = [noise_for(old_cfg, r, origins, seed) for seed in c["seeds"]]
        for a, gain in candidates:
            crps = []
            for draw in draws:
                generated = ctx.rollout(base, fitted.get(a), observed, n, np.asarray(graph[1:]), origins, draw, gain)
                sample = np.take(generated, target_leads - 1, axis=-1).transpose(0, 2, 1) / n
                crps.append(old.crps(sample, truth[..., None]).mean(0))
            values.append(np.mean(crps, axis=0))
        risks[r["cluster"]].append(values)
    values = np.mean([np.mean(v, axis=0) for v in risks.values()], axis=0)
    selected = int(values.mean(1).argmin())
    return dict(choices=[dict(role=role, gains=gains, lead_crps=v.tolist())
                         for (role, gains), v in zip(candidates, values, strict=True)], selected=selected)


def fit_temperature(args):
    c, t, all_rows, statics, kernel, reference, original_cfg, direct_cfg = args
    start = perf_counter()
    fit = [r for r in all_rows if r["temperature"] == t and r["cluster"] in c["fit_clusters"]]
    cal = [r for r in all_rows if r["temperature"] == t and r["cluster"] in c["calibration_clusters"]]
    if {r["cluster"] for r in cal} & {r["cluster"] for r in fit}:
        raise ValueError("T15 matched-context train and calibration overlap")
    traces = [(np.asarray(r["total"]), r["capacity"], statics[old.identity(r)][1:]) for r in fit]
    parameters = ctx.fit(kernel, traces, c["recursions"])
    choice = calibrate(c, original_cfg, kernel, parameters, cal, statics)
    x, y, _ = direct.assemble(direct_cfg, fit, statics, "fit")
    paired = direct_inputs(x["compact/time"])
    heads = {a: [HistGradientBoostingRegressor(loss="quantile", quantile=q, **c["direct_model"]).fit(paired[a], y)
                 for q in c["quantiles"]] for a in ctx.ROLES if a != "joint"}
    heads["joint"] = reference
    return dict(baseline=kernel, physical=parameters, direct=heads), dict(temperature=t, fit_windows=len(y),
        fit_cases=len(fit), calibration_cases=len(cal), elapsed_s=perf_counter()-start, **choice)


def build(c):
    raw, statics = io.READZ(old.TRAIN)["rows"], direct.archive_static()
    kernel = json.loads(old.FIT.read_bytes())["models"]
    prior = joblib.load(direct.FIT)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = ((c, t, raw, statics, kernel[str(t)]["time"], prior[str(t)]["compact/time"], old.config(), direct.config())
                for t in c["temperatures"])
        result = list(pool.map(fit_temperature, jobs))
    return {str(v["temperature"]): m for m, v in result}, [v for _, v in result]


def fit():
    c = config()
    io.committed(CONFIG, old.FIT, old.TRAIN, direct.FIT, direct.STATIC)
    start = perf_counter()
    model, cal = build(c)
    with FIT.open("xb") as f:
        joblib.dump(model, f, compress=3)
    io.WRITE(CAL, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), wall_s=perf_counter()-start, rows=cal))


def predict(c, model, selected):
    archive, stats = io.READZ(old.PREFIX)["rows"], direct.archive_static()
    base = {tuple(r["key"]): r for r in io.READZ(old.PRED)["rows"]}
    endpoints = {tuple(r["key"]): r["endpoints"]["compact/time"] for r in io.READZ(direct.PRED)["rows"]}
    cal = {str(p["temperature"]): p["choices"][p["selected"]] for p in selected}
    ref, dcfg = old.config(), direct.config()
    origin, leads = np.asarray(c["origins"]), np.asarray(c["leads"])
    out = []
    for r in archive:
        t = str(r["temperature"])
        fit_ = model[t]
        graph = stats[old.identity(r)]
        condensed, _, _ = direct.packed(dcfg, r, graph, stage="predict")
        meta = direct_inputs(condensed["compact/time"])
        b = fit_["baseline"]
        controls = {"base": [0., 0.], **{a: [1., 1.] for a in ctx.ROLES}}
        options = {a: (a, v) for a,v in controls.items()}
        options["chosen"] = cal[t]["role"], cal[t]["gains"]
        radius = {}
        for key, (a, strength) in options.items():
            res = [physical_paths(ref, b, fit_["physical"], r, graph, origin, r["total"], seed, a, strength)
                   for seed in c["seeds"]]
            radius[key] = np.stack(res, axis=1)
        d = {a: direct.rep.endpoint_counts(np.column_stack([head.predict(meta[a]) for head in heads]),
                 np.full(len(origin), r["capacity"]), c["draws"]) for a, heads in fit_["direct"].items()}
        for i, o in enumerate(origin):
            key = (*old.identity(r), int(o))
            prev = np.asarray(base.pop(key)["endpoints"])[:, 0]
            if not np.array_equal(radius["base"][i, ..., -1], prev) or d["joint"][i].tolist() != endpoints.pop(key):
                raise ValueError("exact matched-context legacy baselines did not replay")
            out.append(dict(key=list(key), cluster=r["cluster"], capacity=r["capacity"],
                selected=list(options["chosen"]), direct={a: v[i].tolist() for a,v in d.items()},
                physical={a: np.take(v[i], leads-1, axis=-1).tolist() for a,v in radius.items()},
                hashes={a: sha256(np.ascontiguousarray(v[i]).tobytes()).hexdigest() for a,v in radius.items()}))
    if base or endpoints or len(out) != 432:
        raise ValueError("T15 matched-context forecasts changed the original denominator")
    return sorted(out, key=lambda r: r["key"])


def forecast():
    c = config()
    io.committed(CONFIG, FIT, CAL, old.PREFIX, old.PRED, direct.PRED)
    calibration = json.loads(CAL.read_bytes())
    if (calibration["config"], calibration["fit"]) != (io.DIGEST(CONFIG), io.DIGEST(FIT)):
        raise ValueError("T15 physical calibration provenance differs")
    start = perf_counter()
    rows = predict(c, joblib.load(FIT), calibration["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), cal=io.DIGEST(CAL), wall_s=perf_counter()-start, rows=rows))


def checked():
    io.committed(CONFIG, FIT, CAL, PRED)
    f = io.READZ(PRED)
    if any(f[k] != io.DIGEST(p) for k,p in (("config", CONFIG), ("fit", FIT), ("cal", CAL))):
        raise ValueError("T15 matched-context forecast changed after seal")
    return f


def native_steps(args):
    c, (_, _, track, info, reps, path, size, stamp) = args
    target = np.asarray(c["origins"])[:, None] + np.asarray(c["leads"])
    index = np.unique(np.r_[0, target.ravel()])
    ca_positions = np.asarray(info["backbone"])[:, 1]
    output = []
    with h5py.File(path, "r") as file:
        d = data.md_group(file)
        for t in c["temperatures"]:
            for j in reps:
                coords = d[str(t)][str(j)]["coords"]
                if coords.attrs["unit"] != "Angstrom" or len(coords) <= index[-1]:
                    raise ValueError("T15 independent physical lead grid changed")
                atoms = coords[index].astype(np.float32)[:, ca_positions, :] * .1
                edges, _ = old.contact.native_edges(atoms[0])
                counts, _ = old.contact.project(atoms, edges, {})
                for origin, leads in zip(c["origins"], counts[np.searchsorted(index,target)], strict=True):
                    output.append(dict(key=[track, info["system"], t, j, origin], count=leads.tolist(), n=len(edges),
                        source_sha=sha256(np.ascontiguousarray(edges).tobytes()).hexdigest(), size=size, mtime=stamp))
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, stamp):
        raise ValueError("T15 reference trajectory changed during matched-context scoring")
    return output


def read_truth(c, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = list(pool.map(native_steps, ((c,j) for j in old.jobs(old.config(), "future"))))
    return {tuple(r["key"]): r for block in blocks for r in block}


def score_rows(c, prediction, workers):
    truth = read_truth(c, workers)
    past = {old.identity(r): r for r in io.READZ(old.PREFIX)["rows"]}
    prior = {tuple(r["key"]): r for r in io.READZ(old.RAW)}
    out = []
    for r in prediction:
        k = tuple(r["key"])
        target = truth.pop(k)
        past_row = past[k[:-1]]
        metric = prior.pop(k)
        n = r["capacity"]
        if (target["source_sha"], target["size"], target["mtime"], target["n"], target["count"][-1]) != (
            past_row["target_sha256"], past_row["source_size"], past_row["source_mtime_ns"], n, metric["actual_count"]):
            raise ValueError("T15 matched-context task identity changed")
        y = (np.asarray(target["count"]) / n).astype(np.float32)
        risk, bias = {}, {}
        for a, ends in r["physical"].items():
            draws = np.asarray(ends).transpose(0, 2, 1) / n
            risk[a] = old.crps(draws, y[None, :, None]).mean(0).tolist()
            bias[a] = (draws.mean(axis=(0, 2)) - y).tolist()
        if abs(risk["base"][-1] - metric["risks"]["time"]) > 1e-12:
            raise ValueError("T15 legacy time risk is inconsistent with new physical evaluator")
        direct_risk = {a: float(old.crps(np.asarray(v) / n, y[-1])) for a,v in r["direct"].items()}
        out.append(dict(key=list(k), cluster=r["cluster"], counts=target["count"], physical=risk, bias=bias,
                        direct=direct_risk, selected=r["selected"]))
    if truth or prior or len(out) != 432:
        raise ValueError("T15 matched-context score lost windows")
    return out


def stats(c, rows):
    result = {}
    for tr in old.TRACKS:
        for temperature in (*c["temperatures"], "pooled"):
            for view in ("primary", "all"):
                sub = [r for r in rows if r["key"][0] == tr and (temperature == "pooled" or r["key"][2] == temperature)
                       and (view == "all" or r["key"][-1] == c["primary_origin"])]
                physical = (*ROLES, "chosen")
                pieces = [("physical", physical), ("bias", physical), ("direct", ctx.ROLES)]
                grouped = {mode: defaultdict(list) for mode, _ in pieces}
                for r in sub:
                    for mode, arms in pieces:
                        grouped[mode][r["cluster"]].append([r[mode][a] for a in arms])
                values = {mode: np.asarray([np.mean(value[g], axis=0) for g in sorted(value)]) for mode,value in grouped.items()}
                sample = np.random.default_rng(c["bootstrap_seed"]).integers(len(values["direct"]),
                    size=(c["bootstrap_draws"], len(values["direct"])))
                comparisons = defaultdict(dict)
                candidates = (("graph", "state"), ("clock", "state"), ("joint", "graph"), ("joint", "clock"))
                for mode, arms in (("physical", physical), ("direct", ctx.ROLES)):
                    match = candidates if mode == "direct" else (*candidates, *((a, "base") for a in arms if a != "base"))
                    array = values[mode][..., -1] if mode == "physical" else values[mode]
                    for a,b in match:
                        u, v = array[:, arms.index(a)], array[:, arms.index(b)]
                        d = u-v
                        comparisons[mode][f"{a}-{b}"] = dict(delta=float(d.mean()), gain=float(1.-u.mean()/v.mean()),
                            ci95=np.quantile(d[sample].mean(1), [.025, .975]).tolist())
                all_results = {mode: dict(zip(arms, values[mode].mean(0).tolist(), strict=True)) for mode,arms in pieces}
                result[f"{tr}/{temperature}/{view}"] = dict(windows=len(sub), clusters=len(values["direct"]),
                    **all_results, comparisons=comparisons)
    return result


def score(workers):
    c, p = config(), checked()
    start = perf_counter()
    raw = score_rows(c, p["rows"], workers)
    io.seal(RAW, raw)
    m = stats(c, raw)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), wall_s=perf_counter()-start, results=m))
    for k, v in m.items():
        if k.endswith("pooled/primary"):
            print(k, v["direct"], {key: score[-1] for key, score in v["physical"].items()}, flush=True)


def verify(workers):
    c, p = config(), checked()
    start = perf_counter()
    refit, chosen = build(c)
    original = json.loads(CAL.read_bytes())["rows"]
    if any(a[k] != b[k] for a,b in zip(chosen, original, strict=True) for k in a if k != "elapsed_s"):
        raise ValueError("T15 matched-context calibration did not replay")
    for model in (refit, joblib.load(FIT)):
        if predict(c, model, chosen) != p["rows"]:
            raise ValueError("T15 matched-context refit or physical paths did not replay")
    values = score_rows(c, p["rows"], workers)
    if values != io.READZ(RAW) or stats(c, values) != json.loads(SUMMARY.read_bytes())["results"]:
        raise ValueError("T15 matched-context independent score did not replay")
    io.WRITE(AUDIT, dict(exact=True, windows=len(values), paths=len(values)*(len(ROLES)+1)*len(c["seeds"])*c["draws"],
                         elapsed_s=perf_counter()-start))
    print("exact T15 matched context and multilead replay", len(values), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("score", "verify"):
        {"score": score, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "forecast": forecast}[args.stage]()
