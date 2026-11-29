"""Replay cross-source T11 with equal-storage gyration shape and time layouts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import tomllib

import h5py
import joblib
import mdtraj as md
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from prism import data
from prism.v2.streaming_memory import MultiTimescaleMemory, StreamingMemory
from prism.v3 import t11_gyration_shape as shape
from prism.v3.t03_dwell_reference import discrete_at_risk, hazard_cdf
from scripts import v2_run_mdcath_neural_transfer as old
from scripts import v2_transfer_neural_mdcath as transfer
from scripts import v3_audit_atlas_q3_contact as io


DEST = old.DEST.with_name("mdcath_v3_t11_gyration_shape_v1")
CONFIG, TRAIN, PREFIX, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / p for p in (
    "config.json", "train.json.gz", "prefix.json.gz", "models.joblib", "forecasts.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
SOURCES = ("atlas", "mdcath")
REGIONS = ("global", "outer", "inner")
ARMS = ("time", *REGIONS)
REFS = ("atlas_var3", "atlas_ema3", "atlas_var17", "atlas_ema17", "mdcath_var3", "mdcath_ema3",
        "mdcath_var17", "mdcath_ema17", "four_multi", "historical_memory_stream_2ns")
ORIGINS, SEEDS = transfer.ORIGINS, transfer.SEEDS


def freeze():
    prior = old.load_config()
    protocol = prior["protocols"]["T11"]
    if (protocol["prediction_ns"], protocol["stride_ns"], protocol["observed_history_ns"]) != (10, 1, 16):
        raise ValueError("T11 source grid changed")
    if len(prior["roles"]["T11_train"]) != 290 or len(prior["roles"]["T11_validation"]) != 99:
        raise ValueError("T11 mdCATH training or development inventory changed")
    names = (Path(__file__), Path(shape.__file__), Path("prism/v2/streaming_memory.py"),
             Path("prism/v2/dynamics.py"), Path("prism/v3/t03_dwell_reference.py"),
             *(old.DEST / n for n in ("config.json", "prefixes.json", "scores.json", "audit.json")))
    io.WRITE(CONFIG, dict(commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in names}, source_names=SOURCES,
        widths=[3, 17], origins=ORIGINS, innovation_seeds=SEEDS, draws=32, leads=9, steps=10,
        minimum_brier_improvement=.01, budget_bytes=32, stride_ns=1., ridge=1e-4,
        time_half_lives=[0., 2., 8.], shape_half_life=2., areas=REGIONS, rollout_arms=ARMS,
        assessment="T11 native mdCATH development at 320 K, original nine-lead first passage and strict "
                   "two-frame dwell. Check both fixed ATLAS and native mdCATH fits. Do not use development or "
                   "confirmation for fitting, rank or threshold selection. Separate 3- and 17-frame setups. "
                   "Both have the same observed histories across arms. Bootstrap sequence clusters.",
        representation="Use original target 17-frame history in every arm, with common static shape. "
                       "Compare retaining none or the last shape and its causal mean using identical "
                       "discrete hazard probe and every third training origin. Direct predictions are offline.",
        dynamics="Rank whole residues by distance from the reference center of mass, keeping about half "
                 "the mass; use the disjoint complement as matched-operator support. Retain current log "
                 "Rg and three target summaries, or current log Rg and centered shape logit with one past "
                 "summary each. Shape decoded into [0,1]. Fit one-step task-independent kernels with "
                 "matching starts and retained bytes. The original target noise is shared by all arms.",
        bootstrap_seed=20261202, bootstrap_draws=5000))


def registered():
    cfg = old.json_file(CONFIG)
    if any(io.DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("T11 shape protocol source changed")
    return cfg, old.load_config()


def project_values(mass, residues, reference, names, xyz):
    outer = shape.outer_partition(reference, mass, residues)
    layouts = (np.ones(len(mass), dtype=bool), outer, ~outer)
    radius, global_shape = shape.measure(xyz, mass)
    regional = [shape.measure(xyz[:, region], mass[region])[1] for region in layouts[1:]]
    static = [shape.measure(reference[None, region], mass[region])[1][0] for region in layouts]
    shares = [float(mass[region].sum() / mass.sum()) for region in layouts]
    addresses = {a: [names[j] for j in np.flatnonzero(m)] for a, m in zip(REGIONS[1:], layouts[1:], strict=True)}
    return dict(radius=radius.tolist(), shape=np.column_stack([global_shape, *regional]).tolist(),
                reference=static, mass_share=shares, supports=addresses)


def md_source(job):
    row, stage = job
    start = perf_counter()
    path = Path(row["path"])
    stat = path.stat()
    if row["temperature_k"] != 320 or (stat.st_size, stat.st_mtime_ns) != (row["source"]["size"], row["source"]["mtime_ns"]):
        raise ValueError("native mdCATH T11 source differs from registration")
    rep = data.inspect_mdcath(path, 320, row["replica"])
    mass, residues, _ = data.atom_metadata(rep)
    with h5py.File(path, "r") as handle:
        group = data.md_group(handle)
        records = data.mdcath_pdb_records(group)
        coords = group["320"][str(row["replica"])]["coords"]
        if rep.system != row["system"] or rep.n_frames < 251 or rep.dt_ns != 1. or coords.attrs["unit"] != "Angstrom":
            raise ValueError("native mdCATH T11 coordinate grid changed")
        if stage == "train":
            xyz = coords[:251] / 10.
        else:
            spans = [slice(o - 16, o + 1) if stage == "prefix" else slice(o + 1, o + 11) for o in ORIGINS]
            xyz = np.concatenate([coords[s] / 10. for s in spans])
    if rep.n_residues != row["n_residues"]:
        raise ValueError("native mdCATH T11 sequence length changed")
    reference = np.asarray([[float(line[i:i+8]) for i in (30, 38, 46)] for line in records]) / 10.
    names = [f"{line[72:76].strip()}:{line[21:22]}:{line[22:27].strip()}:{line[12:16].strip()}" for line in records]
    identity = {k: row[k] for k in ("system", "cluster", "replica", "n_residues")}
    return identity | project_values(mass, residues, reference, names, xyz), perf_counter() - start


def atlas_source(job):
    root, row = job
    start = perf_counter()
    pdb = root / row["pdb"]
    rep = data.inspect_atlas(pdb, 1)
    stat = rep.path.stat()
    if (row["track"] != "train" or row["replica"] != 1 or io.DIGEST(pdb) != row["pdb_sha256"]
            or rep.path != root / row["xtc"] or dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != row["xtc_stat"]):
        raise ValueError("ATLAS T11 fits require fixed R1 sources")
    stride = round(1. / rep.dt_ns)
    if abs(stride * rep.dt_ns - 1.) > 1e-9:
        raise ValueError("ATLAS one nanosecond grid unavailable")
    frame = md.load_pdb(str(pdb))
    mass, residue, _ = data.atom_metadata(rep)
    topology = data.atlas_topology(pdb)
    names = [f"{a.residue.chain.index}:{a.residue.resSeq}:{a.name}" for a in topology.atoms]
    n_residue = sum(a.name == "CA" for a in topology.atoms)
    values = data.read_sample(rep, np.arange(0, rep.n_frames, stride)).xyz_nm
    return dict(system=row["system"], cluster=row["cluster"], replica=1, n_residues=n_residue) | project_values(
        mass, residue, frame.xyz[0], names, values), perf_counter() - start


def collect(prior, workers, stage):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        suffix = "train" if stage == "train" else "validation"
        md_rows = list(pool.map(md_source, ((r, stage) for r in prior["roles"]["T11_" + suffix])))
        tables = {"mdcath": md_rows}
        if stage == "train":
            root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
            tables["atlas"] = list(pool.map(atlas_source, ((root, r) for r in prior["r1_atlas"])))
    return tables


def native_scale(prior, source):
    return (prior["atlas_rg_scale_per_nca_cuberoot"] if source == "atlas"
            else prior["protocols"]["T11"]["event"]["training_scale_nm"])


def identity(row):
    return row["system"], row["replica"], row["origin"]


def eligible(prior, results):
    old_prefix = {identity(r): r for r in old.json_file(old.DEST / "prefixes.json")["rows"] if r["family"] == "T11"}
    rows = []
    max_gap = 0.
    for trial, _ in results["mdcath"]:
        threshold = native_scale(prior, "mdcath") * trial["n_residues"]**(1/3)
        radius = np.asarray(trial["radius"]).reshape(-1, 17)
        side = np.asarray(trial["shape"]).reshape(-1, 17, 3)
        static = {k: trial[k] for k in ("system", "replica", "cluster", "n_residues", "reference", "mass_share")}
        for origin, h, w in zip(ORIGINS, radius, side, strict=True):
            key = trial["system"], trial["replica"], origin
            if h[-1] > threshold:
                if key in old_prefix:
                    raise ValueError("T11 shape projection removed a registered risk")
                continue
            legacy = old_prefix.pop(key)
            max_gap = max(max_gap, float(np.max(np.abs(h - legacy["prefix_nm"]))))
            if legacy["threshold_nm"] != threshold:
                raise ValueError("T11 native threshold changed")
            rows.append(static | dict(origin=origin, threshold=threshold, radius=h.tolist(), shape=w.tolist()))
    if old_prefix or len(rows) != 564 or max_gap > 1e-12:
        raise ValueError("T11 shape input changed original risk or radius")
    return sorted(rows, key=identity), max_gap


def project(workers):
    cfg, prior = registered()
    io.committed(CONFIG)
    start = perf_counter()
    train = collect(prior, workers, "train")
    io.seal(TRAIN, dict(config=io.DIGEST(CONFIG), by_source={a: [r for r, _ in rows] for a, rows in train.items()},
                       wall_s=perf_counter()-start, worker_s={a: sum(t for _, t in rows) for a, rows in train.items()}))
    start = perf_counter()
    prefix = collect(prior, workers, "prefix")
    sorted_rows, max_gap = eligible(prior, prefix)
    bindings = {r["system"]: r["supports"] for r, _ in prefix["mdcath"]}
    io.seal(PREFIX, dict(config=io.DIGEST(CONFIG), rows=sorted_rows, bindings=bindings, radius_max_diff_nm=max_gap,
                        wall_s=perf_counter()-start, worker_s=sum(t for _, t in prefix["mdcath"])))


def encoded(row, prior):
    scale = native_scale(prior, "atlas") * row["n_residues"]**(1/3)
    return np.log(np.asarray(row["radius"]) / scale), shape.shape_coordinate(row["shape"]) - shape.shape_coordinate(row["reference"])


def representation_features(x, anisotropy, ref, share, arm):
    common = np.concatenate((x, ref, share), axis=1)
    if arm == "time":
        return common
    idx = REGIONS.index(arm)
    values = anisotropy[..., idx]
    weights = np.exp2(-np.arange(x.shape[1] - 1, -1, -1) / 2.)
    return np.column_stack((common, values[:, -1], values @ (weights / weights.sum())))


def fit_source(cfg, prior, source, rows):
    start = perf_counter()
    states, following = [], []
    probe_r, probe_y, static, shares = [], [], [], []
    for r in rows:
        target, side = encoded(r, prior)
        z = np.column_stack((target, side))
        windows = sliding_window_view(z, 18, axis=0).swapaxes(1, 2)
        states.append(windows[:, :-1])
        following.append(windows[:, -1:])
        n = len(target)
        t = np.arange(16, n - cfg["steps"], 3)
        threshold = native_scale(prior, source) * r["n_residues"]**(1/3)
        radius = np.asarray(r["radius"])
        t = t[radius[t] <= threshold]
        hits = radius[t[:, None] + np.arange(1, cfg["steps"]+1)] > threshold
        pair = hits[:, :-1] & hits[:, 1:]
        probe_y.append(np.where(pair.any(1), pair.argmax(1) + 1, cfg["leads"] + 1))
        probe_r.append(z[t[:, None] - np.arange(16, -1, -1)])
        static.extend([r["reference"]] * len(t))
        shares.extend([r["mass_share"]] * len(t))
    history, later = np.concatenate(states), np.concatenate(following)
    models = {}
    for w in cfg["widths"]:
        x = history[:, -w:]
        models[w] = {"time": MultiTimescaleMemory.fit(x[..., :1], later[..., :1],
            half_lives_ns=cfg["time_half_lives"], stride_ns=cfg["stride_ns"], ridge=cfg["ridge"])}
        for a, idx in zip(REGIONS, range(1, 4), strict=True):
            model = StreamingMemory.fit(x[..., [0, idx]], later[..., [0, idx]],
                half_life_ns=cfg["shape_half_life"], stride_ns=cfg["stride_ns"], ridge=cfg["ridge"])
            rec = model.transition
            triangular = np.linalg.cholesky(rec.noise @ rec.noise.T)
            models[w][a] = replace(model, transition=replace(rec, noise=triangular))
        if any(m.cached_scalars * 8 != cfg["budget_bytes"] for m in models[w].values()):
            raise ValueError("T11 compact layout uses incorrect deployed storage")
    probe = np.concatenate(probe_r)
    y = np.concatenate(probe_y)
    fitted = {}
    for a in ARMS:
        x = representation_features(probe[..., 0], probe[..., 1:], np.asarray(static), np.asarray(shares), a)
        design, truth = discrete_at_risk(x, y, last_identifiable=cfg["leads"])
        fitted[a] = HistGradientBoostingClassifier(max_iter=45, max_leaf_nodes=11, min_samples_leaf=100,
            learning_rate=.1, l2_regularization=5., early_stopping=False, random_state=41).fit(design, truth)
    return dict(rollout=models, rep=fitted, state_windows=len(history), rep_windows=len(y),
                rep_events=int(np.count_nonzero(y <= cfg["leads"]))), perf_counter() - start


def source_models(cfg, prior):
    archived = io.READZ(TRAIN)
    if archived["config"] != io.DIGEST(CONFIG):
        raise ValueError("T11 physical training provenance changed")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fit_source, cfg, prior, source, archived["by_source"][source]) for source in SOURCES]
        outputs = [f.result() for f in jobs]
    return {source: d for source, (d, _) in zip(SOURCES, outputs, strict=True)}, [t for _, t in outputs]


def curve(paths, threshold):
    yes = paths > threshold[:, None, None]
    return np.logical_or.accumulate(yes[..., 1:] & yes[..., :-1], axis=-1).mean(1)


def forecasts(cfg, prior, model, rows):
    encoded_rows = [encoded(row, prior) for row in rows]
    x, peer = (np.stack(a) for a in zip(*encoded_rows, strict=True))
    threshold = np.asarray([r["threshold"] for r in rows])
    scales = native_scale(prior, "atlas") * np.asarray([r["n_residues"]**(1/3) for r in rows])
    refs, shares = (np.asarray([r[k] for r in rows]) for k in ("reference", "mass_share"))
    aux_refs = shape.shape_coordinate(refs)
    keys = [("T11", r["system"], r["replica"], 0, r["origin"]) for r in rows]
    paired = {s: [transfer.innovations(keys, k)[0] for k in (s, s + 3183)] for s in SEEDS}
    cdf, physical, signatures = {}, {}, {}
    for source in SOURCES:
        m = model[source]
        for a in ARMS:
            features = representation_features(x, peer, refs, shares, a)
            cdf[f"{source}/rep/{a}"] = [hazard_cdf(m["rep"][a], features, last_identifiable=cfg["leads"]).tolist()]
        for w in cfg["widths"]:
            for a in ARMS:
                tag = f"{source}/{w}/{a}"
                primary, shapes, hashes = [], [], []
                index = REGIONS.index(a) if a != "time" else None
                h = x[:, -w:, None] if index is None else np.stack((x[:, -w:], peer[:, -w:, index]), axis=-1)
                for u, v in paired.values():
                    noise = u if index is None else np.concatenate((u, v), axis=-1)
                    raw = m["rollout"][w][a].generate_batch(h, noise)
                    radius = np.exp(raw[..., 0]) * scales[:, None, None]
                    if not np.isfinite(radius).all() or (radius <= 0.).any():
                        raise ValueError("T11 rollout generated invalid Rg")
                    primary.append(curve(radius, threshold).tolist())
                    path = radius
                    if index is not None:
                        g = expit(raw[..., 1] + aux_refs[:, index, None, None])
                        shapes.append(np.stack((g[..., -1].mean(1), g[..., -1].std(1)), axis=-1).tolist())
                        path = np.stack((radius, g), axis=-1)
                    hashes.append(sha256(np.ascontiguousarray(path).tobytes()).hexdigest())
                cdf[tag], signatures[tag] = primary, hashes
                if shapes:
                    physical[tag] = shapes
    return dict(cdf=cdf, shape_at_10ns=physical, paths=signatures)


def forecast():
    cfg, prior = registered()
    io.committed(TRAIN, PREFIX, CONFIG)
    start = perf_counter()
    model, cost = source_models(cfg, prior)
    with FIT.open("xb") as f:
        joblib.dump(model, f, compress=3)
    wall = perf_counter() - start
    start = perf_counter()
    p = forecasts(cfg, prior, model, io.READZ(PREFIX)["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), train=io.DIGEST(TRAIN), prefix=io.DIGEST(PREFIX), fit=io.DIGEST(FIT),
        stats={s: {k: v for k, v in m.items() if k.endswith(("windows", "events"))} for s, m in model.items()},
        fit_s=wall, fit_worker_s=cost, predict_s=perf_counter()-start, **p))


def checked():
    io.committed(CONFIG, TRAIN, PREFIX, FIT, PRED)
    pred = io.READZ(PRED)
    if any(io.DIGEST(p) != pred[k] for k, p in (("config", CONFIG), ("train", TRAIN), ("prefix", PREFIX), ("fit", FIT))):
        raise ValueError("sealed T11 shape predictions changed")
    return pred


def native_truth(prior, workers):
    cases = collect(prior, workers, "future")["mdcath"]
    return {(r["system"], r["replica"], o): (rg, side) for r, _ in cases
            for o, rg, side in zip(ORIGINS, np.asarray(r["radius"]).reshape(-1, 10),
                                   np.asarray(r["shape"]).reshape(-1, 10, 3), strict=True)}


def risks(cfg, prior, pred, rows, workers):
    truth = native_truth(prior, workers)
    archived = {identity(r): r for r in old.json_file(old.DEST / "scores.json")["rows"] if r["family"] == "T11"}
    curves = {a: np.asarray(p) for a, p in pred["cdf"].items()}
    measured = {a: np.asarray(p) for a, p in pred["shape_at_10ns"].items()}
    out = []
    max_gap = 0.
    for i, r in enumerate(rows):
        key = identity(r)
        rg, peers = truth[key]
        reference = archived.pop(key)
        max_gap = max(max_gap, float(np.max(np.abs(rg - reference["truth"]))))
        yes = rg > r["threshold"]
        cdf = np.logical_or.accumulate(yes[:-1] & yes[1:])
        lead = int(np.argmax(cdf)) + 1 if cdf.any() else None
        if lead != reference["event_lead"] or len(cdf) != cfg["leads"]:
            raise ValueError("native T11 first-passage outcomes changed")
        scores = {a: np.square(p[:, i] - cdf).mean(axis=1).tolist() for a, p in curves.items()}
        scores.update({a: reference["scores"][a] for a in REFS})
        shape_avg = {a: p[:, i].mean(0).tolist() for a, p in measured.items()}
        out.append(dict(identity=list(key), cluster=r["cluster"], onset=lead, rg=rg.tolist(),
                        native_shape=peers.tolist(), predicted_shape=shape_avg, scores=scores))
    if archived or len(out) != 564 or sum(r["onset"] is not None for r in out) != 58 or max_gap > 1e-12:
        raise ValueError("native T11 label parity or original risk denominator failed")
    return out, max_gap


def summarize(cfg, rows):
    grouped = defaultdict(list)
    arms = sorted(rows[0]["scores"])
    for r in rows:
        grouped[r["cluster"]].append([np.mean(r["scores"][a]) for a in arms])
    per_cluster = np.asarray([np.mean(grouped[a], axis=0) for a in sorted(grouped)])
    mean = dict(zip(arms, per_cluster.mean(0).tolist(), strict=True))
    sample = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(grouped), size=(cfg["bootstrap_draws"], len(grouped)))
    contrasts = {}
    for source in SOURCES:
        for w in (*cfg["widths"], "rep"):
            base = f"{source}/{w}"
            for a in REGIONS:
                key = base + "/" + a
                checks = [base + "/time"]
                if a == "outer":
                    checks.append(base + "/inner")
                if w != "rep":
                    checks += [source + f"_var{w}", source + f"_ema{w}", f"mdcath_var{w}"]
                for b in dict.fromkeys(checks):
                    d = per_cluster[:, arms.index(key)] - per_cluster[:, arms.index(b)]
                    ci = np.quantile(d[sample].mean(axis=1), [.025, .975])
                    contrasts[key + " vs " + b] = dict(delta=float(d.mean()), ci95=ci.tolist(),
                        margin_pass=bool(d.mean() <= -cfg["minimum_brier_improvement"] and ci[1] < 0.))
    native_shape_average = np.mean([np.mean([r["native_shape"][-1] for r in rows if r["cluster"] == c], axis=0)
                                     for c in sorted(grouped)], axis=0).tolist()
    predicted_shape = {a: np.mean([np.mean([r["predicted_shape"][a] for r in rows if r["cluster"] == c], axis=0)
                                  for c in sorted(grouped)], axis=0).tolist() for a in rows[0]["predicted_shape"]}
    return dict(clusters=len(grouped), windows=len(rows), runs=len({tuple(r["identity"][:2]) for r in rows}),
        events=sum(r["onset"] is not None for r in rows), mean=mean, contrasts=contrasts,
        native_shape_at_10ns=native_shape_average, predicted_shape_at_10ns=predicted_shape)


def score(workers):
    cfg, prior = registered()
    pred = checked()
    start = perf_counter()
    raw, gap = risks(cfg, prior, pred, io.READZ(PREFIX)["rows"], workers)
    io.seal(RAW, raw)
    summary = summarize(cfg, raw)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), label_max_diff_nm=gap,
        wall_s=perf_counter()-start, result=summary))
    print(summary["mean"], flush=True)


def verify(workers):
    cfg, prior = registered()
    pred = checked()
    start = perf_counter()
    prefix = io.READZ(PREFIX)
    fresh = collect(prior, workers, "prefix")
    rows, gap = eligible(prior, fresh)
    bindings = {r["system"]: r["supports"] for r, _ in fresh["mdcath"]}
    if (rows, gap, bindings) != (prefix["rows"], prefix["radius_max_diff_nm"], prefix["bindings"]):
        raise ValueError("T11 shape prefix or binding differs on native replay")
    train = collect(prior, workers, "train")
    if {a: [r for r, _ in rs] for a, rs in train.items()} != io.READZ(TRAIN)["by_source"]:
        raise ValueError("T11 shape train projection differed on replay")
    model, _ = source_models(cfg, prior)
    options = (joblib.load(FIT), model)
    for option in options:
        replay = forecasts(cfg, prior, option, rows)
        if any(pred[k] != v for k, v in replay.items()):
            raise ValueError("replayed T11 model generated different physical paths or probabilities")
    risks_, error = risks(cfg, prior, pred, rows, workers)
    saved = old.json_file(SUMMARY)
    if risks_ != io.READZ(RAW) or (summarize(cfg, risks_), error) != (saved["result"], saved["label_max_diff_nm"]):
        raise ValueError("replayed T11 original risk differs")
    hashes = sum(len(v) for v in pred["paths"].values())
    io.WRITE(AUDIT, dict(exact=True, batches=hashes, generated_paths=hashes * len(rows) * cfg["draws"],
        windows=len(rows), tracks=["mdcath320_development"], wall_s=perf_counter()-start))
    print("exact T11 cross-source refit, native paths and risk replay", len(rows), hashes, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("freeze", "forecast"):
        {"freeze": freeze, "forecast": forecast}[args.stage]()
    else:
        {"project": project, "score": score, "verify": verify}[args.stage](args.workers)
