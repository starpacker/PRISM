"""Learn a single auditable T11 layout decision from replica-separated rollouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.streaming_memory import StreamingMemory
from prism.v3 import t11_layout_policy as policy, t11_shape_feedback as feedback
from scripts import v3_t11_shape_feedback as parent


shape, io = parent.previous, parent.io
DEST = parent.DEST.with_name("mdcath_v3_t11_layout_policy_v1")
CONFIG, PREFIX, FIT, TEACHER, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "prefixes.json.gz", "fit.joblib", "teacher.json.gz", "forecast.json.gz", "scores.json.gz",
    "summary.json", "audit.json"))
ROLES = ("time", "static", "global", "outer", "inner")
TRACKS = ("replica3", "replica4", "unseen")
STRATEGIES = ("fixed", "target", "full", "swap")


def registration():
    return io.READZ(shape.TRAIN)["by_source"]["mdcath"]


def freeze():
    base = parent.config()
    by_replica = Counter(r["replica"] for r in registration())
    groups = sorted({r["cluster"] for r in registration()}, key=lambda g: sha256(("t11-layout-01/" + g).encode()).hexdigest())
    if len(groups) != 60 or by_replica != {0: 60, 1: 56, 2: 58, 3: 58, 4: 58}:
        raise ValueError("T11 layout policy source registration changed")
    files = (Path(__file__), Path(policy.__file__), Path(feedback.__file__), parent.CONFIG, parent.SUMMARY,
             shape.TRAIN, shape.PREFIX, shape.CONFIG, shape.old.DEST / "scores.json")
    keys = ("origins", "draws", "leads", "steps", "stride_ns", "minimum_brier_improvement", "innovation_seeds",
            "bootstrap_seed", "bootstrap_draws")
    io.WRITE(CONFIG, dict(**{k: base[k] for k in keys}, base=io.support.git("rev-parse", "HEAD"),
        source_hashes={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in files},
        folds={g: i % 4 for i, g in enumerate(groups)}, fit_replicas=[0, 1, 2], eval_replicas=[3, 4],
        teacher_origins=list(range(16, 241, 5)), roles=ROLES, strategies=STRATEGIES, physical_feedback="both",
        ridge=.25, dynamic_budget_bytes=32, history_frames=3,
        contract="Fit all physical kernels and ranking training exclusively on R0/R1/R2. Four grouped folds "
                 "generate out-of-fit candidate Brier labels for the ranker. All actions use the same target "
                 "and fixed drift-and-dispersion family. Train ridge on per-window increments relative to "
                 "the time action, weighting sequence clusters equally. Predeclare fixed best role, a "
                 "common static and target-history ranker, and region-swap steering. Selected layouts are "
                 "resolved after target is retained. Independent replica risks use the unchanged T11 "
                 "eligibility, origins and metric. Separately score the original unseen development track. "
                 "Confirmation trajectories remain sealed."))


def config():
    cfg = shape.old.json_file(CONFIG)
    if any(io.DIGEST(Path(p)) != h for p, h in cfg["source_hashes"].items()):
        raise ValueError("T11 policy dependency provenance changed")
    return cfg


def pack(cfg, native, source_rows, origins):
    packets = []
    for r in source_rows:
        radius = np.asarray(r["radius"])
        _, auxiliary = shape.encoded(r, native)
        threshold = shape.native_scale(native, "mdcath") * r["n_residues"]**(1/3)
        static = {k: r[k] for k in ("system", "replica", "cluster", "n_residues", "reference", "mass_share")}
        for o in origins:
            if radius[o] <= threshold:
                part = slice(o + 1 - cfg["history_frames"], o + 1)
                packets.append(static | dict(origin=o, threshold=threshold, radius=radius[part].tolist(),
                                             peer=auxiliary[part].tolist()))
    return sorted(packets, key=shape.identity)


def evaluation_prefixes(cfg):
    _, native = shape.registered()
    rows = registration()
    result = {f"replica{j}": pack(cfg, native, [r for r in rows if r["replica"] == j], cfg["origins"])
              for j in cfg["eval_replicas"]}
    unseen = io.READZ(shape.PREFIX)["rows"]
    result["unseen"] = [{k: v for k, v in r.items() if k not in ("radius", "shape")} |
        dict(radius=r["radius"][-3:], peer=shape.encoded(r, native)[1][-3:].tolist()) for r in unseen]
    bindings = {r["system"]: r["supports"] for r in rows} | io.READZ(shape.PREFIX)["bindings"]
    if len(unseen) != 564 or {r["cluster"] for r in unseen} & set(cfg["folds"]):
        raise ValueError("T11 policy unseen identities overlap development and training")
    return dict(rows=result, bindings=bindings)


def project():
    cfg = config()
    io.committed(CONFIG)
    io.seal(PREFIX, dict(config=io.DIGEST(CONFIG), **evaluation_prefixes(cfg)))


def physical_fit(rows, native):
    value, static = [], []
    for r in rows:
        _, peer = shape.encoded(r, native)
        physical = np.column_stack((r["radius"], peer))
        cells = sliding_window_view(physical, 4, axis=0).swapaxes(1, 2)[14:]
        value.append(cells)
        static.extend([parent.meta(r)] * len(cells))
    x, meta = np.concatenate(value), np.asarray(static)
    rg = x[:, :-1, 0]
    target = x[:, -1, 0]
    anchor = StreamingMemory.fit(rg[..., None], target[:, None, None], half_life_ns=2., stride_ns=1., ridge=1e-4)
    models = {r: feedback.fit(anchor, rg, None, meta, target, None, r) for r in ROLES[:2]}
    for j, role in enumerate(ROLES[2:], start=1):
        models[role] = feedback.fit(anchor, rg, x[:, :-1, j], meta, target, x[:, -1, j], "shape")
    return dict(anchor=anchor, models=models, cases=len(rows), transitions=len(x))


def physical_inputs(rows):
    return (np.asarray([r["radius"] for r in rows]), np.asarray([r["peer"] for r in rows]),
            np.asarray([parent.meta(r) for r in rows]), np.asarray([r["threshold"] for r in rows]))


def conditional_paths(cfg, physical, rows):
    rg, peer, static, thresholds = physical_inputs(rows)
    keys = [("T11", r["system"], r["replica"], 0, r["origin"]) for r in rows]
    anchor, models = physical["anchor"], physical["models"]
    forecasts, hashes = [], []
    for seed in cfg["innovation_seeds"]:
        rnd, extra = [shape.transfer.innovations(keys, s)[0] for s in (seed, seed + 3183)]
        noise = np.concatenate((rnd, extra), axis=-1)
        probs, signatures = [], []
        for a in ROLES:
            bind = peer[..., ROLES.index(a) - 2] if a in ROLES[2:] else None
            paths, _ = feedback.rollout(anchor, models[a], rg, bind, static, noise, cfg["physical_feedback"])
            if not np.isfinite(paths).all() or np.min(paths[..., 0]) <= 0.:
                raise ValueError("policy physical rollout generated invalid Rg or anisotropy")
            probs.append(shape.curve(paths[..., 0], thresholds))
            signatures.append(sha256(np.ascontiguousarray(paths).tobytes()).hexdigest())
        forecasts.append(np.stack(probs, axis=1))
        hashes.append(signatures)
    return np.stack(forecasts), hashes


def outcomes(rows, originals, cfg):
    labels = []
    for r in rows:
        k = r["system"], r["replica"]
        future = np.asarray(originals[k]["radius"])[r["origin"]+1:r["origin"]+1+cfg["steps"]]
        gt = future > r["threshold"]
        labels.append(np.logical_or.accumulate(gt[1:] & gt[:-1]))
    return np.asarray(labels)


def teach(cfg):
    _, native = shape.registered()
    allowed = [r for r in registration() if r["replica"] in cfg["fit_replicas"]]
    index = {(r["system"], r["replica"]): r for r in allowed}
    stored, checks = [], []
    for i in range(4):
        train, left = ([r for r in allowed if (cfg["folds"][r["cluster"]] == i) == keep] for keep in (False, True))
        if {r["cluster"] for r in train} & {r["cluster"] for r in left}:
            raise ValueError("T11 teacher folds overlap")
        model = physical_fit(train, native)
        packet = pack(cfg, native, left, cfg["teacher_origins"])
        curve, hashes = conditional_paths(cfg, model, packet)
        truth = outcomes(packet, index, cfg)
        risk = np.square(curve - truth[None, :, None, :]).mean(axis=(0, 3))
        stored.extend(r | dict(risks=v.tolist(), event=bool(event)) for r, v, event in
                      zip(packet, risk, truth[:, -1], strict=True))
        checks.append(dict(fold=i, fitted=sorted({r["cluster"] for r in train}),
                           teacher=sorted({r["cluster"] for r in left}), teacher_windows=len(packet),
                           fit_trajectories=model["cases"], fit_transitions=model["transitions"], hashes=hashes))
    base = physical_fit(allowed, native)
    density = Counter(r["cluster"] for r in stored)
    weights = np.asarray([1. / density[r["cluster"]] for r in stored])
    score = np.asarray([r["risks"] for r in stored])
    rg, peer, static, threshold = physical_inputs(stored)
    rankers = {r: policy.fit(policy.features(rg, peer, static, threshold, ROLES, r), score, weights, ridge=cfg["ridge"])
               for r in ("target", "full")}
    mean = np.average(score, weights=weights, axis=0)
    model = dict(physical=base, rankers=rankers, fixed_index=int(mean.argmin()))
    return model, dict(folds=checks, rows=stored, fixed_risks=dict(zip(ROLES, mean.tolist(), strict=True)))


def fit():
    cfg = config()
    io.committed(CONFIG, PREFIX)
    start = perf_counter()
    m, raw = teach(cfg)
    with FIT.open("xb") as f:
        joblib.dump(m, f, compress=3)
    io.seal(TEACHER, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), wall_s=perf_counter()-start, **raw))


def select(model, rows):
    rg, peer, static, threshold = physical_inputs(rows)
    r = {a: policy.risks(model["rankers"]["full" if a == "swap" else a],
                        policy.features(rg, peer, static, threshold, ROLES, a))
         for a in STRATEGIES if a != "fixed"}
    actions = {a: np.asarray(ROLES)[x.argmin(1)].tolist() for a, x in r.items()}
    actions["fixed"] = [ROLES[model["fixed_index"]]] * len(rows)
    return dict(actions=actions, gains={a: (-x).tolist() for a, x in r.items()})


def predict(cfg, model, prefixes):
    result = {}
    for track in TRACKS:
        data = prefixes[track]
        cdf, hashes = conditional_paths(cfg, model["physical"], data)
        result[track] = dict(**select(model, data), cdf=cdf.tolist(), hashes=hashes)
    return result


def forecast():
    cfg = config()
    io.committed(CONFIG, PREFIX, FIT, TEACHER)
    pack = io.READZ(TEACHER)
    prefixes = io.READZ(PREFIX)
    if pack["fit"] != io.DIGEST(FIT) or pack["config"] != io.DIGEST(CONFIG) or prefixes["config"] != pack["config"]:
        raise ValueError("T11 policy fitting and evaluation provenance changed")
    start = perf_counter()
    pred = predict(cfg, joblib.load(FIT), prefixes["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), prefix=io.DIGEST(PREFIX), tracks=pred,
                      elapsed_s=perf_counter()-start))


def checked():
    io.committed(CONFIG, PREFIX, FIT, TEACHER, PRED)
    p = io.READZ(PRED)
    if any(p[k] != io.DIGEST(v) for k, v in (("config", CONFIG), ("fit", FIT), ("prefix", PREFIX))):
        raise ValueError("sealed T11 decisions and forecasts changed")
    return p


def independent_scores(cfg, p, prefixes, workers):
    _, native = shape.registered()
    older = {shape.identity(r): r for r in shape.old.json_file(shape.old.DEST/"scores.json")["rows"] if r["family"] == "T11"}
    native_future = shape.native_truth(native, workers)
    allowed = {(r["system"], r["replica"]): r for r in registration() if r["replica"] in cfg["eval_replicas"]}
    result = {}
    for track in TRACKS:
        rows = prefixes[track]
        forecast = p["tracks"][track]
        if track == "unseen":
            values = np.asarray([native_future[shape.identity(r)][0] for r in rows])
            yes = values > np.asarray([r["threshold"] for r in rows])[:, None]
            truth = np.logical_or.accumulate(yes[:, 1:] & yes[:, :-1], axis=1)
            for r, hits in zip(rows, truth, strict=True):
                onset = int(hits.argmax()) + 1 if hits.any() else None
                if older.pop(shape.identity(r))["event_lead"] != onset:
                    raise ValueError("unseen T11 policy changed original events")
        else:
            truth = outcomes(rows, allowed, cfg)
        cdf = np.asarray(forecast["cdf"])
        risks = np.square(cdf - truth[None, :, None, :]).mean(axis=(0, 3))
        output = []
        for i, (r, risk) in enumerate(zip(rows, risks, strict=True)):
            base = dict(zip(ROLES, risk.tolist(), strict=True))
            chosen = {a: forecast["actions"][a][i] for a in STRATEGIES}
            output.append(dict(identity=list(shape.identity(r)), cluster=r["cluster"], event=bool(truth[i, -1]),
                selected=chosen, brier=base | {a: base[role] for a, role in chosen.items()} | {"oracle": min(base.values())}))
        result[track] = output
    if older or len(result["unseen"]) != 564 or sum(r["event"] for r in result["unseen"]) != 58:
        raise ValueError("unseen T11 policy denominator changed")
    return result


def summarize(cfg, results):
    arms = (*ROLES, *STRATEGIES, "oracle")
    output = {}
    for track, rows in results.items():
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["cluster"]].append([r["brier"][a] for a in arms])
        means = np.asarray([np.mean(grouped[g], axis=0) for g in sorted(grouped)])
        samples = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(grouped), size=(cfg["bootstrap_draws"], len(grouped)))
        contrasts = {}
        for name in (*STRATEGIES, "oracle"):
            for baseline in ("time", "static", "fixed", "target", "swap"):
                if name == baseline:
                    continue
                v = means[:, arms.index(name)] - means[:, arms.index(baseline)]
                contrasts[name+"-"+baseline] = dict(delta=float(v.mean()),
                    ci95=np.quantile(v[samples].mean(1), [.025, .975]).tolist())
        output[track] = dict(clusters=len(grouped), windows=len(rows), events=sum(r["event"] for r in rows),
            means=dict(zip(arms, means.mean(0).tolist(), strict=True)), contrasts=contrasts,
            actions={a: dict(Counter(r["selected"][a] for r in rows)) for a in STRATEGIES},
            swap_changes=sum(r["selected"]["full"] != r["selected"]["swap"] for r in rows),
            repeats=len({tuple(r["identity"][:2]) for r in rows}))
    return output


def score(workers):
    cfg, p = config(), checked()
    start = perf_counter()
    records = independent_scores(cfg, p, io.READZ(PREFIX)["rows"], workers)
    io.seal(RAW, records)
    stats = summarize(cfg, records)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), results=stats, elapsed_s=perf_counter()-start))
    for a, x in stats.items():
        print(a, x["windows"], x["means"], flush=True)


def verify(workers):
    cfg, p = config(), checked()
    start = perf_counter()
    prefix = io.READZ(PREFIX)
    if any(prefix[k] != v for k, v in evaluation_prefixes(cfg).items()):
        raise ValueError("T11 native prefix or physical binding changed on replay")
    fresh, teacher = teach(cfg)
    archive = io.READZ(TEACHER)
    if any(archive[k] != v for k, v in teacher.items()):
        raise ValueError("T11 grouped OOF teacher did not replay")
    for f in (joblib.load(FIT), fresh):
        if predict(cfg, f, prefix["rows"]) != p["tracks"]:
            raise ValueError("T11 layouts and generated paths did not replay")
    rows = independent_scores(cfg, p, prefix["rows"], workers)
    if rows != io.READZ(RAW) or summarize(cfg, rows) != shape.old.json_file(SUMMARY)["results"]:
        raise ValueError("T11 final independent tracks failed scoring replay")
    io.WRITE(AUDIT, dict(exact=True, windows={a: len(v) for a, v in rows.items()},
        hashes=sum(len(ROLES)*len(cfg["innovation_seeds"]) for _ in rows), elapsed_s=perf_counter()-start))
    print("exact policy, teacher and native risks replay", {a: len(v) for a, v in rows.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "fit", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("score", "verify"):
        {"score": score, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "project": project, "fit": fit, "forecast": forecast}[args.stage]()
