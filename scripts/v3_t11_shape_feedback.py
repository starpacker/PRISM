"""Audit shape drift and dispersion against the exact registered T11 EMA paths."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit

from prism.v3 import t11_shape_feedback as feedback
from scripts import v3_t11_cross_source_shape as previous


io = previous.io
DEST = previous.DEST.with_name("mdcath_v3_t11_shape_feedback_v1")
CONFIG, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "fit.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ANCHOR = previous.old.DEST / "controls.joblib"
ROLES = ("static", "time", *previous.REGIONS)
MODES = {a: ("mean", "scale", "both") for a in ROLES}
ARMS = ("anchor", *(f"{a}/{mode}" for a in ROLES for mode in MODES[a]))


def freeze():
    old, _ = previous.registered()
    entries = (Path(__file__), Path(feedback.__file__), previous.CONFIG, previous.TRAIN, previous.PREFIX,
               previous.SUMMARY, ANCHOR, previous.old.DEST / "prefixes.json", previous.old.DEST / "scores.json")
    keys = ("origins", "innovation_seeds", "draws", "leads", "steps", "minimum_brier_improvement", "stride_ns",
            "bootstrap_seed", "bootstrap_draws")
    io.WRITE(CONFIG, dict(**{k: old[k] for k in keys}, source_commit=io.support.git("rev-parse", "HEAD"),
        files={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in entries}, arms=ARMS, observed_frames=3,
        modes=MODES, bytes=32, base_bytes=16,
        calendar="All both-source fits use exactly the prior training source projections. The already opened "
                 "mdCATH 320 K development track is reused without fitting. Analysis excludes confirmatory data.",
        mechanics="Start from the bit-exact raw-nm EMA3 transition. Test capped shift of conditional mean, "
                  "dispersion, or both. Shift bound is half of base sigma. Sigma multiplier is limited to "
                  "[0.5,1.6]. Role-specific heads fit only physical next-state residuals with fixed ridge and "
                  "Gamma regressions. All models share common static mass/length and reference anisotropy. "
                  "Time adds mean and mean-square past Rg changes. Shape adds two shape scalars and generates "
                  "both Rg and shape. Zero feedback still generates shape and must preserve target exactly.",
        readout="Original two-frame onset at nine identifiable leads and same common random numbers. "
                "First-step physical Gaussian NLL is separate; no next-state or label input during rollout. "
                "Report all prespecified contrasts separately with cluster intervals and original minimum effect."))


def config():
    cfg = previous.old.json_file(CONFIG)
    if any(io.DIGEST(Path(p)) != h for p, h in cfg["files"].items()):
        raise ValueError("T11 shape feedback dependencies differ from frozen config")
    return cfg


def meta(r):
    return [np.log(r["n_residues"]), *r["reference"], r["mass_share"][1]]


def anchors():
    reference = joblib.load(ANCHOR)
    return {s: reference["T11", 0, s]["ema3"] for s in previous.SOURCES}


def fit_models():
    rows = io.READZ(previous.TRAIN)["by_source"]
    _, native = previous.registered()
    result = {}
    for source, anchor in anchors().items():
        start = perf_counter()
        radius, side, constants = [], [], []
        for r in rows[source]:
            observed = np.asarray(r["radius"])
            _, extra = previous.encoded(r, native)
            # Preserve the strong anchor's registered fit origins and final three frames.
            stack = np.column_stack((observed, extra))
            windows = sliding_window_view(stack, 4, axis=0).swapaxes(1, 2)[14:]
            radius.append(windows[..., 0])
            side.append(windows[..., 1:])
            constants.extend([meta(r)] * len(windows))
        physical = np.concatenate(radius)
        peers = np.concatenate(side)
        constants = np.asarray(constants)
        models = {role: feedback.fit(anchor, physical[:, :-1], None, constants, physical[:, -1], None, role)
                  for role in ("static", "time")}
        for a, j in zip(previous.REGIONS, range(3), strict=True):
            models[a] = feedback.fit(anchor, physical[:, :-1], peers[:, :-1, j], constants, physical[:, -1],
                                     peers[:, -1, j], "shape")
        result[source] = dict(models=models, training_cases=len(rows[source]), fit_steps=len(physical),
                              fit_s=perf_counter() - start)
    return result


def fit():
    config()
    io.committed(CONFIG)
    io.WRITE(FIT, dict(config=io.DIGEST(CONFIG), by_source=fit_models()))


def prefix_data(rows):
    archived = {previous.identity(r): r["prefix_nm"] for r in previous.old.json_file(
        previous.old.DEST / "prefixes.json")["rows"] if r["family"] == "T11"}
    if len(rows) != 564 or len(archived) != 564:
        raise ValueError("T11 shape feedback prefixes differ from the registered denominator")
    rg = np.asarray([archived.pop(previous.identity(r))[-3:] for r in rows])
    _, native = previous.registered()
    peers = np.asarray([previous.encoded(r, native)[1][-3:] for r in rows])
    return rg, peers, np.asarray([meta(r) for r in rows])


def generate(cfg, by_source, rows):
    rg, peers, constants = prefix_data(rows)
    thresholds = np.asarray([r["threshold"] for r in rows])
    keys = [("T11", r["system"], r["replica"], 0, r["origin"]) for r in rows]
    noise = [(previous.transfer.innovations(keys, seed)[0], previous.transfer.innovations(keys, seed + 3183)[0])
             for seed in cfg["innovation_seeds"]]
    refs = previous.shape.shape_coordinate(np.asarray([r["reference"] for r in rows]))
    cdf, paths, law, shape_end = {}, {}, {}, {}
    for source, anchor in anchors().items():
        physical = by_source[source]["models"]
        for arm in ARMS:
            role, mode = ("global", "zero") if arm == "anchor" else arm.split("/")
            idx = previous.REGIONS.index(role) if role in previous.REGIONS else None
            side = None if idx is None else peers[..., idx]
            key = f"{source}/{arm}"
            cdf[key], paths[key] = [], []
            if idx is not None:
                shape_end[key] = []
            for target, extra in noise:
                path, first = feedback.rollout(anchor, physical[role], rg, side, constants,
                    np.concatenate((target, extra), axis=-1), mode)
                radius = path[..., 0].copy()
                if arm == "anchor" and not np.array_equal(radius, anchor.generate_batch(rg[..., None], target)[..., 0]):
                    raise ValueError("zero feedback changed a strong T11 EMA path")
                if not np.isfinite(path).all() or np.min(radius) <= 0.:
                    raise ValueError("T11 shape feedback produced an invalid state")
                if key in law and not np.array_equal(law[key], first):
                    raise ValueError("first-step Gaussian law depends on rollout seed")
                law[key] = first.tolist()
                if idx is not None:
                    path[..., 1] = expit(path[..., 1] + refs[:, idx, None, None])
                    shape_end[key].append(path[..., -1, 1].mean(axis=1).tolist())
                cdf[key].append(previous.curve(radius, thresholds).tolist())
                hashed = path if idx is not None else radius
                paths[key].append(sha256(np.ascontiguousarray(hashed).tobytes()).hexdigest())
    return dict(cdf=cdf, paths=paths, first_gaussian=law, shape_end=shape_end)


def forecast():
    cfg = config()
    io.committed(CONFIG, FIT)
    recorded = previous.old.json_file(FIT)
    if recorded["config"] != io.DIGEST(CONFIG):
        raise ValueError("feedback fit lost frozen configuration")
    start = perf_counter()
    results = generate(cfg, recorded["by_source"], io.READZ(previous.PREFIX)["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), elapsed_s=perf_counter()-start, **results))


def checked():
    io.committed(CONFIG, FIT, PRED)
    p = io.READZ(PRED)
    if (p["config"], p["fit"]) != (io.DIGEST(CONFIG), io.DIGEST(FIT)):
        raise ValueError("sealed T11 feedback prediction hashes changed")
    return p


def scored(cfg, p, rows, workers):
    _, native = previous.registered()
    truth = previous.native_truth(native, workers)
    old = {previous.identity(r): r for r in previous.old.json_file(previous.old.DEST / "scores.json")["rows"]
           if r["family"] == "T11"}
    cdf = {a: np.asarray(x) for a, x in p["cdf"].items()}
    law = {a: np.asarray(x) for a, x in p["first_gaussian"].items()}
    radius_gaps, brier_gaps = [], []
    results = []
    for i, r in enumerate(rows):
        key = previous.identity(r)
        y, _ = truth[key]
        original = old.pop(key)
        radius_gaps.append(max(abs(np.asarray(original["truth"]) - y)))
        event = y > r["threshold"]
        cumulative = np.logical_or.accumulate(event[1:] & event[:-1])
        onset = int(np.argmax(cumulative)) + 1 if cumulative.any() else None
        if onset != original["event_lead"]:
            raise ValueError("T11 feedback changed original event labels")
        brier = {a: np.square(x[:, i] - cumulative).mean(axis=1).tolist() for a, x in cdf.items()}
        for source in previous.SOURCES:
            anchor = np.asarray(brier[source+"/anchor"])
            brier_gaps.append(max(abs(anchor - original["scores"][source+"_ema3"])))
        likelihood = {a: float(.5 * np.log(2.*np.pi) + np.log(sd) + .5*((y[0] - mu)/sd)**2)
                      for a, x in law.items() for mu, sd in [x[i]]}
        results.append(dict(identity=list(key), cluster=r["cluster"], onset=onset, brier=brier, nll=likelihood))
    if old or len(results) != 564 or sum(r["onset"] is not None for r in results) != 58 or max(brier_gaps) > 1e-12:
        raise ValueError("T11 feedback scores did not preserve risk denominator or anchor baseline")
    return results, dict(rg_nm=float(max(radius_gaps)), baseline_brier=float(max(brier_gaps)))


def summarize(cfg, rows):
    groups = defaultdict(list)
    arms = sorted(rows[0]["brier"])
    for r in rows:
        groups[r["cluster"]].append([[np.mean(r["brier"][a]) for a in arms], [r["nll"][a] for a in arms]])
    by_group = np.array([np.mean(groups[c], axis=0) for c in sorted(groups)])
    indices = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(groups), size=(cfg["bootstrap_draws"], len(groups)))
    contrasts = {}
    for source in previous.SOURCES:
        for a in ARMS[1:]:
            role, mode = a.split("/")
            controls = ["anchor"]
            if role in previous.REGIONS:
                controls.extend([f"time/{mode}", f"static/{mode}"])
            if role == "outer":
                controls.append(f"inner/{mode}")
            for control in controls:
                key, ref = f"{source}/{a}", f"{source}/{control}"
                diff = by_group[..., arms.index(key)] - by_group[..., arms.index(ref)]
                confidence = np.quantile(diff[indices].mean(1), [.025, .975], axis=0)
                contrasts[key + " vs " + ref] = {k: dict(delta=float(diff[:, j].mean()), ci95=confidence[:, j].tolist())
                    for j, k in enumerate(("brier", "nll"))}
    m = by_group.mean(0)
    means = {k: dict(zip(arms, ar.tolist(), strict=True)) for k, ar in zip(("brier", "nll"), m, strict=True)}
    anchor_margin_pass = [k for k, v in contrasts.items() if k.endswith("/anchor") and
                          v["brier"]["delta"] <= -cfg["minimum_brier_improvement"] and v["brier"]["ci95"][1] < 0.]
    return dict(**means, contrasts=contrasts, anchor_margin_pass=anchor_margin_pass, clusters=len(groups), windows=len(rows),
                runs=len({tuple(r["identity"][:2]) for r in rows}), events=sum(r["onset"] is not None for r in rows))


def score(workers):
    cfg, p = config(), checked()
    start = perf_counter()
    rows, parity = scored(cfg, p, io.READZ(previous.PREFIX)["rows"], workers)
    io.seal(RAW, rows)
    stats = summarize(cfg, rows)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), parity=parity,
                           wall_s=perf_counter()-start, result=stats))
    print(stats["brier"], stats["anchor_margin_pass"], flush=True)


def verify(workers):
    cfg, p = config(), checked()
    start = perf_counter()
    data = previous.old.json_file(FIT)["by_source"]
    fresh = fit_models()
    if any({k: v for k, v in data[s].items() if k != "fit_s"} != {k: v for k, v in fresh[s].items() if k != "fit_s"}
           for s in previous.SOURCES):
        raise ValueError("T11 feedback physical parameters did not replay")
    rows = io.READZ(previous.PREFIX)["rows"]
    new = generate(cfg, fresh, rows)
    if any(p[k] != v for k, v in new.items()):
        raise ValueError("T11 feedback physical paths or first-step laws did not replay")
    replay, parity = scored(cfg, p, rows, workers)
    summary = previous.old.json_file(SUMMARY)
    if (replay, summarize(cfg, replay), parity) != (io.READZ(RAW), summary["result"], summary["parity"]):
        raise ValueError("T11 feedback physical and task scores did not replay")
    batches = sum(map(len, p["paths"].values()))
    io.WRITE(AUDIT, dict(exact=True, batches=batches, paths=batches*len(rows)*cfg["draws"], windows=len(rows),
                         wall_s=perf_counter()-start))
    print("exact drift and dispersion refit and path replay", len(rows), batches, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("score", "verify"):
        {"score": score, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "forecast": forecast}[args.stage]()
