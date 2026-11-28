"""Isolate readout and source dynamics on frozen native T03 layouts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from prism.v2.proposed_t03_rollout import bridge_angles, bridge_features
from scripts import v3_score_t03_angular_dwell as run


DEST = run.DEST.with_name("atlas_v3_t03_readout_audit_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
MATRIX, PARENT, PHYSICAL = run.matrix, run.parent, run.physical
DIRECT, SWAPPED = run.LAYOUTS
ENGINES = ("shared", "ar_var", "dwell")
ARMS = ("original", "static_reference", "frozen_first", "shuffled_leads")
TRUTH = PARENT.REFERENCE / "raw.json.gz"
DIGEST, WRITE, READZ, ARTIFACT = run.DIGEST, run.WRITE, run.READZ, run.artifact


def seed_for(*parts):
    key = ":".join(map(str, parts)).encode()
    return int.from_bytes(sha256(key).digest()[:8], "big")


def shuffle_leads(angles, seed):
    """Keep every empirical lead marginal, permuting whole lead columns over draws."""
    randomized = np.array(angles, copy=True)
    rng = np.random.default_rng(seed)
    for lead in range(1, randomized.shape[1]):
        randomized[:, lead] = rng.permutation(angles[:, lead])
    return randomized


def bridge_controls(coordinates, reference, target, bridge, indices, seed):
    original = bridge_angles("torsion", coordinates, reference, target, bridge, indices)
    anchored = np.full_like(coordinates, reference)
    first = np.broadcast_to(coordinates[:, :1], coordinates.shape)
    return {
        "original": original,
        "static_reference": bridge_angles("torsion", anchored, reference, target, bridge, indices),
        "frozen_first": bridge_angles("torsion", first, reference, target, bridge, indices),
        "shuffled_leads": shuffle_leads(original, seed),
    }


def freeze():
    cfg, _, _ = run.registered()
    matrix, _, _ = MATRIX.registered()
    paths = (Path(__file__), Path("prism/v2/proposed_t03_rollout.py"), Path("prism/v2/atlas.py"),
             Path(PHYSICAL.__file__), run.CONFIG, run.MODEL, run.PREFIX, run.PRED, run.RAW,
             MATRIX.CONFIG, MATRIX.FIT, MATRIX.FORECASTS, PARENT.DEST / "fit.json",
             PARENT.DEST / "dynamics.json", PARENT.REFERENCE / "config.json")
    WRITE(CONFIG, dict(commit=ARTIFACT.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in paths},
        reference_sha256=cfg["reference_sha256"], tracks=cfg["tracks"], seeds=cfg["seeds"],
        draws=cfg["draws"], horizon=cfg["horizon"], stride_ns=cfg["stride_ns"], criteria=cfg["criteria"],
        engines=ENGINES, arms=ARMS, history_frames={"shared": matrix["history_frames"],
            "ar_var": matrix["history_frames"], "dwell": cfg["history"]}, retained_bytes=24,
        protocol="Original 2,961 development windows. Replay physical paths for three archived engines; "
                 "require exact original-decode hashes and CDFs. No retraining. Retain all original task contracts.",
        ablations={"static_reference": "Replace source angles by the fixed PDB source reference, preserve residuals.",
            "frozen_first": "Repeat each draw's first generated physical angle, preserve residuals.",
            "shuffled_leads": "After normal decoding, permute each lead independently over draw labels, holding "
                             "first lead fixed. Preserve all empirical angular marginals; change temporal dependence."},
        oracle="After sealing free forecasts, project the same wrong support on the actual development trajectory. "
               "Repeat that single native path over residual draws for a conditional readout diagnostic. Score it "
               "separately from rollout; compare original versus static-only point circular loss and CDF Brier. "
               "No native future enters an engine or fit.",
        decision="Keep original ranking thresholds and all native windows. Intervention rankings are mechanism "
                 "diagnostics only. Equal-cluster paired intervals per track; report actual readout & replay costs."))


def registered():
    cfg = run.base.read(CONFIG)
    if any(DIGEST(Path(path)) != value for path, value in cfg["sources"].items()):
        raise ValueError("frozen T03 readout sources changed")
    return cfg


def row_index(rows):
    lookup = {PARENT.key(row): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate original T03 risk window")
    return lookup


_DWELL = None


def install_models():
    global _DWELL
    MATRIX.install_forecast()
    _DWELL = run.joblib.load(run.MODEL)


def original_paths(row, arm, seed, dims):
    task = SimpleNamespace(id=row["query"])
    normal, u = PARENT.seeded_uniforms(row, task, row["origin"], seed, dims)
    if not np.array_equal(u, row["bridge_u"][str(seed)]):
        raise ValueError("original readout innovations changed")
    rng = np.random.default_rng(seed_for(*PARENT.key(row), seed, "remaining"))
    var_noise = np.stack((normal[0, :, :, 0], rng.standard_normal(dims)), axis=-1)
    history, anchor = np.asarray(arm["history"][-3:]), arm["reference"]
    shared = MATRIX.generate_paths(MATRIX._SHARED, ("torsion",), (history,), (anchor,),
                                   innovations=normal)[0, :, :, 0]
    var = PHYSICAL.predict_var("torsion", MATRIX._VAR["torsion"], history, anchor, var_noise)
    return shared, var


def forecast_group(job):
    cfg, rows, old_dwell, old_matrix = job
    start = perf_counter()
    arms = [row["layouts"][SWAPPED] for row in rows]
    histories = np.asarray([arm["history"] for arm in arms])
    static = np.asarray([arm["static"] for arm in arms])
    families = np.asarray([arm["family"] for arm in arms])
    forecasts = [dict(**{k: row[k] for k in MATRIX.IDENTITY}, initial_basin=row["initial_basin"],
                      program=arm["program"], engines={engine: [] for engine in ENGINES})
                 for row, arm in zip(rows, arms, strict=True)]
    dims = cfg["draws"], cfg["horizon"]
    bridge = MATRIX._BRIDGE["torsion"]
    for j, seed in enumerate(cfg["seeds"]):
        draws = [run.earlier.phase_draws((row["system"], row["replica"], row["origin"]), seed, *dims)[0]
                 for row in rows]
        paths = run.dwell.sample_paths(_DWELL, histories, static, families, np.asarray(draws))
        for row, arm, forecast, dwell_path, old, matrix in zip(
                rows, arms, forecasts, paths, old_dwell, old_matrix, strict=True):
            direct = row["layouts"][DIRECT]
            if (arm["direct"] or not direct["direct"] or direct["program"] == arm["program"]
                    or old["initial_basin"] != row["initial_basin"]
                    or matrix["layouts"][SWAPPED]["program_sha256"] != arm["program"]):
                raise ValueError("archived wrong-site support and task disagree")
            generated = (*original_paths(row, arm, seed, dims), dwell_path)
            u = np.asarray(row["bridge_u"][str(seed)])
            indices = (u * len(bridge["residual"])).astype(int)
            for engine, coords in zip(ENGINES, generated, strict=True):
                mapped = bridge_controls(coords, arm["reference"], row["target_reference"], bridge, indices,
                                         seed_for(*PARENT.key(row), seed, "shuffle-leads"))
                cdfs = {name: PHYSICAL.forecast_cdf(path, row["initial_basin"]).tolist()
                        for name, path in mapped.items()}
                physical_hash = sha256(coords.tobytes()).hexdigest()
                bridge_hash = sha256(mapped["original"].tobytes()).hexdigest()
                if engine == "dwell":
                    saved = old["layouts"][SWAPPED][engine][j]
                    if physical_hash != saved["physical_sha"] or bridge_hash != saved["readout_sha"]:
                        raise ValueError("dwell source paths or original readout did not replay")
                else:
                    saved = matrix["layouts"][SWAPPED]["methods"][engine][j]
                    if bridge_hash != saved["path_sha256"]:
                        raise ValueError(f"original {engine} readout did not replay")
                if cdfs["original"] != saved["cdf"]:
                    raise ValueError("original risk prediction did not replay")
                forecast["engines"][engine].append(dict(cdf=cdfs, physical_sha=physical_hash,
                    bridge_sha=bridge_hash, source=PHYSICAL.path_summary(coords),
                    readout=PHYSICAL.path_summary(mapped["original"])))
    return forecasts, perf_counter() - start


def prefixes():
    groups = defaultdict(list)
    for row in READZ(run.PREFIX)["rows"]:
        groups[row["system"], row["replica"]].append(row)
    return groups


def replay(cfg, workers):
    old_dwell = row_index(READZ(run.PRED)["rows"])
    old_matrix = row_index(READZ(MATRIX.FORECASTS)["rows"])
    jobs = ((cfg, rows, [old_dwell[PARENT.key(r)] for r in rows],
             [old_matrix[PARENT.key(r)] for r in rows]) for rows in prefixes().values())
    with ProcessPoolExecutor(max_workers=workers, initializer=install_models) as pool:
        packed = list(pool.map(forecast_group, jobs))
    rows = [row for group, _ in packed for row in group]
    if row_index(rows).keys() != old_dwell.keys() or old_dwell.keys() != old_matrix.keys() or len(rows) != 2961:
        raise ValueError("original cohort changed")
    return rows, sum(value for _, value in packed)


def forecast(workers):
    cfg = registered()
    ARTIFACT.committed(CONFIG)
    tick = perf_counter()
    rows, worker_time = replay(cfg, workers)
    ARTIFACT.seal(PRED, dict(config=DIGEST(CONFIG), rows=rows, workers=workers, worker_s=worker_time,
                            wall_s=perf_counter() - tick))


def oracle_group(job):
    cfg, case, sites, rows, bridge, targets = job
    tick = perf_counter()
    ref, _, nodes, info = run.describe(case, sites, PARENT.policies()[0][0].anchor_limit)
    replica, stride = run.base.kernel.geometry(run.earlier.deploy.source_root(), case)
    output = []
    by_origin = defaultdict(list)
    for row in rows:
        by_origin[row["origin"]].append(row)
    with run.md.open(str(replica.path)) as reader:
        for origin, bundle in by_origin.items():
            start = origin - 2
            reader.seek(start * stride)
            xyz, times, _, _ = reader.read(n_frames=cfg["horizon"] + 3, stride=stride)
            expected = replica.time_origin_ns + (start + np.arange(cfg["horizon"] + 3)) * stride * replica.dt_ns
            if len(xyz) != len(expected) or not np.allclose(times.astype(float) / 1000, expected, atol=1e-5, rtol=0):
                raise ValueError("wrong native projection time grid")
            observed = replace(ref, xyz_nm=xyz.astype(float))
            values = {}
            for row in bundle:
                for layout in (DIRECT, SWAPPED):
                    arm = row["layouts"][layout]
                    key = arm["program"]
                    if key not in values:
                        values[key] = run.execute(nodes[key][0], observed)
                    if (tuple(info[key][0]) != tuple(arm["support"])
                            or not np.array_equal(values[key][:3], arm["history"][-3:])):
                        raise ValueError("native projection no longer matches frozen support or initialization")
                direct, swapped = (row["layouts"][name] for name in (DIRECT, SWAPPED))
                target = values[direct["program"]][3:]
                if not np.array_equal(target, targets[PARENT.key(row)]):
                    raise ValueError("native projected target changed from original evaluator")
                source = values[swapped["program"]][3:]
                ref_source, ref_target = swapped["reference"], row["target_reference"]
                points = {"original": source, "static_reference": np.full_like(source, ref_source)}
                circular = {}
                cdfs = {name: [] for name in points}
                for name, coordinate in points.items():
                    features = bridge_features("torsion", coordinate, ref_source, ref_target)
                    moment = features @ np.asarray(bridge["coef"])
                    prediction = ref_target + np.arctan2(moment[:, 0], moment[:, 1])
                    circular[name] = float(np.mean(1 - np.cos(prediction - target)))
                    for seed in cfg["seeds"]:
                        u = np.asarray(row["bridge_u"][str(seed)])
                        indices = (u * len(bridge["residual"])).astype(int)
                        paths = np.broadcast_to(coordinate, (cfg["draws"], len(source)))
                        angles = bridge_angles("torsion", paths, ref_source, ref_target, bridge, indices)
                        cdfs[name].append(PHYSICAL.forecast_cdf(angles, row["initial_basin"]).tolist())
                output.append(dict(**{k: row[k] for k in MATRIX.IDENTITY}, cdf=cdfs, circular_loss=circular,
                    source_sha=sha256(source.tobytes()).hexdigest(), source=PHYSICAL.path_summary(source[None])))
    return output, perf_counter() - tick


def native_projection(cfg, truth, workers):
    _, roster, sites = run.registered()
    bridge = run.base.read(PARENT.DEST / "fit.json")["readouts"]["torsion"]
    prefix = prefixes()
    jobs = []
    for case in roster["development"]:
        key = case["system"], case["replica"]
        rows = prefix[key]
        targets = {PARENT.key(row): truth[PARENT.key(row)]["future_rad"] for row in rows}
        jobs.append((cfg, case, sites[key], rows, bridge, targets))
    packed = ARTIFACT.support.parallel(oracle_group, jobs, workers)
    rows = [row for group, _ in packed for row in group]
    if row_index(rows).keys() != truth.keys():
        raise ValueError("native projection coverage differs from original risk set")
    return row_index(rows), sum(value for _, value in packed)


def score_cdfs(cdfs, onset):
    return PHYSICAL.scored_cdf(cdfs, onset).tolist()


def build_scores(forecasts, truth, archived, oracle):
    if row_index(forecasts).keys() != truth.keys() or truth.keys() != archived.keys():
        raise ValueError("incomplete prediction or evaluation cohort")
    scores = []
    for row in forecasts:
        key = PARENT.key(row)
        native, saved, projection = truth[key], archived[key], oracle[key]
        onset = native["event_lead"]
        if native["initial_basin"] != row["initial_basin"] or onset != saved["onset"]:
            raise ValueError("registered event rule changed")
        engines = {}
        for engine, seeds in row["engines"].items():
            cells = {name: score_cdfs([s["cdf"][name] for s in seeds], onset) for name in ARMS}
            if cells["original"] != saved["scores"][SWAPPED][engine]["all"]:
                raise ValueError("archived original Brier changed")
            engines[engine] = dict(cells, direct=saved["scores"][DIRECT][engine]["all"])
        projection_score = {name: score_cdfs(values, onset) for name, values in projection["cdf"].items()}
        scores.append(dict(**{k: row[k] for k in MATRIX.IDENTITY}, onset=onset, scores=engines,
            representation_delta=saved["representation_delta"], oracle=projection_score,
            oracle_source=projection["source"], oracle_source_sha=projection["source_sha"],
            oracle_circular=projection["circular_loss"]))
    return scores


def summarize(cfg, raw):
    result = {}
    for track in cfg["tracks"]:
        groups = defaultdict(list)
        for row in raw:
            if row["track"] == track:
                groups[row["cluster"]].append(row)
        groups = list(groups.values())

        def paired(metric):
            return np.array([np.mean([metric(row) for row in group]) for group in groups])

        picks = np.random.default_rng(cfg["criteria"]["bootstrap_seed"]).integers(
            len(groups), size=(cfg["criteria"]["bootstrap_draws"], len(groups)))

        def interval(value):
            return dict(delta=float(value.mean()), ci95=np.quantile(value[picks].mean(1), [.025, .975]).tolist())

        brier = {eng: {arm: paired(lambda r: np.mean(r["scores"][eng][arm])) for arm in ("direct", *ARMS)}
                 for eng in ENGINES}
        ref = {"ar_var": brier["ar_var"]["direct"] - brier["ar_var"]["original"],
               "representation": paired(lambda r: r["representation_delta"])}
        rankings = {}
        cut = cfg["criteria"]["material_brier"]
        for engine in ENGINES:
            rankings[engine] = {}
            for arm in ARMS:
                effect = brier[engine]["direct"] - brier[engine][arm]
                checks = {}
                for name, baseline in ref.items():
                    material = abs(baseline) >= cut
                    resolved = material & (abs(effect) >= cut)
                    checks[name] = dict(resolved=int(resolved.sum()), unresolved=int((material & ~resolved).sum()),
                        reversed=int((resolved & (effect * baseline < 0)).sum()))
                rankings[engine][arm] = dict(layout_effect=interval(effect), contrasts=checks)
        oracle = {kind: {arm: paired(lambda r: np.mean(r[kind][arm])) for arm in ("original", "static_reference")}
                  for kind in ("oracle", "oracle_circular")}
        result[track] = dict(windows=sum(map(len, groups)), clusters=len(groups),
            brier={eng: {k: float(x.mean()) for k, x in v.items()} for eng, v in brier.items()},
            original_minus_controls={eng: {arm: interval(brier[eng]["original"] - brier[eng][arm])
                                            for arm in ARMS[1:]} for eng in ENGINES}, rankings=rankings,
            oracle={kind: dict(**{arm: float(x.mean()) for arm, x in v.items()},
                               paired=interval(v["original"] - v["static_reference"])) for kind, v in oracle.items()})
    return result


def score(workers):
    cfg = registered()
    ARTIFACT.committed(CONFIG, PRED)
    if DIGEST(TRUTH) != cfg["reference_sha256"]:
        raise ValueError("original T03 evaluator labels changed")
    prediction = READZ(PRED)
    if prediction["config"] != DIGEST(CONFIG):
        raise ValueError("prediction was not sealed under the current contract")
    tick = perf_counter()
    truth = row_index(READZ(TRUTH)["rows"])
    archived = row_index(READZ(run.RAW))
    oracle, worker_time = native_projection(cfg, truth, workers)
    rows = build_scores(prediction["rows"], truth, archived, oracle)
    ARTIFACT.seal(RAW, rows)
    WRITE(SUMMARY, dict(config=DIGEST(CONFIG), forecasts=DIGEST(PRED), scores=DIGEST(RAW),
        tracks=summarize(cfg, rows), failures=0, score_wall_s=perf_counter() - tick, native_worker_s=worker_time,
        replay_wall_s=prediction["wall_s"], replay_worker_s=prediction["worker_s"]))


def verify(workers):
    cfg = registered()
    ARTIFACT.committed(PRED, RAW, SUMMARY)
    truth = row_index(READZ(TRUTH)["rows"])
    archived = row_index(READZ(run.RAW))
    forecasts, _ = replay(cfg, workers)
    oracle, _ = native_projection(cfg, truth, workers)
    rows = build_scores(forecasts, truth, archived, oracle)
    summary = run.base.read(SUMMARY)
    if (forecasts != READZ(PRED)["rows"] or rows != READZ(RAW) or summarize(cfg, rows) != summary["tracks"]
            or DIGEST(TRUTH) != cfg["reference_sha256"]):
        raise ValueError("archived readout isolation did not reproduce exactly")
    WRITE(AUDIT, dict(windows=len(rows), original_readout_hashes=len(rows) * len(ENGINES) * len(cfg["seeds"]),
        intervention_cdfs=len(rows) * len(ENGINES) * (len(ARMS) - 1) * len(cfg["seeds"]),
        native_source_hashes=len(oracle), exact=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    options = parser.parse_args()
    if options.stage == "freeze":
        freeze()
    else:
        {"forecast": forecast, "score": score, "verify": verify}[options.stage](options.workers)
