"""Compare local side-chain packing coordinates with equal-width temporal memory on frozen T03 events."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import mdtraj as md
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from prism.v2 import atlas, dynamics
from prism.v2.streaming_memory import MultiTimescaleMemory
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_shared_kernel as shared
from scripts import v2_benchmark_task_coverage as coverage

BASE = coverage.DEST
PARENT = BASE / "atlas_t03_rotamer_v1"
FOLDS = BASE / "atlas_multitask_physical_torsion_v2.config.json"
SITE_AUDIT = BASE / "atlas_chi1_projector_v1.raw.json.gz"
ARMS = ("target_ema", "time", "space", "swapped", "prefix_gate")
PAIRS = (("space", "swapped"), ("space", "time"), ("time", "target_ema"),
         ("prefix_gate", "space"), ("prefix_gate", "time"), ("prefix_gate", "r1_fixed"),
         ("space", "var21"), ("time", "var21"), ("prefix_gate", "var21"),
         ("space", "direct_hgb"), ("time", "direct_hgb"), ("prefix_gate", "direct_hgb"))
HASH = coverage._digest
WIDTH = rot.WIDTH
STEPS = rot.STEPS


def publish(path, writer):
    """Publish a complete local artifact; recover matching intermediates after interruption."""
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        writer(candidate)
        try:
            os.link(candidate, path)
        except FileExistsError:
            if HASH(candidate) != HASH(path):
                raise


def site_channels(pairs, site, reference_nm, *, swap):
    """Always follow the queried angle. Intervene only on which site's distance is supplied."""
    pairs = np.asarray(pairs)
    if pairs.shape[0] != 2 or pairs.shape[-1] != 2 or site not in (0, 1):
        raise ValueError("two independent sites with an angle and a distance are required")
    auxiliary_site = 1 - site if swap else site
    angles = pairs[site, ..., 0]
    lengths = pairs[auxiliary_site, ..., 1]
    baseline = reference_nm[auxiliary_site]
    if not np.isfinite(pairs).all() or np.any(lengths <= 0) or not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("invalid physical coordinates for rotamer generation")
    return np.stack((np.sin(angles), np.cos(angles), np.log(lengths / baseline)), axis=-1)


def prefix_features(x):
    if x.ndim != 3 or x.shape[1:] != (WIDTH, 3) or not np.isfinite(x).all():
        raise ValueError("the gate requires a batch of 21 legal frames, with three finite channels")
    theta = np.arctan2(x[..., 0], x[..., 1])
    distance = x[..., 2]
    centered = x - x.mean(axis=1, keepdims=True)
    covariance = (centered[..., :2] * centered[..., 2:]).mean(axis=1)
    return np.column_stack((rot.features(theta), distance[:, -1], distance.mean(axis=1),
                            distance.std(axis=1), distance[:, -1] - distance[:, 0], covariance))


def identity(case, site, origin):
    return [case["system"], case["replica"], int(origin), case["queries"][site]["id"]]


def freeze(root):
    parent = json.loads((PARENT / "config.json").read_bytes())
    folds = json.loads(FOLDS.read_bytes())["training_cluster_folds"]
    audit = { (r["record"]["system"], r["record"]["replica"]): r["sites"]
              for r in rot.packed_read(SITE_AUDIT)["rows"] }
    cases = parent["cases"]
    if len(cases) != 141 or {c["cluster"] for c in cases if c["track"] == "train"} != set(folds):
        raise ValueError("the rotamer cohort and the five original training folds must match")
    for case in cases:
        pdb = root / case["pdb"]
        if HASH(pdb) != case["pdb_sha256"] or len(case["queries"]) != 2:
            raise ValueError("unexpected rotamer topology or site count")
        static = md.load_pdb(str(pdb))
        for site, query in enumerate(case["queries"]):
            atom = static.top.atom(query["atom_indices"][-1])
            oxygens = [a.index for a in atom.residue.atoms if a.name == "O"]
            if len(oxygens) != 1 or atom.residue.index != query["residue"]:
                raise ValueError("side-chain terminal atom and its unique backbone oxygen are required")
            indices = [atom.index, oxygens[0]]
            query["packing_atoms"] = indices
            xyz = static.xyz[0, indices].astype(float)
            query["reference_nm"] = float(np.linalg.norm(xyz[0] - xyz[1]))
            if case["track"] != "train":
                ref = audit[(case["system"], case["replica"])][site]
                choices = [r["aux_indices"] for r in ref["choices"].values()]
                if ref["query"] != query["id"] or any(set(ix) != set(indices) for ix in choices):
                    raise ValueError("fixed control disagrees with the frozen deployed static ranker")
    files = [PARENT / fname for fname in ("config.json", "forecast.json.gz", "raw.json.gz", "native_independent_audit.json")]
    files.extend((FOLDS, SITE_AUDIT, Path(__file__), Path(rot.__file__), Path(controls.__file__), Path(shared.__file__), Path(coverage.__file__),
                  Path("prism/v2/dynamics.py"), Path("prism/v2/streaming_memory.py"), Path("prism/v2/operators.py"),
                  Path("prism/memory.py"), Path("prism/v2/atlas.py"), Path("prism/data.py")))
    return dict(schema="prism-T03-physical-context-v1", files={str(p): HASH(p) for p in files},
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                coverage="all 3108 original eligible/ineligible development identities; no additional pruning",
                width=WIDTH, steps=STEPS, stride_ns=.1, seeds=rot.SEEDS, samples=32, folds=folds, cases=cases,
                spatial="exact chi1 sin/cos and log(current chi1 terminal-to-backbone O distance / static reference distance), each with one 1 ns EMA",
                swapped="same trained spatial model, target fixed, distance plus its own static reference taken from the other registered site",
                temporal="chi1 sin/cos, each with .25 and 1 ns EMA", target_ema="chi1 sin/cos, each with one 1 ns EMA",
                budgets={"space":6, "time":6, "swapped":6, "target_ema":4, "var21":42},
                gate="five held-cluster folds of R1 only; ridge 0.1 on weighted standardized prefix features; space iff predicted time Brier minus space Brier > 0; equal cluster mass",
                primary="unchanged T03 mean first-entry CDF Brier leads 1..49, mean over seeds then equal proteins",
                secondary="unchanged terminal Brier", pairs=PAIRS, bootstrap_draws=5000,
                rng="parent's two angular normal coordinates, extra independent distance stream with constant salt 8241",
                storage="CDF by seed and per-seed SHA256 of generated physical angle paths; training state and native-prefix replay")


def extract(root, case, *, training):
    rep, stride = shared.geometry(root, case)
    nframes = len(range(0, rep.n_frames, stride))
    origins = np.array(list(coverage.window_origins(nframes, WIDTH, STEPS)), dtype=int)
    grid = origins[:, None] + np.arange(1 - WIDTH, 1)
    if training != (case["track"] == "train" and case["replica"] == 1):
        raise ValueError("development input must consist exclusively of registered prefixes")
    frames = np.arange(nframes) if training else grid.reshape(-1)
    structure = atlas.build_structure(rep, frames * stride)
    measured = []
    for query in case["queries"]:
        angle, _ = rot.read_trace(structure, query)
        i, j = query["packing_atoms"]
        length = np.linalg.norm(structure.xyz_nm[:, i] - structure.xyz_nm[:, j], axis=-1)
        measured.append(np.column_stack((angle, length)))
    if coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("source changed during extraction")
    pairs = np.stack(measured)
    inputs = pairs[:, grid] if training else pairs.reshape(2, len(origins), WIDTH, 2)
    return origins, inputs, pairs if training else None


def pack_case(case, origins, inputs, complete):
    refs = [q["reference_nm"] for q in case["queries"]]
    sites = []
    for site in range(2):
        own = site_channels(inputs, site, refs, swap=False)
        other = site_channels(inputs, site, refs, swap=True)
        angles = inputs[site, ..., 0]
        basins = np.array([rot.initial_basin(x) for x in angles])
        use = np.flatnonzero([b is not None for b in basins])
        part = dict(own=own[use], swapped=other[use], eligible=use.tolist(), origins=origins[use],
                    initial=basins[use].astype(int), angle_prefix=angles[use])
        if complete is not None:
            sequence = site_channels(complete, site, refs, swap=False)
            h, y = dynamics.make_windows(sequence, WIDTH)
            part["fit_inputs"] = (h[::controls.FIT_HOP].copy(), y[::controls.FIT_HOP].copy())
            f = complete[site, origins[use, None] + np.arange(1, STEPS + 1), 0]
            part["truth"] = np.stack([rot.onsets(a, b) for a, b in zip(f, part["initial"], strict=True)])
        sites.append(part)
    return sites


def fit_models(training, clusters):
    if not clusters or not clusters <= set(training):
        raise ValueError("unregistered dynamics training clusters")
    datasets = [site["fit_inputs"] for c, (_, sites) in training.items() if c in clusters for site in sites]
    x, y = (np.concatenate(parts) for parts in zip(*datasets, strict=True))
    models = {}
    settings = {"time": (2, (.25, 1.)), "space": (3, (1.,)), "target_ema": (2, (1.,))}
    for arm, (d, half_lives) in settings.items():
        models[arm] = MultiTimescaleMemory.fit(x[..., :d], y[..., :d], half_lives_ns=half_lives,
                                                stride_ns=.1, ridge=controls.RIDGE)
    if models["time"].cached_scalars != models["space"].cached_scalars:
        raise ValueError("unequal persistent-state budgets")
    return models, len(x)


def innovations(ids, seed):
    noises = []
    for key in ids:
        code = int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], "little")
        angular = np.random.default_rng(np.random.SeedSequence([seed, code])).normal(size=(32, STEPS, 2))
        auxiliary = np.random.default_rng(np.random.SeedSequence([seed, code, 8241])).normal(size=(32, STEPS, 1))
        noises.append(np.concatenate((angular, auxiliary), axis=-1))
    return np.stack(noises)


def forecast(model, history, noise):
    state_dim = model.transition.mean.size
    joint = model.generate_batch(history[..., :state_dim], noise[..., :state_dim])
    return controls.decode("T02", joint[..., :2])


def cdfs(path, initial):
    return np.stack([rot.onsets(p, b).mean(axis=0) for p, b in zip(path, initial, strict=True)])


def generate(case, site, entry, models, gate, costs, *, training):
    n = len(entry["initial"])
    if n == 0:
        return []
    keys = [identity(case, site, o) for o in entry["origins"]]
    tick = time.perf_counter()
    feat = prefix_features(entry["own"])
    choice = np.zeros(n, dtype=bool) if gate is None else gate[1].predict(gate[0].transform(feat)) > 0
    costs["features_and_route_s"] += time.perf_counter() - tick
    rows = [dict(key=k, initial=int(b), use_space=bool(s), cdf={}, digests={})
            for k, b, s in zip(keys, entry["initial"], choice, strict=True)]
    arms = ("time", "space") if training else ARMS
    for seed in rot.SEEDS:
        noise = innovations(keys, seed)
        for arm in arms:
            tick = time.perf_counter()
            if arm == "prefix_gate":
                path = np.empty((n, 32, STEPS))
                for mask, name in ((choice, "space"), (~choice, "time")):
                    if np.any(mask):
                        path[mask] = forecast(models[name], entry["own"][mask], noise[mask])
            else:
                name = "space" if arm == "swapped" else arm
                inputs = entry["swapped"] if arm == "swapped" else entry["own"]
                path = forecast(models[name], inputs, noise)
            costs[arm + "_generate_decode_s"] += time.perf_counter() - tick
            predictions = cdfs(path, entry["initial"])
            for i, row in enumerate(rows):
                row["cdf"].setdefault(arm, []).append(predictions[i].tolist())
                if not training:
                    row["digests"].setdefault(arm, []).append(sha256(path[i].tobytes()).hexdigest())
    if training:
        for row, x, truth in zip(rows, feat, entry["truth"], strict=True):
            scores = {a: float(np.mean((np.array(p) - truth) ** 2)) for a, p in row.pop("cdf").items()}
            row.update(features=x.tolist(), scores=scores, gain=scores["time"] - scores["space"], event=bool(truth[-1]))
            del row["digests"], row["use_space"]
    else:
        for row in rows:
            chosen = "space" if row["use_space"] else "time"
            if row["cdf"][chosen] != row["cdf"]["prefix_gate"]:
                raise ValueError("routed rollout disagrees with its fixed-branch CDF")
    return rows


def fit(root, config):
    training = {}
    timings = defaultdict(float)
    tick = time.perf_counter()
    for c in config["cases"]:
        if c["track"] == "train":
            training[c["cluster"]] = (c, pack_case(c, *extract(root, c, training=True)))
    timings["read_and_project_training_s"] = time.perf_counter() - tick
    folds = config["folds"]
    all_clusters = set(training)
    if set(folds) != all_clusters or len(training) != 30:
        raise ValueError("R1 registry disagreement")
    oof, fold_records = [], {}
    for f in sorted(set(folds.values())):
        excluded = {c for c in training if folds[c] == f}
        tick = time.perf_counter()
        models, n = fit_models(training, all_clusters - excluded)
        timings["five_fold_fit_s"] += time.perf_counter() - tick
        fold_records[f] = dict(held=sorted(excluded), fitted=sorted(all_clusters - excluded), n_fit=n, models=models)
        for cluster in sorted(excluded):
            c, sites = training[cluster]
            for site, entry in enumerate(sites):
                for row in generate(c, site, entry, models, None, timings, training=True):
                    oof.append(dict(row, cluster=cluster, fold=f))
    x = np.asarray([r["features"] for r in oof])
    y = np.asarray([r["gain"] for r in oof])
    counts = Counter(r["cluster"] for r in oof)
    w = np.array([1 / counts[r["cluster"]] for r in oof])
    w *= len(w) / w.sum()
    tick = time.perf_counter()
    scaler = StandardScaler().fit(x, sample_weight=w)
    ranker = Ridge(alpha=.1 * len(w)).fit(scaler.transform(x), y, sample_weight=w)
    final, n = fit_models(training, all_clusters)
    timings["final_fit_and_gate_s"] = time.perf_counter() - tick
    fixed = "space" if np.average(y, weights=w) > 0 else "time"
    return dict(folds=fold_records, models=final, n_fit=n, gate=(scaler, ranker), fixed=fixed,
                n_oof=len(oof), timings=dict(timings)), oof


def deploy_case(root, case, state, costs):
    tick = time.perf_counter()
    origins, inputs, _ = extract(root, case, training=False)
    sites = pack_case(case, origins, inputs, None)
    costs["read_and_project_prefix_s"] += time.perf_counter() - tick
    rows, coverage_rows = [], []
    for site, entry in enumerate(sites):
        eligible = set(entry["eligible"])
        coverage_rows.extend(dict(key=identity(case, site, o), eligible=i in eligible)
                             for i, o in enumerate(origins))
        for row, angle in zip(generate(case, site, entry, state["models"], state["gate"], costs, training=False),
                              entry["angle_prefix"], strict=True):
            rows.append(dict(row, track=case["track"], cluster=case["cluster"], prefix=angle.tolist()))
    return rows, coverage_rows


def summarize(rows, fixed):
    result = {}
    for role in sorted({r["track"] for r in rows}):
        subset = [r for r in rows if r["track"] == role]
        by_group = defaultdict(list)
        for r in subset:
            by_group[r["cluster"]].append(r)
        groups = sorted(by_group)
        rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
        idx = rng.integers(len(groups), size=(5000, len(groups)))
        metrics = {}
        for metric in ("onset_brier", "terminal_brier"):
            macro = {a: np.array([np.mean([r["scores"][a][metric] for r in by_group[g]]) for g in groups])
                     for a in subset[0]["scores"]}
            macro["r1_fixed"] = macro[fixed]
            paired = {}
            for a, b in PAIRS:
                delta = macro[a] - macro[b]
                paired[a + "-" + b] = dict(mean=float(delta.mean()), ci95=np.quantile(delta[idx].mean(axis=1), [.025,.975]).tolist())
            metrics[metric] = dict(macro={a:float(v.mean()) for a,v in macro.items()}, paired=paired)
        result[role] = dict(windows=len(subset), clusters=len(groups), positives=sum(r["event"] for r in subset),
                            gate_space=sum(r["use_space"] for r in subset), metrics=metrics)
    return result


def score(root, dest, cfg, state):
    predicted = rot.packed_read(dest / "forecast.json.gz")
    if predicted["fit_sha256"] != HASH(dest / "fit.joblib"):
        raise ValueError("prediction checkpoint mismatch")
    archive = rot.packed_read(PARENT / "forecast.json.gz")["rows"]
    actual = rot.packed_read(PARENT / "raw.json.gz")["rows"]
    key = lambda r: (r["system"], r["replica"], r["origin"], r["query"])
    by_forecast = {key(r):r for r in archive}
    by_actual = {key(r):r for r in actual}
    coverage_rows = predicted["registered"]
    if (len(coverage_rows) != len(archive) or len({tuple(r["key"]) for r in coverage_rows}) != len(archive)
            or any(r["eligible"] != (by_forecast[tuple(r["key"])]["initial_basin"] is not None) for r in coverage_rows)):
        raise ValueError("rotamer registration or eligibility changed")
    forecasts = {tuple(r["key"]):r for r in predicted["rows"]}
    if forecasts.keys() != by_actual.keys() or len(forecasts) != len(predicted["rows"]):
        raise ValueError("forecast / reference identity mismatch")
    scored = []
    for k, r in forecasts.items():
        baseline, native = by_forecast[k], by_actual[k]
        if baseline["initial_basin"] != r["initial"] or not np.array_equal(baseline["prefix"], r["prefix"]):
            raise ValueError("deployment used a different prefix")
        truth = rot.onsets(np.asarray(native["future_rad"]), r["initial"])
        hit = np.flatnonzero(truth)
        if native["event_lead"] != (int(hit[0])+1 if len(hit) else None):
            raise ValueError("first-passage reference differs")
        scoremap = dict(native["scores"])
        for arm, ensemble in r["cdf"].items():
            residual = (np.array(ensemble) - truth) ** 2
            scoremap[arm] = dict(onset_brier=float(residual.mean()), terminal_brier=float(residual[:, -1].mean()))
        scored.append(dict(key=k, track=r["track"], cluster=r["cluster"], event=bool(truth[-1]),
                           use_space=r["use_space"], scores=scoremap))
    roles = {}
    for c in cfg["cases"]:
        if c["track"] != "train":
            roles.setdefault(c["track"], c)
    replay = []
    for track, c in roles.items():
        fresh, _ = deploy_case(root, c, state, defaultdict(float))
        for r in fresh:
            if r != forecasts[tuple(r["key"])]:
                raise ValueError("independent prefix regeneration differs from archived route or paths")
        replay.append(dict(track=track, system=c["system"], replica=c["replica"], windows=len(fresh),
                           exact_path_hashes=sum(sum(len(v) for v in r["digests"].values()) for r in fresh)))
    publish(dest / "raw.json.gz", lambda p: rot.packed_write(p, dict(rows=scored)))
    publish(dest / "replay.json", lambda p: coverage._write(p, dict(cases=replay, failures=[])))
    return dict(registered=len(coverage_rows), scores=summarize(scored, state["fixed"]), r1_fixed=state["fixed"],
                fit_windows=state["n_fit"], oof_windows=state["n_oof"], train_costs=state["timings"],
                development_costs=predicted["costs"], failures=[])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "predict", "score"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    cfg_path = dest / "config.json"
    stage = args.stage
    tick = time.perf_counter()
    try:
        if stage == "freeze":
            coverage._write(cfg_path, freeze(root))
        else:
            cfg = json.loads(cfg_path.read_bytes())
            if any(HASH(Path(p)) != h for p,h in cfg["files"].items()):
                raise ValueError("frozen geometry, protocols or evaluator dependencies changed")
            if stage == "fit":
                if (dest/"fit.joblib").exists():
                    raise FileExistsError(dest/"fit.joblib")
                state, oof = fit(root, cfg)
                state["config_sha256"] = HASH(cfg_path)
                publish(dest/"oof.json.gz", lambda p: rot.packed_write(p, dict(rows=oof)))
                state["oof_sha256"] = HASH(dest/"oof.json.gz")
                publish(dest/"fit.joblib", lambda p: joblib.dump(state, p, compress=4))
            else:
                state = joblib.load(dest/"fit.joblib")
                if state["config_sha256"] != HASH(cfg_path) or state["oof_sha256"] != HASH(dest/"oof.json.gz"):
                    raise ValueError("fit lineage mismatch")
                if stage == "predict":
                    all_rows, registered, costs = [], [], defaultdict(float)
                    for case in cfg["cases"]:
                        if case["track"] != "train":
                            rows, eligible = deploy_case(root, case, state, costs)
                            all_rows.extend(rows)
                            registered.extend(eligible)
                    if (dest/"forecast.json.gz").exists():
                        raise FileExistsError(dest/"forecast.json.gz")
                    report = dict(rows=all_rows, registered=registered, costs=costs,
                                  fit_sha256=HASH(dest/"fit.joblib"), elapsed_s=time.perf_counter()-tick)
                    publish(dest/"forecast.json.gz", lambda p: rot.packed_write(p, report))
                else:
                    summary = score(root, dest, cfg, state)
                    summary["score_and_replay_s"] = time.perf_counter()-tick
                    summary["source_hashes"] = {p.name:HASH(p) for p in dest.iterdir() if p.is_file()}
                    coverage._write(dest/"summary.json", summary)
        print(stage, dest, "seconds", round(time.perf_counter()-tick, 3), flush=True)
    except Exception:
        coverage._write(dest/f"{stage}.failure.{time.time_ns()}.json", dict(error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
