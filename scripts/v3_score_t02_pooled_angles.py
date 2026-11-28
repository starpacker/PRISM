"""Measure native T02 short-history VAR with real scalar rollout state."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v2.dynamics import TokenDynamics, generate_batch, make_windows
from prism.v2.operators import execute
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3.physical_var import generate_pool_angles, generate_scalar_mixed
from scripts import v2_benchmark_atlas_t02_physical as published
from scripts import v3_replay_t02_bundle as previous

native, prior, write, digest = previous.native, previous.opportunity, previous.write, previous.digest
SOURCE_FIT = previous.ARCHIVE.with_name("atlas_t02_physical_v2.fit.json")
DEST = previous.ARCHIVE.parent / "atlas_v3_t02_pooled_angles_v1"
RAW = Path("workdir") / DEST.name
CONFIG, FIT, SEAL, SCORES, SUMMARY, MIXED = (DEST / p for p in
    ("config.json", "fit.json", "forecast_seal.json", "scores.json.gz", "summary.json", "mixed_scalar_replay.json"))
TRACKS = ("validation_replica", "validation_replica_3", "validation_protein")
LENGTHS = (3, 5, 21)
ARMS = (*tuple(f"p{n}_H{h}" for n in (30, 120) for h in LENGTHS), "native_var21_ambient")


def roster():
    parent = native.frozen()
    train = parent["train"]
    held = [case for case in parent["development"] if case["track"] in TRACKS]
    if (len(train) != 120 or any(c["replica"] != 1 or c["track"] != "train" for c in train)
            or Counter(c["track"] for c in held) != dict(zip(TRACKS, (30, 30, 51), strict=True))
            or {c["cluster"] for c in held if c["track"] == "validation_protein"} & {c["cluster"] for c in train}
            or len({c["xtc"] for c in (*train, *held)}) != len(train) + len(held)):
        raise ValueError("native T02 working cohort changed")
    return train, held, parent["levels"]["30"]


def freeze():
    train, held, core = roster()
    reference = native.read(previous.NATIVE_CONFIG)
    paths = [Path(__file__), previous.CONFIG, previous.FIT, previous.SEAL, previous.NATIVE_CONFIG, SOURCE_FIT,
             Path(previous.__file__), Path(published.__file__), native.CONFIG,
             Path(published.controls.__file__), Path(published.trial.__file__),
             *(Path(f"prism/{source}.py") for source in ("data", "v2/dynamics", "v2/operators", "v2/atlas",
                                                         "v3/physical_var", "v3/mixed_history_var"))]
    identity = ("system", "cluster", "track", "replica", "pdb_sha256", "xtc", "xtc_stat")
    write(CONFIG, dict(
        code_commit=prior.git("rev-parse", "HEAD"), sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        outcomes_blob=prior.git("rev-parse", f"HEAD:{previous.ARCHIVE}"),
        training=[{k: c[k] for k in identity} for c in train], core_clusters=core,
        development=[{k: c[k] for k in identity} for c in held],
        arms=ARMS, tracks=TRACKS, observed_frames=21, forecast_frames=50, origin_stride_frames=71,
        draws=reference["rollout"]["samples"], seeds=reference["rollout"]["seeds"],
        ridge=reference["fit"]["ridge"], fit_hop=reference["fit"]["hop"], bootstrap=reference["bootstrap"],
        recipe="Same native fit, hop and fixed ridge, with frozen nested 30/120 training clusters and 3/5/21 individual "
               "raw angular samples. Grouping is backbone geometry phi/psi. Prediction uses transient sin/cos, "
               "decodes the next angle and retains only that scalar. Native 21-frame ambient VAR is reused for exact replay.",
        state_bytes={**{arm: 8*int(arm.split("_H")[1]) for arm in ARMS[:-1]}, "native_var21_ambient": 336},
        raw_prefix_bytes={**{arm: 8*int(arm.split("_H")[1]) for arm in ARMS[:-1]}, "native_var21_ambient": 168},
        audit_scope="Bit-exact replay of the previous R2/R3 physical mixed VAR BUNDLE and target H5 with scalar-only "
                    "persistent queues. Reuse already released development cohorts; holds all canonical confirmation/test.",
    ))


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(path)) != expected for path, expected in cfg["sources"].items()):
        raise ValueError("frozen angular baseline dependencies changed")
    return cfg, roster()


def task_kinds(case):
    return {q["task"]["id"]: q["kind"] for q in case["queries"] if q["family"] == "T02"}


def fit_trace(args):
    case, cfg = args
    tick = perf_counter()
    _, trace, _, tasks = previous.geometry(case, cfg, fitting=True)
    kinds = task_kinds(case)
    return dict(cluster=case["cluster"], rows=[(kinds[q.id], execute(q.observable, trace)) for q in tasks],
                seconds=perf_counter()-tick)


def fit(workers):
    cfg, (train, _, core) = registered()
    start = perf_counter()
    rows = prior.parallel(fit_trace, ((case, cfg) for case in train), workers)
    fits = {}
    for count in (30, 120):
        member = [case for case in rows if count == 120 or case["cluster"] in core]
        if len(member) != count:
            raise ValueError("changed pooled training denominator")
        for h in LENGTHS:
            for kind in ("phi", "psi"):
                arrays = [make_windows(published.controls.encode("T02", series), h)
                          for row in member for name, series in row["rows"] if name == kind]
                x, y = (np.concatenate([a[::cfg["fit_hop"]] for a in block]) for block in zip(*arrays, strict=True))
                model = TokenDynamics.fit(x, y, ridge=cfg["ridge"])
                fits[f"p{count}_H{h}/{kind}"] = dict(history=h, rows=len(x),
                    **{k: getattr(model, k).tolist() for k in ("mean", "scale", "coef", "noise")})
    archived = native.read(SOURCE_FIT)["models"]
    for kind in ("phi", "psi"):
        fits[f"native_var21_ambient/{kind}"] = archived[kind]
        for field in ("mean", "scale", "coef", "noise"):
            np.testing.assert_allclose(fits[f"p30_H21/{kind}"][field], archived[kind][field], rtol=1e-11, atol=1e-12)
    write(FIT, dict(config_sha256=digest(CONFIG), models=fits, wall_s=perf_counter()-start,
                    worker_s=sum(r["seconds"] for r in rows), workers=workers))


def predict_case(args):
    case, cfg, skills = args
    tick = perf_counter()
    origins, permit, _, tasks = previous.geometry(case, cfg, fitting=False)
    case_id = {k: case[k] for k in ("system", "cluster", "track", "replica")}
    paths, index = {}, {}
    kinds = task_kinds(case)
    for task in tasks:
        z = execute(task.observable, permit).reshape(len(origins), -1)
        identities = [published.controls._window_key(dict(case_id, query=task.id, origin=int(s))) for s in origins]
        keys = published.trial.forecast_seed_keys(identities)
        noise = [published.trial.forecast_innovations(keys, seed, task.horizon_frames, 2, 1) for seed in cfg["seeds"]]
        index[task.id] = dict(task_hash=task.hash, last=z[:, -1].tolist(), path_hashes={})
        for arm in ARMS:
            m = skills[f"{arm}/{kinds[task.id]}"]
            obs = z[:, -m.history:]
            if arm == "native_var21_ambient":
                polar = published.controls.encode("T02", obs)
                result = np.stack([published.controls.decode("T02", generate_batch(m, polar, eps)) for eps in noise])
            else:
                result = np.stack([generate_pool_angles(m, obs, eps) for eps in noise])
            if not np.isfinite(result).all():
                raise ValueError("nonfinite angular forecast")
            index[task.id]["path_hashes"][arm] = sha256(result.tobytes()).hexdigest()
            paths[f"{task.id}/{arm}"] = result if arm == "native_var21_ambient" else result.astype(np.float32)
    file = RAW / f"{case['system']}_R{case['replica']}.npz"
    np.savez_compressed(file, **paths)
    return dict(case_id, origins=origins.tolist(), path=str(file), sha256=digest(file), bytes=file.stat().st_size,
                task_paths=index, seconds=perf_counter()-tick)


def forecast(workers):
    cfg, (_, cohort, _) = registered()
    snapshot = native.read(FIT)
    if (prior.git("rev-parse", f"HEAD:{FIT}") != prior.git("hash-object", str(FIT))
            or snapshot["config_sha256"] != digest(CONFIG)):
        raise ValueError("fit must be immutable before forecast")
    start = perf_counter()
    RAW.mkdir(parents=True, exist_ok=True)
    models = {name:TokenDynamics(m["history"], *(np.asarray(m[k]) for k in ("mean", "scale", "coef", "noise")), cfg["ridge"])
              for name, m in snapshot["models"].items()}
    forecasts = prior.parallel(predict_case, ((case, cfg, models) for case in cohort), workers)
    write(SEAL, dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT), records=forecasts,
                     workers=workers, wall_s=perf_counter()-start, worker_s=sum(r["seconds"] for r in forecasts)))


def native_score(args):
    record, references, old = args
    start = perf_counter()
    path = Path(record["path"])
    if digest(path) != record["sha256"]:
        raise ValueError("a forecast archive changed after Git sealing")
    origins = np.asarray(record["origins"])
    rows, parity_error = [], 0.
    with np.load(path, allow_pickle=False) as arrays:
        for q, forecast in record["task_paths"].items():
            query = references[q]
            z = np.asarray(query["trace_rad"])
            if (query["task_sha256"] != forecast["task_hash"] or query["starts"] != record["origins"]
                    or np.max(abs(np.angle(np.exp(1j * (z[origins] - forecast["last"]))))) > 1e-12):
                raise ValueError("sealed forecast task and angles disagree with native registration")
            truth = z[origins[:, None] + np.arange(1, 51)]
            metrics = {arm: previous.risk(arrays[f"{q}/{arm}"], truth) for arm in ARMS}
            legacy = np.stack([old[q, i]["var_seeded"] for i in origins], axis=-1)
            parity_error = max(parity_error, float(np.max(abs(legacy - metrics["native_var21_ambient"]))))
            rows.append(dict(task=q, scores={key: score.tolist() for key, score in metrics.items()}))
    if parity_error > 1e-12:
        raise ValueError("native ambient H21 has not been exactly reproduced")
    return dict(cluster=record["cluster"], system=record["system"], track=record["track"], origins=origins.tolist(),
                max_ambient_score_difference=parity_error, rows=rows, seconds=perf_counter()-start)


def score(workers):
    cfg, _ = registered()
    if prior.git("rev-parse", f"HEAD:{SEAL}") != prior.git("hash-object", str(SEAL)):
        raise ValueError("seal forecasts before opening the evaluator outcomes")
    if cfg["outcomes_blob"] != prior.git("hash-object", str(previous.ARCHIVE)):
        raise ValueError("native physical labels changed")
    start = perf_counter()
    seal = native.read(SEAL)
    if (seal["config_sha256"], seal["fit_sha256"]) != (digest(CONFIG), digest(FIT)):
        raise ValueError("wrong forecast lineage")
    archive = native.read_gzip(previous.ARCHIVE)
    traces = {(x["identity"]["system"], x["identity"]["replica"]): {q["query"]: q for q in x["queries"]}
              for x in archive["traces"] if x["identity"]["track"] in TRACKS}
    scores = defaultdict(dict)
    for x in archive["rows"]:
        if x["track"] in TRACKS:
            scores[x["system"], x["replica"]][x["query"], x["origin"]] = x
    jobs = []
    for r in seal["records"]:
        key = r["system"], r["replica"]
        jobs.append((r, traces[key], scores[key]))
    rows = prior.parallel(native_score, jobs, workers)
    native.writez(SCORES, dict(forecast_sha256=digest(SEAL), records=rows))
    tracks = {}
    for track in TRACKS:
        cases = [r for r in rows if r["track"] == track]
        means = np.array([[np.mean([q["scores"][arm] for q in r["rows"]]) for arm in ARMS] for r in cases])
        indices = np.random.default_rng(cfg["bootstrap"]["seed"]).integers(len(cases), size=(cfg["bootstrap"]["draws"], len(cases)))
        delta = means[:, :-1] - means[:, -1:]
        intervals = np.quantile(delta[indices].mean(axis=1), [.025, .975], axis=0).T
        tracks[track] = dict(windows=sum(len(r["origins"])*len(r["rows"]) for r in cases), clusters=len(cases),
            scores=dict(zip(ARMS, means.mean(axis=0).tolist(), strict=True)),
            delta_vs_original_ambient21={arm: dict(delta=float(delta[:, i].mean()), ci95=intervals[i].tolist())
                                         for i, arm in enumerate(ARMS[:-1])},
            max_ambient_score_difference=max(r["max_ambient_score_difference"] for r in cases))
    write(SUMMARY, dict(tracks=tracks, score_sha256=digest(SCORES), forecast_sha256=digest(SEAL), workers=workers,
                        score_wall_s=perf_counter()-start, retained_forecast_bytes=sum(r["bytes"] for r in seal["records"])))


def mixed_replay_case(args):
    case, cfg, decision, fitted, record = args
    started = perf_counter()
    origins, permit, ref, tasks = previous.geometry(case, cfg, fitting=False)
    bank = expanded_bank(ref)
    traces, match, counts = {}, [], Counter()
    cluster_seed = int.from_bytes(sha256(case["cluster"].encode()).digest()[:4], "big")
    shape = (len(origins), cfg["draws"], cfg["forecast_frames"], 6)
    eps = [np.random.default_rng(np.random.SeedSequence([seed, case["replica"], cluster_seed])).standard_normal(shape)
           for seed in cfg["seeds"]]
    for q, arm, nodes, lengths in previous.layout_tracks(decision, tasks, bank):
        if arm not in ("H5", "BUNDLE"):
            continue
        for node in nodes:
            if node not in traces:
                traces[node] = execute(node, permit).reshape(len(origins), cfg["observed_frames"])
        histories = tuple(traces[node][:, -h:] for node, h in zip(nodes, lengths, strict=True))
        coeff = fitted[f"{q.hash}/{arm}"]
        key = f"{q.id}/{arm}"
        model = previous.MixedHistoryVAR(tuple(coeff["kinds"]), tuple(coeff["lengths"]),
            *(np.asarray(coeff[p]) for p in ("center", "scale", "offset", "coefficients", "factor")))
        expected = record["layouts"][key]["physical_hashes"]["mixed_var"]
        actual = [sha256(generate_scalar_mixed(model, histories, draw[..., :len(model.offset)]).tobytes()).hexdigest()
                  for draw in eps]
        if actual != expected or sum(h.nbytes for h in histories) != len(origins)*40:
            raise ValueError("mixed VAR scalar histories do not preserve the exact earlier paths and storage")
        match.append(key)
        counts[arm] += len(origins)
    return dict(cluster=case["cluster"], track=case["track"], checked_layouts=match,
                windows=counts, seconds=perf_counter()-started)


def mixed_replay(workers):
    _, (_, cohort, _) = registered()
    previous_cfg, _ = previous.registered()
    fits = {r["cluster"]: r["weights"] for r in native.read_gzip(previous.FIT)["records"]}
    selected = previous.choices()
    done = native.read(previous.SEAL)["records"]
    indexed = {(c["cluster"], c["track"]): c for c in cohort if c["track"] in previous.TRACKS}
    started = perf_counter()
    records = prior.parallel(mixed_replay_case, ((indexed[r["cluster"], r["track"]], previous_cfg,
        selected[r["cluster"]], fits[r["cluster"]], r) for r in done), workers)
    write(MIXED, dict(config_sha256=digest(CONFIG), prior_seal_sha256=digest(previous.SEAL), workers=workers,
                      wall_s=perf_counter()-started, records=records, bytes_per_arm=40))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "forecast", "score", "mixed-replay"))
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"fit": fit, "forecast": forecast, "score": score, "mixed-replay": mixed_replay}[args.stage](args.workers)
