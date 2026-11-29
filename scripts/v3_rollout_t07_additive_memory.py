"""Read-only T07 transfer of additive subgroup memory with the original risk set."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_fourth_state import fit_fourth, generate_fourth
from prism.v3.q3_free_dynamics import fit_contact_kernel, forecast_contact
from prism.v3.q3_partition_memory import fit_partition_memory, rollout
from prism.v3.t07_additive import event_probability, fit_compact, partition, rollout_compact
from scripts import v3_audit_t07_spatial_memory as prior


origin, T07 = prior.origin, prior.T07
read, readz, write, digest, seal = prior.read, prior.readz, prior.write, prior.digest, prior.seal_gzip
DEST = prior.DEST.with_name("mdcath_v3_t07_additive_memory_v2")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST/f for f in (
    "config.json", "prefixes.json.gz", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("target_h3", "target_ema", "target_variance", "end_q24", "end_g24", "interior_g24", "end_qg32", "interior_qg32", "forget_g32")
PLANS = {
    "end_q24": ("end", "target"), "end_g24": ("end", "subgroup"), "interior_g24": ("interior", "subgroup"),
    "end_qg32": ("end", None), "interior_qg32": ("interior", None),
}
SCORES = ("target_h3", "target_ema", "target_variance", *PLANS, "forget_g32", "historical_direct_h3")
CONTRASTS = (("end_g24", "target_h3"), ("end_g24", "target_ema"), ("end_g24", "end_q24"),
             ("end_g24", "interior_g24"), ("end_qg32", "target_variance"), ("end_qg32", "target_ema"),
             ("end_qg32", "interior_qg32"), ("end_qg32", "forget_g32"), ("end_qg32", "historical_direct_h3"))


def training_file(fold):
    return DEST/f"r1_{fold}.json.gz"


def committed(*paths):
    for path in paths:
        prior.committed(path)


def freeze():
    cfg, protocol, _ = prior.registered()
    sources = (Path(__file__), Path("prism/v3/t07_additive.py"), Path("prism/v3/q3_partition_memory.py"),
               Path("prism/v3/q3_free_dynamics.py"), Path("prism/v3/q3_fourth_state.py"), Path("prism/v3/physical_moment_memory.py"),
               prior.CONFIG, prior.PREFIX, prior.SCORE, origin.CONFIG, Path(origin.controls.COVERAGE_CONFIG), *map(Path, cfg["sources"]))
    keep = ("sequence_folds", "temperatures", "seed", "bootstrap_draws", "primary_interval", "brier_minimum")
    width, horizon = T07.window_grid(protocol)
    if (width, horizon, T07.THRESHOLD, T07.DWELL) != (3, 16, .25, 3):
        raise ValueError("this exact count evaluator requires the original T07 event grid")
    write(CONFIG, dict(**{k: cfg[k] for k in keep}, commit=origin.prior.git("rev-parse", "HEAD"),
        source={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources}, width=width, horizon=horizon,
        dt=protocol["stride_ns"], threshold=T07.THRESHOLD, dwell=T07.DWELL, seeds=origin.controls.SEEDS,
        draws=origin.controls.SAMPLES, half=[3., 7.], ridge=.001, pooling=32, recursions=[0, 1, 4, 12, 24, 48],
        bytes={a: 32 if a in ("target_variance", "end_qg32", "interior_qg32", "forget_g32") else 24 for a in SCORES},
        fit="Use original mdCATH training groups only. Both replicas and all temperatures of a cluster stay in its "
            "frozen fold. Fit on the four remaining folds separately for each temperature and static H/E class. "
            "Reapply the Q3 memory recursions at a rescaled physical clock, with no warm-start or cross-pool fit.",
        geometry="The ends and central controls have identical capacities and disjoint named residues. Sum subgroup "
                 "and complement loss counts to recover the exact native T07 statistic. The compiler handles 3-residue "
                 "regions with 1 N-terminal residue and 1 central residue. Do not edit original registry or thresholds.",
        information="Replay the original 3-frame risk prefixes. Compare 3- and 4-coordinate closed-loop layouts. "
                    "Use current total and subgroup rich count, paired with one target or subgroup EMA at 24 bytes, "
                    "and separate EMAs at 32 bytes. Refit the center swap under identical hyperparameters. "
                    "Report an exact same-model intervention removing subgroup EMA only.",
        criterion="Keep the original 16 ns Brier and >=0.01 gain. Require the adjusted 98.33% interval below zero "
                  "against the same-budget target, consistency over both training replicas and evidence versus refitted "
                  "swap before independent development scoring. Prior out-of-fold direct H3 is a non-rollout reference.",
        scope="Seeded experimental comparison on existing training-held windows, not a test of a trained proposer. "
              "Held trajectories enter the fit only on other outer folds. Independent development and confirmation stay sealed."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["source"].items()):
        raise ValueError("registered T07 additive dependencies changed")
    return cfg, *prior.registered()[1:]


def measure(job):
    cfg, protocol, case, old = job
    tick = perf_counter()
    queries = {q["query"]: q for q in case["queries"] if not q["heldout_query"]}
    patches = {}
    for name, q in queries.items():
        ends, interior = partition(len(q["residues"]))
        patches[name] = dict(end=ends, interior=interior, size=len(q["residues"]), capacity=len(ends), code=q["code"],
            addresses={k: [q["pdb_residue_keys"][i] for i in idx] for k, idx in (("end", ends), ("interior", interior))})
    if set(patches) != set(old["programs"]):
        raise ValueError("original T07 registered region set changed")
    wanted = {(v["temp"], v["replica"], v["query"]): v for v in old["traces"]}
    fitting, permitted = [], []
    for source, dssp in T07.native_series(origin.root(), case, protocol):
        temp, replica = source["temperature_k"], source["replica"]
        for label, q in queries.items():
            spec = patches[label]
            tokens = (b"H", b"G", b"I") if spec["code"] == "H" else (b"E", b"B")
            loss = ~np.isin(dssp[:, q["residues"]], tokens)
            target = loss.sum(1)
            expected = wanted.pop((temp, replica, label))
            if not np.array_equal((target/spec["size"]).astype(np.float32), T07.regional_loss(dssp, q)):
                raise ValueError("integer loss count changed the original T07 physical state")
            groups = {a: loss[:, list(spec[a])].sum(1) for a in ("end", "interior")}
            origins = np.asarray(expected["origins"], dtype=int)
            past = origins[:, None]-np.arange(cfg["width"]-1, -1, -1)
            if len(origins) and not np.array_equal((target[past]/spec["size"]).astype(np.float32), expected["target"]):
                raise ValueError("different T07 risk prefix")
            ident = dict(temp=temp, replica=replica, query=label, size=spec["size"], capacity=spec["capacity"], code=spec["code"])
            fitting.append(dict(**ident, total=target.tolist(), counts={a: v.tolist() for a, v in groups.items()}))
            permitted.append(dict(**ident, origins=origins.tolist(), total=target[past].tolist(), counts={a: v[past].tolist() for a, v in groups.items()}))
    if wanted:
        raise ValueError("original T07 region, sequence or replica coverage changed")
    return dict(cluster=case["cluster"], system=case["system"], traces=fitting), dict(cluster=case["cluster"],
        system=case["system"], traces=permitted, memberships=patches, worker_s=perf_counter()-tick)


def collect(workers):
    cfg, protocol, cases = registered()
    committed(CONFIG)
    legacy = {r["cluster"]: r for r in readz(prior.PREFIX)["records"]}
    tick = perf_counter()
    results = origin.prior.parallel(measure, ((cfg, protocol, c, legacy[c["cluster"]]) for c in cases), workers)
    for fold in range(5):
        seal(training_file(fold), dict(config=digest(CONFIG), rows=[r for r, _ in results if cfg["sequence_folds"][r["cluster"]] == fold]))
    rows = [r for _, r in results]
    if sum(len(v["origins"]) for row in rows for v in row["traces"]) != 21596:
        raise ValueError("native T07 risk set changed")
    seal(PREFIX, dict(config=digest(CONFIG), rows=rows, wall_s=perf_counter()-tick, worker_s=sum(r["worker_s"] for r in rows)))


def fit_models(cfg, rows):
    cases = defaultdict(list)
    for row in rows:
        for trace in row["traces"]:
            cases[f'{trace["temp"]}:{trace["code"]}'].append(trace)
    models = {}
    kw = dict(width=cfg["width"], ridge=cfg["ridge"], pooling=cfg["pooling"], recursions=cfg["recursions"])
    for key, entries in cases.items():
        targets = [(np.asarray(e["total"])/e["size"], e["size"]) for e in entries]
        state = {a: fit_contact_kernel(targets, layout, dt_ns=cfg["dt"], half_lives=cfg["half"], **kw)
                 for a, layout in (("target_h3", "history3"), ("target_ema", "moments3"))}
        state["target_variance"] = fit_fourth([(q, size, None) for q, size in targets], "variance",
                                              dt=cfg["dt"], half=cfg["half"], medium=5., **kw)
        for arm, (binding, moment) in PLANS.items():
            samples = [(e["total"], e["counts"][binding], e["size"], e["capacity"]) for e in entries]
            if moment is None:
                state[arm] = fit_partition_memory(samples, dt=cfg["dt"], half=cfg["half"][::-1], **kw)
            else:
                half = cfg["half"][1] if moment == "target" else cfg["half"][0]
                state[arm] = fit_compact(samples, moment=moment, dt=cfg["dt"], half=half, **kw)
        models[key] = state
    return models


def simulate(cfg, model, row, q):
    target = np.asarray(q["total"], dtype=int)
    groups = {a: np.asarray(g, dtype=int) for a, g in q["counts"].items()}
    key = (row["cluster"], q["temp"], q["replica"], q["query"])
    size, capacity = q["size"], q["capacity"]
    probabilities = defaultdict(list)
    hashes, checks = {}, defaultdict(list)
    for seed in cfg["seeds"]:
        derived = int.from_bytes(sha256(repr((*key, seed)).encode()).digest()[:8], "big")
        noise = np.random.default_rng(derived).standard_normal((len(target), cfg["draws"], cfg["horizon"], 2))
        for arm in ARMS:
            g = None
            if arm in ("target_h3", "target_ema"):
                y = forecast_contact(model[arm], target/size, size, noise[..., 0], state_noise=True)
            elif arm == "target_variance":
                y, _ = generate_fourth(model[arm], target/size, size, noise)
            elif arm == "forget_g32":
                y, g, _ = rollout(model["end_qg32"], target, groups["end"], size, capacity, noise, forget_group=True)
            elif arm.endswith("24"):
                y, g = rollout_compact(model[arm], target, groups[PLANS[arm][0]], size, capacity, noise)
            else:
                y, g, _ = rollout(model[arm], target, groups[PLANS[arm][0]], size, capacity, noise)
            probabilities[arm].append(event_probability(y, size).tolist())
            sums = (y.tobytes(),) if g is None else (y.tobytes(), g.tobytes())
            hashes[arm, seed] = [sha256(k).hexdigest() for k in sums]
            if g is not None:
                rest = y.astype(int)-g
                if np.any(g > capacity) or np.any((rest < 0) | (rest > size-capacity)):
                    raise ValueError("T07 generation violates additive capacity")
            checks[arm].append(float(np.mean(np.abs(np.diff(y.astype(float)/size, axis=-1)))))
    return dict(key=key, origins=q["origins"], probability=probabilities,
                hashes={f"{a}:{seed}": h for (a, seed), h in hashes.items()}, mean_abs_step=checks)


def predict_fold(job):
    cfg, idx, active = job
    tick = perf_counter()
    source = [readz(training_file(i)) for i in range(5) if i != idx]
    training = [r for x in source for r in x["rows"]]
    members = {r["cluster"] for r in training}
    if any(x["config"] != digest(CONFIG) for x in source) or any(r["cluster"] in members for r in active):
        raise ValueError("T07 fold trained on held trajectory")
    models = fit_models(cfg, training)
    fit_s = perf_counter()-tick
    predictions = [simulate(cfg, models[f'{q["temp"]}:{q["code"]}'], row, q)
                   for row in active for q in row["traces"] if q["origins"]]
    ckpt = DEST/f"fit_{idx}.json.gz"
    seal(ckpt, dict(config=digest(CONFIG), groups=sorted(members), models=models))
    return dict(index=idx, fit=str(ckpt), hash=digest(ckpt), records=predictions, fit_s=fit_s, wall_s=perf_counter()-tick)


def forecast(workers):
    cfg, _, _ = registered()
    committed(PREFIX, *(training_file(i) for i in range(5)))
    prefix = readz(PREFIX)
    if prefix["config"] != digest(CONFIG):
        raise ValueError("T07 additive prefixes come from a different registration")
    reference = prefix["rows"]
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(predict_fold, ((cfg, i, [r for r in reference if cfg["sequence_folds"][r["cluster"]] == i]) for i in range(5))))
    seal(PRED, dict(config=digest(CONFIG), prefix=digest(PREFIX), folds=folds, wall_s=perf_counter()-tick))


def assess(cfg, rows):
    result = {}
    for temp in cfg["temperatures"]:
        by_replica = {}
        for rep in ("all", 0, 1):
            active = [r for r in rows if r["key"][1] == temp and (rep == "all" or r["key"][2] == rep)]
            array = origin.prior.equal_clusters((r["key"][0], [r["loss"][a] for a in SCORES]) for r in active)
            pick = np.random.default_rng(cfg["seed"]).integers(len(array), size=(cfg["bootstrap_draws"], len(array)))
            means = array.mean(0)
            quantiles = [(1-cfg["primary_interval"])/2, (1+cfg["primary_interval"])/2]
            contrasts = {}
            for a, b in CONTRASTS:
                i, j = SCORES.index(a), SCORES.index(b)
                d = array[:, i]-array[:, j]
                contrasts[f"{a}-{b}"] = dict(delta=float(d.mean()), ci=np.quantile(d[pick].mean(1),quantiles).tolist())
            by_replica[str(rep)] = dict(windows=len(active), clusters=len(array), positive=sum(r["onset"] is not None for r in active),
                mean=dict(zip(SCORES, means, strict=True)), contrasts=contrasts)
        result[str(temp)] = by_replica
    return result


def load_predictions():
    pred = readz(PRED)
    committed(PRED, *(Path(f["fit"]) for f in pred["folds"]))
    if (pred["config"], pred["prefix"]) != (digest(CONFIG), digest(PREFIX)) or any(digest(Path(f["fit"])) != f["hash"] for f in pred["folds"]):
        raise ValueError("T07 prediction lineage changed")
    return pred


def score():
    cfg, _, _ = registered()
    forecasted = load_predictions()
    expected = {tuple(r["key"]): r for r in readz(prior.SCORE)}
    scored = []
    tick = perf_counter()
    for f in forecasted["folds"]:
        for r in f["records"]:
            prob = {a: np.asarray(v) for a, v in r["probability"].items()}
            for i, origin_time in enumerate(r["origins"]):
                key = (*r["key"], origin_time)
                if cfg["sequence_folds"][key[0]] != f["index"]:
                    raise ValueError("T07 outcome assigned to wrong fold")
                target = expected.pop(key)
                loss = {a: float(np.mean((p[:, i]-float(target["onset"] is not None))**2)) for a, p in prob.items()}
                loss["historical_direct_h3"] = target["loss"]["target_h3"]
                scored.append(dict(key=key, onset=target["onset"], loss=loss))
    if expected or len(scored) != 21596:
        raise ValueError("scored T07 windows do not match original record")
    seal(RAW, scored)
    write(SUMMARY, dict(results=assess(cfg, scored), scores=digest(RAW), predictions=digest(PRED), wall_s=perf_counter()-tick))


def replay_fold(job):
    cfg, fold, prefix = job
    models = readz(Path(fold["fit"]))["models"]
    by_key = {tuple(r["key"]): r for r in fold["records"]}
    n = 0
    for row in prefix:
        for q in row["traces"]:
            if not q["origins"]:
                continue
            result = simulate(cfg, models[f'{q["temp"]}:{q["code"]}'], row, q)
            if (*result["key"],) not in by_key or by_key.pop(tuple(result["key"])) != {**result, "key": list(result["key"])}:
                raise ValueError("T07 physical paths or probabilities did not replay")
            n += len(result["hashes"])
    if by_key:
        raise ValueError("T07 replay lost a region")
    return n


def verify(workers):
    cfg, _, _ = registered()
    committed(RAW, SUMMARY)
    data = load_predictions()
    prefixes = readz(PREFIX)["rows"]
    jobs = ((cfg, f, [r for r in prefixes if cfg["sequence_folds"][r["cluster"]] == f["index"]]) for f in data["folds"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        n = sum(pool.map(replay_fold, jobs))
    if read(SUMMARY)["results"] != assess(cfg, readz(RAW)):
        raise ValueError("T07 bootstrap summary did not replay")
    write(AUDIT, dict(exact=True, region_seed_arm_path_hash_pairs=n, windows=21596, folds=5))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "prefix", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    opts = parser.parse_args()
    if opts.stage in ("prefix", "forecast", "verify"):
        {"prefix": collect, "forecast": forecast, "verify": verify}[opts.stage](opts.workers)
    else:
        {"freeze": freeze, "score": score}[opts.stage]()
