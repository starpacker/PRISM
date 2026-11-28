"""Transfer the R1-only split-memory Q3 layout to frozen native development trajectories."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_contact_partition import bind_partitions, concentration, generate_partition
from prism.v3.q3_fourth_state import fit_fourth
from prism.v3.q3_partition_memory import fit_partition_memory
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_replay_q3_variance as time_control
from scripts import v3_rollout_q3_partition_memory as memory


q3, READZ, WRITE, DIGEST = memory.q3, memory.READZ, memory.WRITE, memory.DIGEST
fixed = time_control.fixed
DEST = memory.DEST.with_name("atlas_v3_q3_partition_memory_dev_v1")
CONFIG, PREFIX, FIT, FORECAST, PATHS, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "prefixes.json.gz", "fit.json", "forecasts.json", "paths.npz", "scores.json.gz", "summary.json", "audit.json"))
NATIVE, SWAP = memory.NATIVE, memory.SWAP
NEW = (*memory.TRIAL, "innovation")
ARMS = ("memory3", "time", *NEW)


def freeze():
    memory.config()
    time_cfg = time_control.registered()
    prior_cfg = memory.prior.registered()
    scores = q3.base.read(memory.SUMMARY)["result"]
    if any(scores["paired"][a]["relative_improvement"] < .05 or
           scores["paired"][a]["differences"]["primary"]["ci95"][1] >= 0 for a in ("memory3", "time")):
        raise ValueError("R1 candidate did not meet its frozen screening gate")
    choices = [tuple(f["choices"][NATIVE]) for f in memory.load_forecasts()["folds"]]
    choice, votes = Counter(choices).most_common(1)[0]
    if votes < 3:
        raise ValueError("R1 did not choose a common hard memory configuration")
    origin, _, dev = fixed.registered()
    files = (Path(__file__), Path(memory.__file__), Path("prism/v3/q3_partition_memory.py"),
             Path("prism/v3/q3_contact_partition.py"), Path("prism/v3/q3_fourth_state.py"),
             Path("prism/v3/q3_partition_relaxation.py"),
             memory.CONFIG, memory.FORECAST, memory.SUMMARY, fixed.CONFIG, fixed.CATALOG, fixed.PREFIX,
             fixed.OUTCOMES, fixed.MODEL, fixed.SCORES, time_control.CONFIG, time_control.RAW,
             *(memory.prior.data_path(i) for i in range(5)))
    keys = "seeds", "draws", "observed", "horizon", "stride_ns", "lags", "bootstrap_draws", "seed", "ridge", "pooling", "recursions"
    WRITE(CONFIG, dict(**{k: origin[k] for k in keys}, commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        r1_votes=choices, choice=choice, prior_memory_half=time_cfg["half"], prior_medium=prior_cfg["medium"],
        r1_groups=origin["train_clusters"], development=origin["dev"], tracks=Counter(c["track"] for c in dev),
        arms=ARMS, budgets={a: 24 if a == "memory3" else 32 for a in ARMS},
        transfer="Apply the R1 majority configuration to the frozen 111 development trajectories. Fit original boundary "
                 "and disjoint swap with that same memory and noise budget on all 120 R1 groups. Refit the fixed historical "
                 "two-Q-EMA plus boundary layout with .5 independent noise multiplier. Preserve the earlier 24-byte and "
                 "32-byte temporal forecasts, initial aggregate, window identities, clock and innovations.",
        assessment="Use original 5 ns W1+ACF normalized with the frozen R1 scale. Report each track separately and "
                   "compare native and swap under identical hyperparameters. These are exposed development cohorts. "
                   "The canonical confirmation set is outside this registration."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("fixed transfer sources changed")
    return cfg


def fit():
    cfg = registered()
    q3.committed(CONFIG)
    splits = [READZ(memory.prior.data_path(i)) for i in range(5)]
    groups = {c for part in splits for c in part}
    if len(groups) != sum(map(len, splits)) or groups != set(cfg["r1_groups"]):
        raise ValueError("transfer fitter received data outside original training")
    records = [q for part in splits for queries in part.values() for q in queries.values()]
    q_half, g_half, noise = cfg["choice"]
    kw = dict(width=cfg["observed"], dt=cfg["stride_ns"], ridge=cfg["ridge"], pooling=cfg["pooling"],
              recursions=cfg["recursions"])
    tick = perf_counter()
    models = {}
    for binding in (NATIVE, SWAP):
        rows = [(q["total"], q["groups"][binding], q["edges"], q["selected"]) for q in records]
        models[binding] = adjust_partition(fit_partition_memory(rows, half=(q_half, g_half), **kw), damping=1., noise=noise)
    base = [(np.asarray(q["total"])/q["edges"], q["edges"],
             concentration(q["total"], q["groups"][NATIVE], q["edges"], q["selected"])) for q in records]
    models["innovation"] = adjust_partition(fit_fourth(base, "contact_partition", half=cfg["prior_memory_half"],
                                                    medium=cfg["prior_medium"], **kw), damping=1., noise=.5)
    WRITE(FIT, dict(config=DIGEST(CONFIG), models=models, groups=len(groups), queries=len(records), wall_s=perf_counter()-tick))


def prefix_job(job):
    cfg, root, case, catalog, old = job
    tick = perf_counter()
    static, masses, residue_ids, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    if fixed.identify(case) != old["identity"] or case["cluster"] != old["cluster"]:
        raise ValueError("wrong native development prefix")
    phases = []
    with fixed.md.open(str(replica.path)) as f:
        for origin in old["origins"]:
            start = origin-cfg["observed"]+1
            f.seek(int(start*stride))
            xyz, times, _, _ = f.read(n_frames=cfg["observed"], stride=stride)
            expected = replica.time_origin_ns + (start+np.arange(cfg["observed"]))*stride*replica.dt_ns
            if len(xyz) != cfg["observed"] or not np.allclose(times.astype(float)/1000, expected, rtol=0, atol=1e-5):
                raise ValueError("native Q3 prefix used the wrong physical time grid")
            phases.append(fixed.residue_centers(xyz, masses, residue_ids))
    paths = np.stack(phases)
    packets = {}
    supports = {}
    for orientation, archived in zip(catalog["query"], old["queries"], strict=True):
        task = orientation["task"]
        pairs = np.asarray(task["pairs"])
        name = task["name"]
        if (name, len(pairs)) != (archived["task"], archived["edges"]) or [[addresses[i],addresses[j]] for i,j in pairs] != orientation["names"]:
            raise ValueError("Q3 development edge addresses changed")
        contact = np.linalg.norm(paths[..., pairs[:, 0], :] - paths[..., pairs[:, 1], :], axis=-1) < task["threshold_nm"]
        total = contact.sum(-1)
        if not np.array_equal(total, archived["counts"]):
            raise ValueError("native Q3 direct target differs from the sealed observations")
        scatter = bind_partitions(static, pairs, task["threshold_nm"])["boundary"]
        supports[name] = {method: [orientation["names"][i] for i in indices] for method, indices in scatter.items()}
        packets[name] = dict(origins=old["origins"], total=total.tolist(), edges=len(pairs), selected=len(pairs)//4,
            groups={f"boundary/{method}": contact[..., indices].sum(-1).tolist() for method, indices in scatter.items()})
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("ATLAS source changed while reading initialization")
    return dict(identity=old["identity"], cluster=old["cluster"], queries=packets, supports=supports,
                wall_s=perf_counter()-tick)


def collect(workers):
    cfg = registered()
    q3.committed(FIT)
    _, _, dev = fixed.registered()
    if Counter(c["track"] for c in dev) != cfg["tracks"]:
        raise ValueError("development track coverage changed")
    catalogs = {r["system"]: r for r in READZ(fixed.CATALOG)["rows"]}
    previous = {tuple(r["identity"]): r for r in READZ(fixed.PREFIX)["rows"]}
    root = q3.base.deploy.source_root()
    tick = perf_counter()
    jobs = ((cfg, root, case, catalogs[case["system"]], previous[tuple(fixed.identify(case))]) for case in dev)
    rows = q3.support.parallel(prefix_job, jobs, workers)
    q3.seal(PREFIX, dict(config=DIGEST(CONFIG), rows=rows, wall_s=perf_counter()-tick,
                         worker_s=sum(r["wall_s"] for r in rows)))


def forecast_job(job):
    cfg, models, row = job
    tick = perf_counter()
    total_path, group_path, clips = [], [], Counter()
    for name, packet in sorted(row["queries"].items()):
        by_seed, by_seed_group = [], []
        shape = len(packet["origins"]), cfg["draws"], cfg["horizon"]
        for seed in cfg["seeds"]:
            key = (*row["identity"], name, seed)
            target = np.random.default_rng(q3.paired.seed_for(*key)).standard_normal(shape)
            group = np.random.default_rng(q3.paired.seed_for(*key, "subgroup-innovation")).standard_normal(shape)
            innovations = np.stack((target, group), axis=-1)
            total, sub = [], []
            for arm in NEW:
                binding = SWAP if arm == "swap_refit" else NATIVE
                if arm == "innovation":
                    q = np.asarray(packet["total"])/packet["edges"]
                    result = generate_partition(models[arm], q, packet["edges"], packet["selected"],
                                                np.asarray(packet["groups"][binding])[:, -1], innovations)
                else:
                    result = memory.generate(packet, binding, models[binding], innovations, forget=arm == "forget_group")
                a, b, c = result
                total.append(a)
                sub.append(b)
                clips[arm] += c
            by_seed.append(np.stack(total))
            by_seed_group.append(np.stack(sub))
        total_path.append(np.stack(by_seed))
        group_path.append(np.stack(by_seed_group))
    return np.stack(total_path), np.stack(group_path), clips, perf_counter()-tick


def forecast(workers):
    cfg = registered()
    q3.committed(FIT, PREFIX)
    model, prefix = q3.base.read(FIT), READZ(PREFIX)
    if model["config"] != DIGEST(CONFIG) or prefix["config"] != DIGEST(CONFIG):
        raise ValueError("unregistered development transfer fits or prefixes")
    rows = prefix["rows"]
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(forecast_job, ((cfg, model["models"], r) for r in rows)))
    total, group, counts, seconds = zip(*result, strict=True)
    with PATHS.open("xb") as f:
        np.savez_compressed(f, total=np.stack(total), subgroup=np.stack(group))
    WRITE(FORECAST, dict(fit=DIGEST(FIT), prefix=DIGEST(PREFIX), path=DIGEST(PATHS),
                         identities=[r["identity"] for r in rows], wall_s=perf_counter()-tick,
                         worker_s=sum(seconds), clips=counts, workers=workers))


def summarize(cfg, rows):
    by_track = {}
    for track in cfg["tracks"]:
        cohort = [r for r in rows if r["identity"][0] == track]
        valid = [r for r in cohort if all(r["scores"][a]["primary"] is not None for a in ARMS)]
        values = q3.support.equal_clusters((r["cluster"], [r["scores"][a]["primary"] for a in ARMS]) for r in valid)
        if len(values) != cfg["tracks"][track]:
            raise ValueError("dev transfer lost registered protein clusters")
        means = values.mean(0)
        sample = np.random.default_rng(cfg["seed"]).integers(len(values), size=(cfg["bootstrap_draws"], len(values)))
        bootstrap = values[sample].mean(1)
        i = ARMS.index("split_memory")
        paired = {a: dict(delta=float(means[i]-means[j]), relative_improvement=float(1-means[i]/means[j]),
                  ci95=np.quantile(bootstrap[:, i]-bootstrap[:, j], [.025, .975]).tolist())
                  for j, a in enumerate(ARMS) if a != "split_memory"}
        by_track[track] = dict(clusters=len(values), pairs=len(cohort), valid=len(valid),
            windows=sum(r["windows"] for r in cohort if r["seed"] == cfg["seeds"][0]),
            scores={a: float(means[j]) for j, a in enumerate(ARMS)}, paired=paired,
            path_failures={a: sum(r["scores"][a]["failed_paths"] for r in cohort) for a in ARMS})
    return by_track


def checked_forecast():
    q3.committed(FORECAST, PATHS, FIT, PREFIX)
    manifest = q3.base.read(FORECAST)
    if (manifest["fit"], manifest["prefix"], manifest["path"]) != tuple(DIGEST(p) for p in (FIT, PREFIX, PATHS)):
        raise ValueError("transfer paths, fit or prefix changed before scoring")
    return manifest


def score():
    cfg = registered()
    tick = perf_counter()
    seal = checked_forecast()
    expected = {tuple(r["identity"]): r for r in READZ(fixed.OUTCOMES)["rows"]}
    variance = {(r["track"], r["system"], r["replica"], r["task"], r["seed"]): r
                for r in READZ(time_control.RAW) if r["noise"] == "conditional"}
    scale = q3.base.read(fixed.MODEL)["normalization"]
    rows = []
    with np.load(PATHS) as f:
        for key_, total in zip(seal["identities"], f["total"], strict=True):
            key = tuple(key_)
            data = expected.pop(key)
            for entry, samples in zip(sorted(data["queries"], key=lambda r: r["task"]), total, strict=True):
                native = np.asarray(entry["counts"])
                for seed, paths in zip(cfg["seeds"], samples, strict=True):
                    old = variance.pop((*key, entry["task"], seed))
                    scores = {a: memory.prior.old.metrics(cfg, values, native, entry["edges"], scale)
                              for a, values in zip(NEW, paths, strict=True)}
                    scores.update(memory3=old["baseline"], time=old["variant"])
                    rows.append(dict(identity=key, cluster=data["cluster"], task=entry["task"], seed=seed,
                                     windows=len(native), scores=scores))
    if expected or variance or len(rows) != 666:
        raise ValueError("development transfer due to missing matched outcomes or baselines")
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(tracks=summarize(cfg, rows), raw=DIGEST(RAW), forecasts=DIGEST(FORECAST),
                        wall_s=perf_counter()-tick))


def verify(workers):
    cfg = registered()
    seal = checked_forecast()
    q3.committed(RAW, SUMMARY)
    models = q3.base.read(FIT)["models"]
    prefix = READZ(PREFIX)["rows"]
    if [r["identity"] for r in prefix] != seal["identities"]:
        raise ValueError("did not replay original development trajectories")
    count = 0
    with np.load(PATHS) as path, ProcessPoolExecutor(max_workers=workers) as pool:
        generated = pool.map(forecast_job, ((cfg, models, row) for row in prefix))
        for row, total, subgroup, clips, replay in zip(prefix, path["total"], path["subgroup"], seal["clips"], generated, strict=True):
            a, b, c, _ = replay
            if not np.array_equal(a, total) or not np.array_equal(b, subgroup) or c != Counter(clips):
                raise ValueError("frozen transfer paths did not replay exactly")
            for i, packet in enumerate(q for _, q in sorted(row["queries"].items())):
                comp = a[i].astype(int)-b[i]
                if np.any(b[i] > packet["selected"]) or np.any((comp < 0) | (comp > packet["edges"]-packet["selected"])):
                    raise ValueError("transfer violates contact lattice capacity")
            count += a.size + b.size
    if q3.base.read(SUMMARY)["tracks"] != summarize(cfg, READZ(RAW)):
        raise ValueError("the transfer bootstrap summary did not reproduce")
    WRITE(AUDIT, dict(trajectories=len(prefix), exact_components=count, exact=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "prefix", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("prefix", "forecast", "verify"):
        {"prefix": collect, "forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "score": score}[args.stage]()
