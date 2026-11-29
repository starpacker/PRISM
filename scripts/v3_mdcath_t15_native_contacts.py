"""Compare exact spatial and temporal T15 contact layouts on the archived native task."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from prism import data
from prism.v3 import q3_compact_control as packed, t15_native_contacts as contact
from prism.v3.q3_partition_memory import fit_partition_memory
from scripts import train_mdcath_instability as parent, v3_audit_atlas_q3_contact as io
from scripts.v2_mdcath_t07_unseen_expansion import coverage, registered_groups


DEST = Path("results/benchmark/mdcath_v3_t15_native_contacts_v1")
CONFIG, TRAIN, PREFIX, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "train.json.gz", "prefix.json.gz", "fit.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
TRACKS = ("unseen", "replica4")
ROLES = ("time", *contact.ROLES)
HISTORICAL = {"unseen": "validation", "replica4": "replica"}
PARENT = Path("results/mdcath_instability")


def freeze():
    cases, old, _, digest = parent.protocol()
    origins = old["reference_starts_ns"]
    if origins != [2, 36, 68] or old["history_frames"] != 3 or old["frames"] != 101:
        raise ValueError("original T15 physical window contract changed")
    confirm = coverage._reference_file("data/splits/relational_confirmation.json")
    sealed = set(registered_groups(json.loads(confirm)))
    groups = {r["cluster"] for r in cases["train"]}
    validation = {r["cluster"] for r in cases["validation"]}
    reserve = {r["cluster"] for r in cases["test"]}
    if len(sealed) != 120 or (groups | validation | reserve) & sealed or groups & validation or len(groups) != 160:
        raise ValueError("T15 development cohort overlaps existing confirmation or split")
    ordered = sorted(groups, key=lambda a: sha256(("t15-native-2026-v1/" + a).encode()).hexdigest())
    files = (Path(__file__), Path(contact.__file__), Path("prism/instability_data.py"),
             Path("prism/v3/q3_partition_memory.py"), Path(packed.__file__), Path("configs/mdcath_instability.toml"),
             Path("data/splits/mdcath_instability_cohort.json"),
             *(PARENT / (n + ".json.gz") for n in HISTORICAL.values()))
    io.WRITE(CONFIG, dict(commit=io.support.git("rev-parse", "HEAD"), source={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in files},
        original_registry_hash=digest, sealed_clusters_sha256=sha256(confirm).hexdigest(),
        fit_clusters=ordered[32:], calibration_clusters=ordered[:32], training_replicas=old["train_replicas"], eval_replica=4,
        temperatures=old["temperatures"], max_frames=old["frames"], origins=origins, primary_origin=2,
        horizon=16, stride_ns=1., observed=3, roles=ROLES, draws=old["draws"],
        seeds=[old["seed"] + i for i in range(3)], bootstrap_seed=9521, bootstrap_draws=5000,
        half_ns=[7., 3.], recursions=[0, 2, 4, 8, 16, 32], dynamic_bytes=20, minimum_relative_gain=.05,
        physical="Keep the registered frame-zero C-alpha native set, separation >=4 and strict cutoff 0.8 nm, "
                 "with original float32 reference coordinates. A static native edge list is shared by all "
                 "retained-state arms within each replica. Preserve exact total and subgroup integer counts. "
                 "Select a quarter of the registered edges by threshold proximity or sequence separation. "
                 "The swap is an equally wide disjoint distance-matched assignment from the same graph. "
                 "The 20-byte time arm holds current and previous exact target counts and two target EMAs.",
        evaluation="Fit and calibrate fixed roles only inside the existing 160 source groups. Temperature has "
                   "separate physical fits. The native training loader uses up to 101 frames per replica. "
                   "Use the original 24-domain development cohort and original 24 "
                   "seen-domain independent R4. Original start 2 and 16 ns endpoint CRPS are primary. Keep "
                   "all old origins for secondary reporting and preserve exact archived task targets. "
                   "Used development cohorts only; legacy test and confirmation remain sealed."))


def config():
    c = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != h for p, h in c["source"].items()):
        raise ValueError("T15 experiment provenance changed")
    return c


def jobs(c, stage):
    cases, _, root, digest = parent.protocol()
    if digest != c["original_registry_hash"]:
        raise ValueError("native T15 registry differs from frozen parent")
    if stage == "train":
        entries = [("train", q, c["training_replicas"]) for q in cases["train"]]
    else:
        entries = [("unseen", q, [c["eval_replica"]]) for q in cases["validation"]]
        entries += [("replica4", q, [c["eval_replica"]]) for q in cases["train"][64:88]]
    for name, info, reps in entries:
        path = root / info["file"]
        stat = path.stat()
        yield (c, stage, name, info, reps, path, stat.st_size, stat.st_mtime_ns)


def native(job):
    c, stage, name, info, reps, path, size, mtime = job
    start = perf_counter()
    ca_positions = np.asarray(info["backbone"])[:, 1]
    if stage == "train":
        index = np.arange(c["max_frames"])
    elif stage == "prefix":
        k = np.asarray(c["origins"])[:, None] + np.arange(1-c["observed"], 1)
        index = np.unique(np.r_[0, k.ravel()])
    else:
        index = np.r_[0, np.asarray(c["origins"]) + c["horizon"]]
    out = []
    with h5py.File(path, "r") as f:
        group = data.md_group(f)
        keys = data.md_residue_keys(data.mdcath_pdb_records(group))
        names = [":".join(keys[j]) for j in ca_positions]
        for temperature in c["temperatures"]:
            for r in reps:
                coords = group[str(temperature)][str(r)]["coords"]
                if (coords.attrs["unit"] != "Angstrom" or len(ca_positions) != info["n_residues"]
                        or (stage != "train" and index[-1] >= len(coords))):
                    raise ValueError("native T15 trajectory grid does not match the old protocol")
                available = index[index < len(coords)] if stage == "train" else index
                ca = coords[available].astype(np.float32)[:, ca_positions, :] * .1
                edges, lengths = contact.native_edges(ca[0])
                addons = contact.subgroups(edges, lengths) if stage != "future" else {}
                count, extra = contact.project(ca, edges, addons)
                edge_names = [[names[i], names[j]] for i, j in edges]
                record = dict(track=name, system=info["system"], cluster=info["cluster"], temperature=temperature,
                              replica=r, capacity=len(edges), source_size=size, source_mtime_ns=mtime,
                              target_sha256=sha256(np.asarray(edges).tobytes()).hexdigest())
                if stage == "prefix":
                    g = np.searchsorted(index, k)
                    legs = {a: [edge_names[i] for i in selection] for a, selection in addons.items()}
                    discrepancy = np.abs(np.sort(lengths[addons["long"]]) - np.sort(lengths[addons["swap"]])).mean()
                    record.update(target_edges=edge_names, named=legs, distance_gap_nm=float(discrepancy),
                                  total=count[g].tolist(), groups={a: q[g].tolist() for a,q in extra.items()})
                elif stage == "train":
                    record.update(total=count.tolist(), groups={a: q.tolist() for a,q in extra.items()})
                else:
                    record.update(total=count[1:].tolist())
                out.append(record)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
        raise ValueError("native T15 reference changed during projection")
    return out, perf_counter()-start


def collect(c, stage, workers):
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = list(pool.map(native, jobs(c, stage)))
    return [r for rows, _ in blocks for r in rows], perf_counter()-start, sum(t for _, t in blocks)


def project(workers):
    c = config()
    io.committed(CONFIG)
    for stage, path, expected in (("train", TRAIN, 1440), ("prefix", PREFIX, 144)):
        rows, wall, worker = collect(c, stage, workers)
        if len(rows) != expected:
            raise ValueError("native T15 projection lost registered domains or replicas")
        io.seal(path, dict(config=io.DIGEST(CONFIG), rows=rows, wall_s=wall, worker_s=worker))
        print(stage, len(rows), flush=True)


def fit_models(c, rows):
    setup = dict(width=c["observed"], half=c["half_ns"], recursions=c["recursions"])
    output = {}
    for temperature in c["temperatures"]:
        data_ = [d for d in rows if d["temperature"] == temperature]
        total = [(np.asarray(d["total"]), d["capacity"]) for d in data_]
        models = {"time": contact.fit_time(total, **setup)}
        for role in contact.ROLES:
            pulses = [(q, d["groups"][role], n, n//4) for d, (q, n) in zip(data_, total, strict=True)]
            models[role] = fit_partition_memory(pulses, dt=c["stride_ns"], **setup)
        output[str(temperature)] = models
    return output


def identity(r):
    return r["track"], r["system"], r["temperature"], r["replica"]


def model_paths(c, models, row, origin):
    p = identity(row)
    k = int.from_bytes(sha256(json.dumps([*p, origin]).encode()).digest()[:4], "little")
    i = c["origins"].index(origin)
    n = row["capacity"]
    h = np.asarray(row["total"])[i:i+1]
    result = []
    for seed in c["seeds"]:
        noise = np.random.default_rng([seed, k]).normal(size=(1, c["draws"], c["horizon"], 2))
        baseline = contact.time_paths(models["time"], h, n, noise[..., 0])
        sample = [np.stack((baseline, np.zeros_like(baseline)), axis=-1)[0]]
        for role in contact.ROLES:
            h2 = np.asarray(row["groups"][role])[i:i+1]
            total, sub, _ = packed.rollout(models[role], h, h2, n, n//4, noise)
            if np.any(sub > n//4) or np.any(sub > total) or np.any(total.astype(int) - sub > n - n//4):
                raise ValueError("T15 generated subgroup is inconsistent with the registered contact lattice")
            sample.append(np.stack((total, sub), axis=-1)[0])
        result.append(sample)
    return np.asarray(result)


def crps(paths, truth):
    n = paths.shape[-1]
    rank = 2 * np.arange(1, n+1) - n - 1
    return np.abs(paths - truth).mean(axis=-1) - np.sum(np.sort(paths, axis=-1)*rank, axis=-1)/n**2


def calibrated(c, archive):
    fit = [r for r in archive if r["cluster"] in c["fit_clusters"]]
    test = [r for r in archive if r["cluster"] in c["calibration_clusters"]]
    if len(fit) != 1152 or len(test) != 288 or {r["cluster"] for r in fit} & {r["cluster"] for r in test}:
        raise ValueError("native T15 calibration split not independent")
    models = fit_models(c, fit)
    primary = c["primary_origin"]
    past = primary + np.arange(1-c["observed"], 1)[None, :]
    by_temp = defaultdict(lambda: defaultdict(list))
    for row in test:
        total = np.asarray(row["total"])
        q = row | dict(total=total[past], groups={a: np.asarray(v)[past] for a, v in row["groups"].items()})
        n = row["capacity"]
        trajectory = model_paths(c, models[str(row["temperature"])], q, primary)
        risk = crps(trajectory[..., -1, 0] / n, total[primary+c["horizon"]] / n).mean(0)
        by_temp[str(row["temperature"])][row["cluster"]].append(risk)
    scores = {t: np.mean([np.mean(group[k], axis=0) for k in sorted(group)], axis=0) for t, group in by_temp.items()}
    choose = {t: ROLES[int(v.argmin())] for t, v in scores.items()}
    return dict(models=models, choice=choose, risk={t: dict(zip(ROLES, v.tolist(), strict=True)) for t,v in scores.items()},
                fit_trajectories=len(fit), cal_trajectories=len(test))


def fit():
    c = config()
    io.committed(CONFIG, TRAIN, PREFIX)
    start = perf_counter()
    p = calibrated(c, io.READZ(TRAIN)["rows"])
    io.WRITE(FIT, dict(config=io.DIGEST(CONFIG), train=io.DIGEST(TRAIN), wall_s=perf_counter()-start, **p))


def predict(c, model, prefix):
    rows = []
    for q in prefix:
        for o in c["origins"]:
            paths = model_paths(c, model["models"][str(q["temperature"])], q, o)
            ends = paths[..., -1, 0]
            rows.append(dict(key=[*identity(q), o], cluster=q["cluster"], capacity=q["capacity"],
                paths_sha256=sha256(paths.tobytes()).hexdigest(), endpoints=ends.tolist(), choice=model["choice"][str(q["temperature"])]))
    return rows


def forecast():
    c = config()
    io.committed(CONFIG, TRAIN, PREFIX, FIT)
    models, prefix = json.loads(FIT.read_bytes()), io.READZ(PREFIX)
    if models["config"] != io.DIGEST(CONFIG) or prefix["config"] != models["config"] or models["train"] != io.DIGEST(TRAIN):
        raise ValueError("T15 trained model or prefix provenance changed")
    start = perf_counter()
    rows = predict(c, models, prefix["rows"])
    io.seal(PRED, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), prefix=io.DIGEST(PREFIX),
                      wall_s=perf_counter()-start, rows=rows))


def checked():
    io.committed(CONFIG, PREFIX, FIT, PRED)
    pred = io.READZ(PRED)
    expected = {k: io.DIGEST(v) for k, v in (("config", CONFIG), ("fit", FIT), ("prefix", PREFIX))}
    if any(pred[k] != v for k, v in expected.items()):
        raise ValueError("sealed T15 paths differ")
    return pred


def historical(c):
    out = defaultdict(dict)
    for track, name in HISTORICAL.items():
        archived = io.READZ(PARENT/(name + ".json.gz"))
        for r in archived["metrics"]:
            if r["task"] == "native_contact" and r["horizon_ns"] == c["horizon"]:
                k = track, r["protein"], r["T"], r["replica"], r["start_ns"]
                out[k][r["model"]] = r
    return out


def scored(c, pred, workers):
    truth, _, _ = collect(c, "future", workers)
    targets = {identity(r): r for r in truth}
    prefix = {identity(r): r for r in io.READZ(PREFIX)["rows"]}
    original = historical(c)
    out = []
    for r in pred["rows"]:
        t = tuple(r["key"][:-1])
        i = c["origins"].index(r["key"][-1])
        observation, future = prefix[t], targets[t]
        a = original.pop(tuple(r["key"]))
        n = r["capacity"]
        identity_fields = ("source_size", "source_mtime_ns", "target_sha256", "capacity")
        if any(observation[k] != future[k] for k in identity_fields) or n != observation["capacity"]:
            raise ValueError("native T15 source or original edge graph differs between prefix and future")
        value = float(np.float32(future["total"][i] / n))
        present = float(np.float32(observation["total"][i][-1] / n))
        old = a["persistence"]
        persistence = float(abs(np.float32(value) - np.float32(present)))
        if (value, present, persistence) != (old["target_endpoint"], old["forecast_endpoint_mean"], old["endpoint_crps"]):
            raise ValueError(f"T15 original CRPS or coordinate target changed on {r['key']}")
        values = crps(np.asarray(r["endpoints"])/n, value).mean(0)
        losses = dict(zip(ROLES, values.tolist(), strict=True))
        out.append(dict(key=r["key"], cluster=r["cluster"], capacity=n, actual_count=future["total"][i], value=value,
            role=r["choice"], risks=losses | {"selected": losses[r["choice"]], "persistence": old["endpoint_crps"],
                                             "oracle": min(losses.values())},
            historical={k: d["endpoint_crps"] for k, d in a.items() if not d["failed"]}))
    if original or len(out) != 432:
        raise ValueError("T15 scorer did not preserve original risk denominator")
    return out


def report_subset(c, rows):
    arms = (*ROLES, "selected", "persistence", "oracle")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["cluster"]].append([r["risks"][a] for a in arms])
    matrix = np.asarray([np.mean(grouped[g], axis=0) for g in sorted(grouped)])
    means = dict(zip(arms, matrix.mean(0).tolist(), strict=True))
    indices = np.random.default_rng(c["bootstrap_seed"]).integers(len(grouped), size=(c["bootstrap_draws"], len(grouped)))
    contrasts = {}
    gates = []
    for a in (*contact.ROLES, "selected", "oracle"):
        for peer in ("time", "persistence", "swap"):
            if a == peer:
                continue
            d = matrix[:, arms.index(a)] - matrix[:, arms.index(peer)]
            gain = 1. - means[a]/means[peer] if means[peer] else None
            interval = np.quantile(d[indices].mean(1), [.025, .975]).tolist()
            contrasts[f"{a}-{peer}"] = dict(delta=float(d.mean()), gain=gain, ci95=interval)
            if a not in ("oracle", "swap") and peer == "time" and gain is not None and gain >= c["minimum_relative_gain"] and interval[1] < 0:
                gates.append(a)
    historic = {a: float(np.mean([r["historical"][a] for r in rows]))
                for a in sorted(set.intersection(*(set(r["historical"]) for r in rows)))}
    return dict(windows=len(rows), clusters=len(grouped), means=means, contrasts=contrasts, compare_old=historic,
                time_margin_only=gates, roles=dict(Counter(r["role"] for r in rows)))


def summarize(c, rows):
    outputs = {}
    for track in TRACKS:
        for t in (*c["temperatures"], "pooled"):
            for mode in ("primary", "all"):
                subset = [r for r in rows if r["key"][0] == track and (t == "pooled" or r["key"][2] == t)
                          and (mode == "all" or r["key"][-1] == c["primary_origin"])]
                outputs[f"{track}/{t}/{mode}"] = report_subset(c, subset)
    return outputs


def score(workers):
    c, p = config(), checked()
    start = perf_counter()
    rows = scored(c, p, workers)
    io.seal(RAW, rows)
    results = summarize(c, rows)
    io.WRITE(SUMMARY, dict(forecast=io.DIGEST(PRED), raw=io.DIGEST(RAW), wall_s=perf_counter()-start, results=results))
    for k, v in results.items():
        if k.endswith("primary"):
            print(k, v["windows"], v["means"], flush=True)


def verify(workers):
    c, p = config(), checked()
    start = perf_counter()
    archive, prefixes = (io.READZ(a)["rows"] for a in (TRAIN, PREFIX))
    for key, source in (("train", archive), ("prefix", prefixes)):
        if collect(c, key, workers)[0] != source:
            raise ValueError("T15 original native supports or projected counts did not replay")
    refit = calibrated(c, archive)
    model = json.loads(FIT.read_bytes())
    if any(v != model[k] for k, v in refit.items()) or predict(c, refit, prefixes) != p["rows"]:
        raise ValueError("T15 physical parameters or paths did not exactly replay")
    rows = scored(c, p, workers)
    if rows != io.READZ(RAW) or summarize(c, rows) != json.loads(SUMMARY.read_bytes())["results"]:
        raise ValueError("T15 independently constructed task scores did not replay")
    num = len(rows) * len(c["seeds"]) * c["draws"] * len(ROLES)
    io.WRITE(AUDIT, dict(exact=True, windows=len(rows), paths=num, training_trajectories=len(archive),
                         elapsed_s=perf_counter()-start))
    print("exact T15 supports, models, free paths and original CRPS", len(rows), num, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "fit", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("project", "score", "verify"):
        {"project": project, "score": score, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "forecast": forecast}[args.stage]()
