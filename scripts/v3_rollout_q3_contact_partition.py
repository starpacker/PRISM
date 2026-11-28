"""Compare exact additive Q3 subgroups with matched temporal storage on held R1 folds."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_contact_partition import PARTITIONS, ROLE, bind_partitions, concentration, generate_partition
from prism.v3.q3_fourth_state import fit_fourth, generate_fourth
from prism.v3.q3_free_dynamics import forecast_contact
from scripts import v3_rollout_q3_fourth_state as old


q3 = old.q3
DEST = q3.DEST.with_name("atlas_v3_q3_contact_partition_v1")
CONFIG, BINDINGS, PREFIX, TRACES, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "bindings.json.gz", "prefixes.json.gz", "traces.json", "forecasts.json", "scores.json.gz",
    "summary.json", "audit.json"))
DIGEST, WRITE, READZ = old.DIGEST, old.WRITE, old.READZ
GROUPS = tuple(f"{role}/{arm}" for role in PARTITIONS for arm in ("native", "swap"))
ARMS = ("memory3", "time", "subgroup", "swap_refit", "no_feedback", *GROUPS)


def data_path(fold):
    return DEST / f"r1_{fold}.json.gz"


def freeze():
    previous, _ = old.registered()
    files = (Path(__file__), Path("prism/v3/q3_contact_partition.py"), old.CONFIG, old.PRED, q3.CATALOG,
             q3.PREFIX, q3.LABELS, old.fixed.TRAIN, *(old.DEST / f"fit_{i}.json.gz" for i in range(5)))
    controls = dict(memory3=24, time=32, subgroup=32, swap_refit=32, no_feedback=32)
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "half", "medium",
            "ridge", "pooling", "recursions", "bootstrap_draws")
    WRITE(CONFIG, dict(**{key: previous[key] for key in keys},
        commit=q3.support.git("rev-parse", "HEAD"), sources={str(path.resolve().relative_to(Path.cwd())):
            DIGEST(path) for path in files}, arms=ARMS, budget_bytes=controls | dict.fromkeys(GROUPS, 32),
        primary="Reuse all frozen native Q3 5 ns windows and archived target labels, training-scale W1 + ACF RMSE / 2.",
        binding="Partition exactly the unchanged Q3 edge set. One quarter of edges are near the static threshold or "
                "near the maximum-degree hub. Each has a disjoint minimum-distance matching of equal cardinality.",
        state="Current aggregate fraction, two aggregate EMAs, and a centered subgroup count. Generate aggregate "
              "and subgroup jointly, ensure exact additive lattice support, and retain the same original aggregate readout.",
        split="Fit on three R1 folds, choose among two native subgroups on one separate R1 fold, freeze before "
              "held-fold scoring. Replay the archived same-fold temporal baselines with common innovations.",
        gate="Use the previous 5% screening threshold against both temporal controls and paired interval evidence "
             "versus refitted disjoint support. Audit actual capacity clipping and static distance matching. "
             "All results are sequence-held R1; no development or confirmation trajectories are read."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(path)) != value for path, value in cfg["sources"].items()):
        raise ValueError("frozen partition sources changed")
    return cfg


def measure_case(job):
    cfg, root, case, catalog, archive, initial = job
    start = perf_counter()
    static, masses, ids, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    centers = q3.measured_centers(replica, stride, masses, ids)
    queries, bindings, prefixes = {}, {}, {}
    target = {item["task"]: item for item in archive["queries"]}
    prefix = {item["task"]: item for item in initial["queries"]}
    for item in catalog["records"]:
        task = item["task"]
        name, cutoff = task["name"], task["threshold_nm"]
        pairs = np.asarray(task["pairs"])
        if [[addresses[i], addresses[j]] for i, j in pairs] != item["names"]:
            raise ValueError("original Q3 edge identity changed")
        presence = np.linalg.norm(centers[:, pairs[:, 0]] - centers[:, pairs[:, 1]], axis=-1) < cutoff
        total = presence.sum(axis=1)
        if target[name]["edges"] != len(pairs) or total.tolist() != target[name]["counts"]:
            raise ValueError("partition target differs from original Q3 at native time resolution")
        partitions = bind_partitions(static, pairs, cutoff)
        d = np.linalg.norm(static[pairs[:, 0]] - static[pairs[:, 1]], axis=-1)
        groups = {}
        for role, arms in partitions.items():
            for arm, selected in arms.items():
                edges = set(selected)
                complement = sorted(set(range(len(pairs))) - edges)
                ids_in_group = presence[:, selected].sum(axis=1)
                if not np.array_equal(total, ids_in_group + presence[:, complement].sum(axis=1)):
                    raise ValueError("subgroup and complement do not reconstruct target exactly")
                groups[f"{role}/{arm}"] = ids_in_group.tolist()
            native, swap = (arms[a] for a in ("native", "swap"))
            partitions[role] = dict(chosen=arms,
                atom_addresses={a: [item["names"][i] for i in ix] for a, ix in arms.items()},
                match_nm=float(np.mean(abs(d[native] - d[swap]))),
                shared_residues=len(set(pairs[native].ravel()) & set(pairs[swap].ravel())))
        origins = prefix[name]["scored"]
        past = np.asarray(origins)[:, None] - np.arange(cfg["observed"] - 1, -1, -1)
        archived = np.asarray(prefix[name]["observed"])[[prefix[name]["starts"].index(t) for t in origins]]
        if not np.array_equal(total[past] / len(pairs), archived):
            raise ValueError("authorized Q3 initial history differs from registered prefix")
        common = dict(edges=len(pairs), selected=len(pairs) // 4)
        queries[name] = dict(**common, total=total.tolist(), groups=groups)
        prefixes[name] = dict(**common, origins=origins, past=archived.tolist(),
                              subgroup={a: np.asarray(values)[origins].tolist() for a, values in groups.items()})
        bindings[name] = dict(**common, partitions=partitions, cutoff=cutoff, pdb=catalog["pdb"])
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("R1 primary trajectory changed during projection")
    return case["cluster"], queries, prefixes, bindings, perf_counter() - start


def collect(workers):
    cfg = registered()
    q3.committed(CONFIG)
    _, cases = old.registered()
    catalog, target, prefixes = ({r["cluster"]: r for r in READZ(path)["rows"]}
                                 for path in (q3.CATALOG, old.fixed.TRAIN, q3.PREFIX))
    root = q3.base.deploy.source_root()
    tick = perf_counter()
    jobs = ((cfg, root, case, catalog[case["cluster"]], target[case["cluster"]], prefixes[case["cluster"]])
            for case in cases)
    rows = q3.support.parallel(measure_case, jobs, workers)
    for fold in range(5):
        q3.seal(data_path(fold), {cluster: trace for cluster, trace, *_ in rows if cfg["folds"][cluster] == fold})
    q3.seal(PREFIX, {cluster: past for cluster, _, past, _, _ in rows})
    q3.seal(BINDINGS, {cluster: bounds for cluster, _, _, bounds, _ in rows})
    WRITE(TRACES, dict(config=DIGEST(CONFIG), files={str(path): DIGEST(path) for path in (
        BINDINGS, PREFIX, *(data_path(i) for i in range(5)))}, walls=perf_counter() - tick,
        worker_s=sum(row[-1] for row in rows), workers=workers))


def fit_partition(cfg, training):
    samples = [entry for queries in training.values() for entry in queries.values()]
    fitted = {}
    for arm in GROUPS:
        traces = []
        for sample in samples:
            total = np.asarray(sample["total"])
            edges, selected = sample["edges"], sample["selected"]
            auxiliary = concentration(total, sample["groups"][arm], edges, selected)
            traces.append((total / edges, edges, auxiliary))
        fitted[arm] = fit_fourth(traces, ROLE, width=cfg["observed"], dt=cfg["stride_ns"],
            half=cfg["half"], medium=cfg["medium"], ridge=cfg["ridge"], pooling=cfg["pooling"],
            recursions=cfg["recursions"])
    return fitted


def innovations(cfg, cluster, name, seed, n):
    return np.random.default_rng(q3.paired.seed_for(cluster, name, seed)).standard_normal(
        (n, cfg["draws"], cfg["horizon"], 2))


def select(cfg, fitted, calibration, all_prefix, scale):
    losses = {role: [] for role in PARTITIONS}
    for cluster, queries in calibration.items():
        for name, trace in queries.items():
            packet = all_prefix[cluster][name]
            past = np.asarray(packet["past"])
            grid = np.asarray(packet["origins"])[:, None] + np.arange(1, cfg["horizon"] + 1)
            truth = np.asarray(trace["total"])[grid]
            for role in PARTITIONS:
                arm = f"{role}/native"
                for seed in cfg["seeds"]:
                    noise = innovations(cfg, cluster, name, seed, len(past))
                    paths, _, _ = generate_partition(fitted[arm], past, trace["edges"], trace["selected"],
                                                     packet["subgroup"][arm], noise)
                    score = old.metrics(cfg, paths, truth, trace["edges"], scale)["primary"]
                    if score is None:
                        raise ValueError("registered calibration policy has missing Q3 risk")
                    losses[role].append((cluster, score))
    risks = {role: float(q3.support.equal_clusters(values).mean()) for role, values in losses.items()}
    return min(risks, key=risks.get), risks


def generate_query(cfg, snapshot, cluster, name, packet):
    past = np.asarray(packet["past"])
    edges, size = packet["edges"], packet["selected"]
    role = snapshot["selected"]
    native, swap = f"{role}/native", f"{role}/swap"
    no_feedback = snapshot["partition"][native].copy()
    coef = np.asarray(no_feedback["coef"]).copy()
    coef[-1, 0] = 0.
    no_feedback["coef"] = coef.tolist()
    totals, subgroups = [], []
    clamps = Counter()
    for seed in cfg["seeds"]:
        noise = innovations(cfg, cluster, name, seed, len(past))
        draws = {"memory3": forecast_contact(snapshot["base"], past, edges, noise[..., 0], state_noise=True),
                 "time": generate_fourth(snapshot["time"], past, edges, noise)[0]}
        sub = {}
        for arm, kernel, initial in (
                *((arm, snapshot["partition"][arm], arm) for arm in GROUPS), ("no_feedback", no_feedback, native)):
            draws[arm], sub[arm], clipped = generate_partition(kernel, past, edges, size,
                                                               packet["subgroup"][initial], noise)
            clamps[arm] += clipped
        draws["subgroup"], draws["swap_refit"] = draws[native], draws[swap]
        totals.append(np.stack([draws[arm] for arm in ARMS]))
        subgroups.append(np.stack([sub[arm] for arm in (*GROUPS, "no_feedback")]))
    return np.stack(totals), np.stack(subgroups), clamps


def predict_fold(job):
    cfg, index, prefixes = job
    tick = perf_counter()
    tune = (index + 1) % 5
    train = {cluster: query for fold in range(5) if fold not in (index, tune)
             for cluster, query in READZ(data_path(fold)).items()}
    cal = READZ(data_path(tune))
    held = {cluster for cluster in prefixes if cfg["folds"][cluster] == index}
    if set(train) & (held | set(cal)) or held & set(cal) or len(held | set(train) | set(cal)) != 120:
        raise ValueError("fit, calibration and held Q3 groups overlap")
    baseline = READZ(old.DEST / f"fit_{index}.json.gz")
    legacy = baseline["snapshot"]
    kernels = fit_partition(cfg, train)
    fit_time = perf_counter() - tick
    role, risks = select(cfg, kernels, cal, prefixes, legacy["scale"])
    snapshot = dict(partition=kernels, selected=role, scale=legacy["scale"], base=legacy["base"],
                    time=legacy["models"][baseline["time"]])
    model = DEST / f"fit_{index}.json.gz"
    q3.seal(model, snapshot)
    paths = DEST / f"paths_{index}.npz"
    identities, totals, groups = [], [], []
    diagnostics = Counter()
    start_generation = perf_counter()
    for cluster in sorted(held):
        for name, packet in sorted(prefixes[cluster].items()):
            total, subgroup, stats = generate_query(cfg, snapshot, cluster, name, packet)
            identities.append((cluster, name))
            totals.append(total)
            groups.append(subgroup)
            diagnostics.update(stats)
    with paths.open("xb") as stream:
        np.savez_compressed(stream, total=np.stack(totals), subgroup=np.stack(groups))
    return dict(index=index, refs=identities, model=str(model), forecasts=str(paths),
        model_hash=DIGEST(model), forecast_hash=DIGEST(paths), role=role, risks=risks, clips=diagnostics,
        fit_groups=sorted(train), calibration_groups=sorted(cal), fit_s=fit_time,
        infer_s=perf_counter() - start_generation, wall_s=perf_counter() - tick)


def forecast(workers):
    cfg = registered()
    seal = q3.base.read(TRACES)
    q3.committed(CONFIG, TRACES, *(Path(path) for path in seal["files"]))
    if seal["config"] != DIGEST(CONFIG) or any(DIGEST(Path(p)) != h for p, h in seal["files"].items()):
        raise ValueError("partition measurements did not match their frozen manifest")
    prefixes = READZ(PREFIX)
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(predict_fold, ((cfg, i, prefixes) for i in range(5))))
    WRITE(PRED, dict(config=DIGEST(CONFIG), traces=DIGEST(TRACES), folds=folds, wall_s=perf_counter() - tick))


def summarize(cfg, rows):
    paired = {}
    for record in rows:
        paired.setdefault((record["cluster"], record["query"], record["seed"]), {})[record["arm"]] = record
    valid = [group for group in paired.values() if all(group[a]["primary"] is not None for a in ARMS)]
    groups = q3.support.equal_clusters((group["subgroup"]["cluster"], [group[a]["primary"] for a in ARMS])
                                       for group in valid)
    picks = np.random.default_rng(cfg["seed"]).integers(len(groups), size=(cfg["bootstrap_draws"], len(groups)))
    means, samples = groups.mean(0), groups[picks].mean(1)
    differences = {}
    for source, baseline in (("subgroup", "time"), ("subgroup", "memory3"), ("subgroup", "swap_refit"),
                             ("subgroup", "no_feedback"), *((f"{role}/native", f"{role}/swap") for role in PARTITIONS)):
        i, j = ARMS.index(source), ARMS.index(baseline)
        differences[f"{source}-{baseline}"] = dict(delta=float(means[i] - means[j]),
            relative_gain=float(1 - means[i] / means[j]), ci95=np.quantile(samples[:, i] - samples[:, j], [.025, .975]).tolist())
    metrics = {a: {m: float(q3.support.equal_clusters((group[a]["cluster"], group[a][m]) for group in valid).mean())
                   for m in ("primary", "w1_normalized", "acf_rmse")} for a in ARMS}
    return dict(metrics=metrics, paired=differences, pairs=len(paired), common_finite=len(valid), clusters=len(groups),
                windows=sum(row["windows"] for row in rows if row["arm"] == "subgroup" and row["seed"] == cfg["seeds"][0]))


def load_seal():
    seal = q3.base.read(PRED)
    q3.committed(PRED, *(Path(f[k]) for f in seal["folds"] for k in ("model", "forecasts")))
    if seal["config"] != DIGEST(CONFIG) or seal["traces"] != DIGEST(TRACES):
        raise ValueError("partition predictions were not sealed under this contract")
    for fold in seal["folds"]:
        if DIGEST(Path(fold["forecasts"])) != fold["forecast_hash"] or DIGEST(Path(fold["model"])) != fold["model_hash"]:
            raise ValueError("sealed partition model or path changed")
    return seal


def score():
    cfg = registered()
    seal = load_seal()
    labels = {(row["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for row in READZ(q3.LABELS)["rows"] for q in row["queries"]}
    prefix = READZ(PREFIX)
    rows = []
    tick = perf_counter()
    for fold in seal["folds"]:
        cutoff = READZ(Path(fold["model"]))["scale"]
        seen = set(fold["fit_groups"]) | set(fold["calibration_groups"])
        with np.load(fold["forecasts"]) as paths:
            for (cluster, name), total in zip(fold["refs"], paths["total"], strict=True):
                if cluster in seen or cfg["folds"][cluster] != fold["index"]:
                    raise ValueError("held Q3 outcomes coincide with train or calibration groups")
                packet = prefix[cluster][name]
                truth = np.rint(np.asarray([labels[cluster, name][t] for t in packet["origins"]]) * packet["edges"])
                for seed, one in zip(cfg["seeds"], total, strict=True):
                    for arm, counts in zip(ARMS, one, strict=True):
                        rows.append(dict(cluster=cluster, query=name, arm=arm, seed=seed, windows=len(truth),
                                         **old.metrics(cfg, counts, truth, packet["edges"], cutoff)))
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(result=summarize(cfg, rows), predictions=DIGEST(PRED), scores=DIGEST(RAW),
                        wall_s=perf_counter() - tick))


def verify():
    cfg = registered()
    seal = load_seal()
    prior = {f["held"]: f for f in q3.base.read(old.PRED)["folds"]}
    prefix = READZ(PREFIX)
    total_count = subgroup_count = 0
    for fold in seal["folds"]:
        snapshot = READZ(Path(fold["model"]))
        original = prior[fold["index"]]
        prior_index = {(cluster, name): i for i, (cluster, name, _) in enumerate(original["ids"])}
        with np.load(fold["forecasts"]) as predicted, np.load(original["file"]) as past:
            old_counts = past["counts"]
            total, subgroup = predicted["total"], predicted["subgroup"]
            for i, (cluster, name) in enumerate(fold["refs"]):
                packet = prefix[cluster][name]
                a, b, _ = generate_query(cfg, snapshot, cluster, name, packet)
                if not np.array_equal(total[i], a) or not np.array_equal(subgroup[i], b):
                    raise ValueError("Q3 partition paths did not replay exactly")
                for arm in ("memory3", "time"):
                    if not np.array_equal(a[:, ARMS.index(arm)], old_counts[prior_index[cluster, name], :, old.ARMS.index(arm)]):
                        raise ValueError("registered strong temporal baseline changed")
                partition_total = a[:, [ARMS.index(arm) for arm in (*GROUPS, "no_feedback")]].astype(int)
                rest = partition_total - b
                if np.any(b > packet["selected"]) or np.any((rest < 0) | (rest > packet["edges"] - packet["selected"])):
                    raise ValueError("generated contact counts failed exact partition capacity")
                total_count += a.size
                subgroup_count += b.size
    summary = q3.base.read(SUMMARY)
    if summary["result"] != summarize(cfg, READZ(RAW)) or summary["scores"] != DIGEST(RAW):
        raise ValueError("partition score summary did not replay")
    WRITE(AUDIT, dict(total_values=total_count, subgroup_values=subgroup_count, exact=True, temporal_exact=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "collect", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    options = parser.parse_args()
    if options.stage in ("collect", "forecast"):
        {"collect": collect, "forecast": forecast}[options.stage](options.workers)
    else:
        {"freeze": freeze, "score": score, "verify": verify}[options.stage]()
