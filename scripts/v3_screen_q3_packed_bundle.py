"""Cross-fit equally packed Q3 time, single-region and bundle layouts."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_packed_bundle as packed
from scripts import v3_screen_q3_local_patches as previous


q3, fixed, memory, old = previous.q3, previous.fixed, previous.memory, previous.old
READZ, WRITE, DIGEST = previous.READZ, previous.WRITE, previous.DIGEST
DEST = previous.DEST.with_name("atlas_v3_q3_packed_bundle_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "prefixes.json.gz", "predictions.json", "scores.json.gz", "summary.json", "audit.json"))
ROLES = {"time": (), "single_boundary": ("boundary",), "single_toggle": ("toggling",),
         "bundle": ("boundary", "second"), "bundle_swap": ("boundary", "swap")}
CHOICES = ("time", "single_boundary", "single_toggle", "bundle")
ARCHIVE = ("fixed_specialist", "toggle_specialist", "old_time")


def traces_file(fold):
    return DEST/f"r1_{fold}.json.gz"


def freeze():
    parent = previous.config()
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "ridge", "pooling",
            "recursions", "bootstrap_draws", "budget_bytes", "minimum_relative_gain")
    files = (Path(__file__), Path(packed.__file__), previous.CONFIG, previous.PRED, previous.RAW, previous.PREFIX,
             previous.SUMMARY, old.TRAIN_PREFIX, fixed.TRAIN, fixed.CATALOG, q3.LABELS, memory.FORECAST)
    WRITE(CONFIG, dict(
        **{k: parent[k] for k in keys}, git_base=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        role_support=ROLES, choices=CHOICES,
        half_options={"time": [.15, 1.4], "single_boundary": [.3, 1.4], "single_toggle": [.3, 1.4],
                      "bundle": [.3, .7], "bundle_swap": [.3, .7]},
        state_protocol="Exactly 32 dynamic bytes per path. Store three float64 causal EMAs and four uint16 "
                       "counts. Allocate the counts to 4/3/2 most recent target frames and 0/1/2 current group "
                       "counts. EMA slots are target, auxiliary if present, and second auxiliary or target. "
                       "When no group is kept, EMA 2 has .3 ns half-life. Fix first two half-lives to the "
                       "archive settings .7 and .3 ns, and tune the third over two role-specific candidates "
                       "on the original calibration fold. Preserve exact integer target and complement capacities.",
        comparison="Use all original 120 R1 groups and the matched five 72/24/24 splits, target, Q3 path score, "
                   "clock, seeds, risk windows, and first legal prefix. Reuse the original boundary and toggle "
                   "supports. BUNDLE keeps boundary plus an equal-capacity group from its complement, choosing "
                   "the highest switching rates. The spatial swap keeps boundary fixed "
                   "and chooses disjoint distance-matched second-group edges. Fit one common model family "
                   "per arm with eight physical features; preserve the per-fold subgroup noise reduction.",
        acceptance="Compare group/temporal competition and role transfer with preregistered 5% relative improvement "
                   "and paired CI excluding zero against the strongest archived single subgroup, matched packed "
                   "history and the calibrated packed single/time policy. Assess causal binding with the matched "
                   "second-region swap. R1 leave-group evidence only, with no development or confirmation input."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != d for p, d in cfg["sources"].items()):
        raise ValueError("packed bundle source changed after freeze")
    return cfg


def project_case(job):
    cfg, root, case, catalog, previous_query, reference = job
    tick = perf_counter()
    _, masses, residue_ids, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    if fixed.identify(case) != reference["identity"] or case["cluster"] != reference["cluster"]:
        raise ValueError("packed Q3 received the wrong training trajectory")
    centroids = q3.measured_centers(replica, stride, masses, residue_ids)
    result, traces = {}, {}
    for saved, row in zip(catalog["query"], reference["queries"], strict=True):
        task = saved["task"]
        name, edges = task["name"], np.asarray(task["pairs"], dtype=int)
        source = previous_query[name]
        if (name, len(edges)) != (row["task"], row["edges"]) or [
                [addresses[i], addresses[j]] for i, j in edges] != saved["names"]:
            raise ValueError("Q3 packed layout changed the original task addresses")
        features = np.asarray(source["edge_features"])
        bound = packed.bind_bundle(source["supports"]["boundary"], features[:, 0], features[:, 5])
        supports = {a: source["supports"][a] for a in ("boundary", "toggling")} | bound
        contact = np.linalg.norm(centroids[:, edges[:, 0]] - centroids[:, edges[:, 1]], axis=-1) < task["threshold_nm"]
        total = contact.sum(axis=1)
        split = {a: contact[:, b].sum(axis=1) for a, b in supports.items()}
        origins = reference["origins"]
        frame = np.asarray(origins)[:, None] - np.arange(cfg["observed"] - 1, -1, -1)
        if (origins[0] != cfg["observed"] - 1 or not np.array_equal(row["counts"], total)
                or not np.array_equal(source["total"], total[frame])
                or any(not np.array_equal(split[a][frame], source["groups"][a]) for a in ("boundary", "toggling"))):
            raise ValueError("packed projection diverged from the original target or first groups")
        dimensions = dict(edges=len(edges), selected=source["selected"], origins=origins)
        traces[name] = dict(**dimensions, total=total.tolist(), groups={a: b.tolist() for a, b in split.items()})
        result[name] = dict(**dimensions, total=total[frame].tolist(), groups={a: b[frame].tolist() for a, b in split.items()},
                            support={a: [saved["names"][i] for i in b] for a, b in supports.items()},
                            mean_swap_gap_nm=float(abs(features[bound["second"], 0].mean()
                                                       - features[bound["swap"], 0].mean())))
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("Q3 source changed during packed projection")
    return case["cluster"], result, traces, perf_counter()-tick


def project(workers):
    cfg = config()
    q3.committed(CONFIG)
    _, train, _ = fixed.registered()
    catalog = {r["system"]: r for r in READZ(fixed.CATALOG)["rows"]}
    roster = {tuple(r["identity"]): r for r in READZ(fixed.TRAIN)["rows"]}
    initial = {r["cluster"]: r["queries"] for r in READZ(old.TRAIN_PREFIX)["rows"]}
    root = q3.base.deploy.source_root()
    tick = perf_counter()
    data = q3.support.parallel(project_case, ((cfg, root, c, catalog[c["system"]], initial[c["cluster"]],
        roster[tuple(fixed.identify(c))]) for c in train), workers)
    rows = {c: packets for c, packets, _, _ in data}
    if len(rows) != 120 or sum(len(p["origins"]) for r in rows.values() for p in r.values()) != 3360:
        raise ValueError("Q3 packed projection lost original risk windows")
    for i in range(5):
        q3.seal(traces_file(i), {c: traces for c, _, traces, _ in data if cfg["folds"][c] == i})
    q3.seal(PREFIX, dict(config=DIGEST(CONFIG), rows=rows, wall_s=perf_counter()-tick,
                         worker_s=sum(s for *_, s in data)))


def physical(row, role):
    total = np.asarray(row["total"])
    names = ROLES[role]
    groups = np.stack([row["groups"][a] for a in names], axis=-1) if names else np.empty((*total.shape, 0))
    return total, groups, row["edges"], [row["selected"]] * len(names)


def innovations(cfg, cluster, name, seed, windows):
    shared = memory.prior.innovations(cfg, cluster, name, seed, windows)
    extra = np.random.default_rng(q3.paired.seed_for(cluster, name, seed, "packed-bundle")).standard_normal(shared.shape[:-1])
    return np.concatenate((shared, extra[..., None]), axis=-1)


def run_arm(model, row, role, noise):
    inputs = physical(row, role)
    return packed.rollout(model, *inputs, noise[..., :1+len(inputs[-1])])


def truth(cfg, trace):
    index = np.asarray(trace["origins"])[:, None] + np.arange(1, cfg["horizon"] + 1)
    return np.asarray(trace["total"])[index]


def loss(cfg, value, native, edges, scale):
    res = memory.prior.old.metrics(cfg, value, native, edges, scale)["primary"]
    if res is None or not np.isfinite(res):
        raise ValueError("packed Q3 original metric failed on registered window")
    return res


def run_fold(job):
    cfg, descriptor, sources, prefix, traces, persist = job
    index = descriptor["index"]
    tune = (index + 1) % 5
    fit = {c: q for i, r in enumerate(traces) if i not in (index, tune) for c, q in r.items()}
    if (set(fit) != set(descriptor["fit_groups"]) or set(traces[tune]) != set(descriptor["calibration_groups"])
            or set(traces[index]) != {c for c, _ in descriptor["refs"]}):
        raise ValueError("packed layout experiment crossed original R1 split")
    tick = perf_counter()
    h_q, h_g, independent = sources["choices"][memory.NATIVE]
    scale = READZ(Path(sources["model"]))["scale"]
    opts = {}
    for role in ROLES:
        rows = [physical(row, role) for qs in fit.values() for row in qs.values()]
        opts[role] = [packed.fit(rows, width=cfg["observed"], dt=cfg["stride_ns"], half=(h_q, h_g, h),
                                noise_scale=independent, ridge=cfg["ridge"], pooling=cfg["pooling"],
                                recursions=cfg["recursions"]) for h in cfg["half_options"][role]]
    fit_s = perf_counter()-tick
    tick = perf_counter()
    risks = []
    for c, qs in traces[tune].items():
        for name, tr in qs.items():
            packet, native = prefix[c][name], truth(cfg, tr)
            for seed in cfg["seeds"]:
                noise = innovations(cfg, c, name, seed, len(native))
                risks.append((c, [[loss(cfg, run_arm(model, packet, a, noise)[0][..., 0], native, tr["edges"], scale)
                                   for model in bank] for a, bank in opts.items()]))
    risk = dict(zip(ROLES, q3.support.equal_clusters(risks).mean(axis=0).tolist(), strict=True))
    best = {a: int(np.argmin(v)) for a, v in risk.items()}
    chosen = {a: opts[a][i] for a, i in best.items()}
    winners = {policy: min(roles, key=lambda a: risk[a][best[a]])
               for policy, roles in (("joint_policy", CHOICES), ("keep_policy", CHOICES[:-1]))}
    calibration_s = perf_counter()-tick
    tick = perf_counter()
    runs, clips = [], Counter()
    for c, name in descriptor["refs"]:
        row = prefix[c][name]
        each = []
        for seed in cfg["seeds"]:
            noise = innovations(cfg, c, name, seed, len(row["origins"]))
            seed_paths = []
            for a, kernel in chosen.items():
                path, count = run_arm(kernel, row, a, noise)
                clips[a] += count
                seed_paths.append(np.pad(path, ((0, 0), (0, 0), (0, 0), (0, 3-path.shape[-1]))))
            each.append(seed_paths)
        runs.append(each)
    paths = np.asarray(runs)
    meta = dict(index=index, refs=descriptor["refs"], scale=scale, cal=risk, chosen=best, policy=winners, clips=dict(clips))
    if not persist:
        return meta, chosen, paths
    model = DEST / f"fit_{index}.json.gz"
    path = DEST / f"paths_{index}.npz"
    q3.seal(model, chosen)
    with path.open("xb") as stream:
        np.savez_compressed(stream, paths=paths)
    return meta | dict(model=str(model), model_sha=DIGEST(model), paths=str(path), paths_sha=DIGEST(path),
                       fit_s=fit_s, calibration_s=calibration_s, prediction_s=perf_counter()-tick)


def folds(cfg, workers, persist):
    q3.committed(PREFIX, *(traces_file(i) for i in range(5)))
    prefix = READZ(PREFIX)
    if prefix["config"] != DIGEST(CONFIG):
        raise ValueError("packed Q3 prefix changed")
    traces = [READZ(traces_file(i)) for i in range(5)]
    descriptors = memory.prior.load_seal()["folds"]
    templates = memory.load_forecasts()["folds"]
    jobs = ((cfg, d, s, prefix["rows"], traces, persist) for d, s in zip(descriptors, templates, strict=True))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(run_fold, jobs)


def forecast(workers):
    cfg = config()
    tick = perf_counter()
    results = list(folds(cfg, workers, True))
    WRITE(PRED, dict(config=DIGEST(CONFIG), prefix=DIGEST(PREFIX), folds=results, wall_s=perf_counter()-tick))


def checked():
    p = q3.base.read(PRED)
    q3.committed(PRED, *(Path(f[k]) for f in p["folds"] for k in ("model", "paths")))
    if (p["config"], p["prefix"]) != (DIGEST(CONFIG), DIGEST(PREFIX)):
        raise ValueError("packed Q3 forecast seal changed")
    for f in p["folds"]:
        if any(DIGEST(Path(f[k])) != f[k+"_sha"] for k in ("model", "paths")):
            raise ValueError("packed Q3 paths or snapshot changed")
    return p


def scored(cfg, predictions):
    original = {(r["cluster"], r["task"], r["seed"]): r for r in READZ(previous.RAW)}
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    scores = []
    for f in predictions["folds"]:
        traces = READZ(traces_file(f["index"]))
        with np.load(f["paths"]) as file:
            paths = file["paths"]
        for (c, name), sample in zip(f["refs"], paths, strict=True):
            tr = traces[c][name]
            native = truth(cfg, tr)
            reported = np.rint(np.asarray([labels[c, name][i] for i in tr["origins"]])*tr["edges"])
            if not np.array_equal(native, reported):
                raise ValueError("packed experiment lost native Q3 label parity")
            for seed, arm_paths in zip(cfg["seeds"], sample, strict=True):
                prior = original.pop((c, name, seed))
                risks = {}
                for role, path in zip(ROLES, arm_paths, strict=True):
                    caps = np.full(len(ROLES[role]), tr["selected"])
                    packed.validate(path[..., 0], path[..., 1:1+len(caps)], tr["edges"], caps)
                    risks[role] = loss(cfg, path[..., 0], native, tr["edges"], f["scale"])
                risks.update(fixed_specialist=prior["scores"]["specialist"]["boundary"],
                             toggle_specialist=prior["scores"]["specialist"]["toggling"], old_time=prior["controls"]["time"])
                risks.update({a: risks[b] for a, b in f["policy"].items()})
                scores.append(dict(cluster=c, task=name, seed=seed, risk=risks, windows=len(native), fold=f["index"]))
    if original or len(scores) != 720:
        raise ValueError("packed Q3 lost matched original risk pairs")
    return scores


def summarize(cfg, rows):
    arms = (*ROLES, *ARCHIVE, "joint_policy", "keep_policy")
    values = q3.support.equal_clusters((r["cluster"], [r["risk"][a] for a in arms]) for r in rows)
    points = dict(zip(arms, values.mean(0), strict=True))
    draw = np.random.default_rng(cfg["seed"]).integers(len(values), size=(cfg["bootstrap_draws"],len(values)))
    sampled = values[draw].mean(axis=1)
    refs = ("time", "single_boundary", "single_toggle", "fixed_specialist", "toggle_specialist", "keep_policy", "bundle_swap")
    paired = {}
    for i, a in enumerate(arms):
        paired[a] = {}
        for b in refs:
            if a == b:
                continue
            j = arms.index(b)
            paired[a][b] = dict(difference=float(points[a]-points[b]), gain=float(1-points[a]/points[b]),
                                ci95=np.quantile(sampled[:, i]-sampled[:, j],[.025,.975]).tolist())
    criteria = ("time", "fixed_specialist", "toggle_specialist", "keep_policy")
    promote = [a for a in ("bundle", "joint_policy") if all(
        paired[a][b]["gain"] >= cfg["minimum_relative_gain"] and paired[a][b]["ci95"][1] < 0 for b in criteria)]
    return dict(means=points, contrasts=paired, promote=promote, clusters=len(values), pairs=len(rows),
                windows=sum(r["windows"] for r in rows if r["seed"] == cfg["seeds"][0]))


def score():
    cfg, prediction = config(), checked()
    tick = perf_counter()
    rows = scored(cfg, prediction)
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(prediction=DIGEST(PRED), scores=DIGEST(RAW), result=summarize(cfg, rows),
                        wall_s=perf_counter()-tick))


def verify(workers):
    cfg, p = config(), checked()
    q3.committed(SUMMARY, RAW)
    components = 0
    for saved, reconstructed in zip(p["folds"], folds(cfg, workers, False), strict=True):
        stats, models, paths = reconstructed
        if any(saved[k] != v for k, v in stats.items()) or READZ(Path(saved["model"])) != models:
            raise ValueError("packed Q3 calibration or fit did not replay")
        with np.load(saved["paths"]) as file:
            if not np.array_equal(paths, file["paths"]):
                raise ValueError("packed Q3 counts did not replay")
        components += paths.size
    rows = scored(cfg, p)
    if rows != READZ(RAW) or summarize(cfg, rows) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("packed Q3 native risks did not replay")
    WRITE(AUDIT, dict(exact=True, persisted_components=components, pairs=len(rows), folds=len(p["folds"])))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "project", "forecast", "score", "verify"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    if args.stage in ("project", "forecast", "verify"):
        {"project": project, "forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
