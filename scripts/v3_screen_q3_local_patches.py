"""Screen local physical Q3 proposals under specialist and shared dynamics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_local_patches import ROLES, candidate_bank
from prism.v3.q3_partition_memory import fit_partition_memory, rollout
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_q3_subgroup_proposer as old


q3, fixed, memory = old.q3, old.fixed, old.memory
READZ, WRITE, DIGEST = memory.READZ, memory.WRITE, memory.DIGEST
DEST = old.DEST.with_name("atlas_v3_q3_local_patches_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "prefixes.json.gz", "predictions.json", "scores.json.gz", "summary.json", "audit.json"))
NEW = ("local_mobile", "local_predictive")
SELECTABLE = ("boundary", "toggling", *NEW)
ENGINES = ("specialist", "shared")
BASELINES = ("memory3", "time")


def traces_file(fold):
    return DEST / f"r1_{fold}.json.gz"


def freeze():
    original = memory.config()
    models = memory.load_forecasts()
    files = [Path(__file__), Path("prism/v3/q3_local_patches.py"), memory.CONFIG, memory.FORECAST, memory.RAW,
             fixed.CONFIG, fixed.TRAIN, fixed.CATALOG, q3.LABELS, old.CONFIG,
             *(Path(f[key]) for f in models["folds"] for key in ("model", "path"))]
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "ridge", "pooling",
            "recursions", "bootstrap_draws")
    WRITE(CONFIG, dict(
        **{k: original[k] for k in keys},
        git_base=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        roles=ROLES, choices=SELECTABLE, engines=ENGINES, budget_bytes=32, minimum_relative_gain=.05,
        protocol="Bind quarter-edge patches around each residue in the original edge universe, using the first "
                 "permitted 21 frames. Rank by contact toggles or forward-split incremental prediction of total "
                 "contact changes given the target level and recent change. Record hard anchors and vertices. "
                 "Add a disjoint same-capacity distance-matched control for the predictive patch.",
        comparison="Preserve original W1 and ACF risk with the same seeds, time grid and split. Each fold "
                   "reuses the registered boundary specialist and its memory/noise settings for all refits. Compare "
                   "per-role specialist fit and one shared fit across the selectable roles. Choose fixed roles on "
                   "the untouched calibration fold for each outer fold. Held-label minima are retrospective only.",
        transfer_gate="Report original 5 percent relative gain and paired interval against 32-byte time. To "
                      "promote a new role policy it also must reach 5 percent relative gain against the established "
                      "boundary specialist with an upper paired CI below zero. Development is a separate stage."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("local Q3 screen source changed")
    return cfg


def project_case(job):
    cfg, root, case, catalog, registered = job
    start = perf_counter()
    static, mass, residues, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    if fixed.identify(case) != registered["identity"] or case["cluster"] != registered["cluster"]:
        raise ValueError("local patches received the wrong R1 trajectory")
    observations = q3.measured_centers(replica, stride, mass, residues)
    origins = registered["origins"]
    if origins[0] != cfg["observed"] - 1:
        raise ValueError("patch search needs the original first legal prefix")
    prefix_grid = np.asarray(origins)[:, None] - np.arange(cfg["observed"] - 1, -1, -1)
    packets, traces = {}, {}
    for bound, archived in zip(catalog["query"], registered["queries"], strict=True):
        task = bound["task"]
        name, cutoff, edges = task["name"], task["threshold_nm"], np.asarray(task["pairs"], dtype=int)
        if (name, len(edges)) != (archived["task"], archived["edges"]) or [
                [addresses[i], addresses[j]] for i, j in edges] != bound["names"]:
            raise ValueError("original Q3 query addresses changed")
        membership, detail = candidate_bank(static, observations[:cfg["observed"]], edges, cutoff)
        presence = np.linalg.norm(observations[:, edges[:, 0]] - observations[:, edges[:, 1]], axis=-1) < cutoff
        total = presence.sum(axis=1)
        if not np.array_equal(total, archived["counts"]):
            raise ValueError("Q3 local patch projection changed the original target")
        groups = {a: presence[:, idx].sum(axis=1) for a, idx in membership.items()}
        dims = dict(origins=origins, edges=len(edges), selected=len(edges) // 4)
        traces[name] = dict(**dims, total=total.tolist(), groups={a: v.tolist() for a, v in groups.items()})
        detail["anchors"] = {a: addresses[i] for a, i in detail["anchors"].items()}
        packets[name] = dict(**dims, total=total[prefix_grid].tolist(),
            groups={a: counts[prefix_grid].tolist() for a, counts in groups.items()}, diagnostic=detail,
            supports={a: [bound["names"][i] for i in idx] for a, idx in membership.items()})
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("R1 source changed during local patch projection")
    return case["cluster"], packets, traces, perf_counter() - start


def project(workers):
    cfg = config()
    q3.committed(CONFIG)
    _, train, _ = fixed.registered()
    catalog = {r["system"]: r for r in READZ(fixed.CATALOG)["rows"]}
    archive = {tuple(r["identity"]): r for r in READZ(fixed.TRAIN)["rows"]}
    root = q3.base.deploy.source_root()
    tick = perf_counter()
    data = q3.support.parallel(project_case, ((cfg, root, r, catalog[r["system"]],
        archive[tuple(fixed.identify(r))]) for r in train), workers)
    for index in range(5):
        q3.seal(traces_file(index), {c: full for c, _, full, _ in data if cfg["folds"][c] == index})
    results = {c: packet for c, packet, _, _ in data}
    if len(results) != 120 or sum(len(p["origins"]) for r in results.values() for p in r.values()) != 3360:
        raise ValueError("local patch projection lost original Q3 windows")
    q3.seal(PREFIX, dict(config=DIGEST(CONFIG), rows=results, wall_s=perf_counter() - tick,
                         worker_s=sum(seconds for *_, seconds in data)))


def fit(cfg, fit_rows, arms, choice):
    records = [(q["total"], q["groups"][a], q["edges"], q["selected"]) for row in fit_rows.values()
               for q in row.values() for a in arms]
    model = fit_partition_memory(records, width=cfg["observed"], dt=cfg["stride_ns"], half=choice[:2],
                                 ridge=cfg["ridge"], pooling=cfg["pooling"], recursions=cfg["recursions"])
    return adjust_partition(model, damping=1., noise=choice[2])


def generate(cfg, models, cluster, name, packet, *, roles=ROLES):
    targets, subgroups = [], []
    for seed in cfg["seeds"]:
        innovations = memory.prior.innovations(cfg, cluster, name, seed, len(packet["origins"]))
        total, group = [], []
        for engine in ENGINES:
            outputs = [rollout(models[engine][a], packet["total"], packet["groups"][a], packet["edges"],
                               packet["selected"], innovations)[:2] for a in roles]
            t, g = zip(*outputs, strict=True)
            total.append(np.stack(t))
            group.append(np.stack(g))
        targets.append(np.stack(total))
        subgroups.append(np.stack(group))
    return np.stack(targets), np.stack(subgroups)


def assess(cfg, generated, truth, edges, scale):
    expected = (len(cfg["seeds"]), len(ENGINES))
    if generated.shape[:2] != expected:
        raise ValueError("unexpected Q3 engine/seed dimensions")
    return [[[
        memory.prior.old.metrics(cfg, paths, truth, edges, scale)["primary"] for paths in group
    ] for group in seed] for seed in generated]


def native_truth(cfg, packet, trace):
    exact, _ = memory.correction.native_window(cfg, packet, trace, "boundary")
    return exact


def builds(job):
    cfg, original, previous, prefixes, traces, persist = job
    index = original["index"]
    start = perf_counter()
    train = {c: r for fold, rows in enumerate(traces) if fold not in (index, (index + 1) % 5) for c, r in rows.items()}
    cal, held = traces[(index + 1) % 5], traces[index]
    if (set(train) != set(original["fit_groups"]) or set(cal) != set(original["calibration_groups"])
            or set(held) != {c for c, _ in original["refs"]} or len(set(train) | set(cal) | set(held)) != 120):
        raise ValueError("local patch experiment changed original fit/calibration/held folds")
    strong = READZ(Path(previous["model"]))
    setting, scale = strong["choices"][memory.NATIVE], strong["scale"]
    specialist = {a: fit(cfg, train, (a,), setting) for a in ROLES[1:]}
    specialist["boundary"] = strong["models"][memory.NATIVE]
    shared = fit(cfg, train, SELECTABLE, setting)
    models = dict(specialist=specialist, shared={a: shared for a in ROLES})
    train_seconds = perf_counter() - start
    tick = perf_counter()
    risks = []
    for c, pairs in cal.items():
        for name, trace in pairs.items():
            packet = prefixes[c][name]
            simulated, _ = generate(cfg, models, c, name, packet, roles=SELECTABLE)
            risks.append((c, np.mean(assess(cfg, simulated, native_truth(cfg, packet, trace),
                                           packet["edges"], scale), axis=0)))
    means = q3.support.equal_clusters(risks).mean(0)
    calibration_risks = {engine: dict(zip(SELECTABLE, values, strict=True))
                         for engine, values in zip(ENGINES, means, strict=True)}
    selected = {engine: min(scores, key=scores.get) for engine, scores in calibration_risks.items()}
    calibration_seconds = perf_counter() - tick
    tick = perf_counter()
    predictions = [generate(cfg, models, c, n, prefixes[c][n]) for c, n in original["refs"]]
    totals, groups = (np.stack(v) for v in zip(*predictions, strict=True))
    stats = dict(index=index, refs=original["refs"], fit_groups=sorted(train), calibration_groups=sorted(cal),
                 chosen=selected, risk=calibration_risks, setup=setting, scale=scale, boundary=previous["path"])
    if not persist:
        return stats, models, totals, groups
    snapshot = DEST / f"fit_{index}.json.gz"
    path = DEST / f"paths_{index}.npz"
    q3.seal(snapshot, models)
    with path.open("xb") as stream:
        np.savez_compressed(stream, total=totals, group=groups)
    return stats | dict(model=str(snapshot), model_hash=DIGEST(snapshot), paths=str(path), path_hash=DIGEST(path),
                        fit_s=train_seconds, calibration_s=calibration_seconds, inference_s=perf_counter() - tick)


def run_folds(cfg, persist, workers):
    q3.committed(PREFIX, *(traces_file(i) for i in range(5)))
    prefixes = READZ(PREFIX)
    if prefixes["config"] != DIGEST(CONFIG):
        raise ValueError("local prefix contract changed")
    traces = [READZ(traces_file(i)) for i in range(5)]
    original = memory.prior.load_seal()["folds"]
    previous = memory.load_forecasts()["folds"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(builds, ((cfg, a, b, prefixes["rows"], traces, persist)
                                     for a, b in zip(original, previous, strict=True)))


def forecast(workers):
    cfg = config()
    tick = perf_counter()
    folds = list(run_folds(cfg, True, workers))
    WRITE(PRED, dict(config=DIGEST(CONFIG), prefix=DIGEST(PREFIX), folds=folds,
                     wall_s=perf_counter() - tick, workers=workers))


def checked():
    manifest = q3.base.read(PRED)
    q3.committed(PRED, *(Path(f[k]) for f in manifest["folds"] for k in ("model", "paths")))
    if (manifest["config"], manifest["prefix"]) != (DIGEST(CONFIG), DIGEST(PREFIX)):
        raise ValueError("sealed local candidate forecast has a bad config or prefix")
    for fold in manifest["folds"]:
        if (DIGEST(Path(fold["model"])), DIGEST(Path(fold["paths"]))) != (fold["model_hash"], fold["path_hash"]):
            raise ValueError("sealed Q3 model or paths changed")
    return manifest


def scored(cfg, manifest):
    prefixes = READZ(PREFIX)["rows"]
    labels = {(row["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for row in READZ(q3.LABELS)["rows"] for q in row["queries"]}
    prior = {(r["cluster"], r["query"], r["seed"], r["arm"]): r["primary"]
             for r in READZ(memory.RAW) if r["arm"] in (*BASELINES, "split_memory")}
    rows = []
    for fold in manifest["folds"]:
        trace = READZ(traces_file(fold["index"]))
        with np.load(fold["paths"]) as new, np.load(fold["boundary"]) as original:
            totals, groups = new["total"], new["group"]
            if not np.array_equal(totals[:, :, 0, 0], original["total"][:, :, 0]) or not np.array_equal(
                    groups[:, :, 0, 0], original["subgroup"][:, :, 0]):
                raise ValueError("established boundary specialist did not replay exactly")
        for (c, name), windows in zip(fold["refs"], totals, strict=True):
            packet = prefixes[c][name]
            truth = native_truth(cfg, packet, trace[c][name])
            expected = np.rint(np.asarray([labels[c, name][i] for i in packet["origins"]]) * packet["edges"])
            if not np.array_equal(truth, expected):
                raise ValueError("local patch evaluator changed the original task labels")
            risks = assess(cfg, windows, truth, packet["edges"], fold["scale"])
            for seed, axes in zip(cfg["seeds"], risks, strict=True):
                baseline = {a: prior.pop((c, name, seed, a)) for a in (*BASELINES, "split_memory")}
                values = {engine: dict(zip(ROLES, v, strict=True)) for engine, v in zip(ENGINES, axes, strict=True)}
                if values["specialist"]["boundary"] != baseline["split_memory"]:
                    raise ValueError("boundary specialist primary loss changed")
                rows.append(dict(cluster=c, task=name, seed=seed, fold=fold["index"], scores=values,
                                 controls=baseline, chosen=fold["chosen"], windows=len(truth)))
    if prior or len(rows) != 720 or sum(r["windows"] for r in rows if r["seed"] == cfg["seeds"][0]) != 3360:
        raise ValueError("local Q3 score changed the registered denominator")
    return rows


def summarize(cfg, rows):
    views = {f"{e}/{a}": lambda r, e=e, a=a: r["scores"][e][a] for e in ENGINES for a in ROLES}
    views.update({f"{e}/calibrated": lambda r, e=e: r["scores"][e][r["chosen"][e]] for e in ENGINES})
    views.update({a: lambda r, a=a: r["controls"][a] for a in BASELINES})
    matrix = q3.support.equal_clusters((r["cluster"], [f(r) for f in views.values()]) for r in rows)
    choice = np.random.default_rng(cfg["seed"]).integers(len(matrix), size=(cfg["bootstrap_draws"], len(matrix)))
    means = dict(zip(views, matrix.mean(0), strict=True))

    def difference(x, y):
        diff = x - y
        return dict(delta=float(diff.mean()), gain=float(1. - x.mean() / y.mean()),
                    ci95=np.quantile(diff[choice].mean(axis=1), [.025, .975]).tolist())

    anchors = ("specialist/boundary", "time", "specialist/local_swap")
    compare = {a: {b: difference(matrix[:, i], matrix[:, list(views).index(b)]) for b in anchors}
               for i, a in enumerate(views)}
    promotable = [a for a in ("specialist/calibrated", "shared/calibrated")
                  if all(compare[a][b]["gain"] >= cfg["minimum_relative_gain"] and compare[a][b]["ci95"][1] < 0.
                         for b in anchors[:2])]
    queries = defaultdict(list)
    for row in rows:
        queries[row["cluster"], row["task"]].append(row)
    opportunity = {}
    for engine in ENGINES:
        clusters, winners = [], Counter()
        for (cluster, _), run in queries.items():
            values = np.mean([[r["scores"][engine][a] for a in SELECTABLE] for r in run], axis=0)
            selected = SELECTABLE[int(values.argmin())]
            winners[selected] += 1
            frozen = run[0]["chosen"][engine]
            clusters.append((cluster, [min(values), values[SELECTABLE.index(frozen)], values[0]]))
        ranks = q3.support.equal_clusters(clusters)
        opportunity[engine] = dict(oracle=float(ranks[:, 0].mean()), winners=dict(winners),
                                   vs_calibrated=difference(ranks[:, 0], ranks[:, 1]),
                                   vs_boundary=difference(ranks[:, 0], ranks[:, 2]))
    return dict(means=means, paired=compare, promotable=promotable, retrospective=opportunity,
                pairs=len(rows), clusters=len(matrix), windows=sum(r["windows"] for r in rows if r["seed"] == cfg["seeds"][0]))


def score():
    cfg, prediction = config(), checked()
    tick = perf_counter()
    rows = scored(cfg, prediction)
    q3.seal(RAW, rows)
    WRITE(SUMMARY, dict(prediction=DIGEST(PRED), scores=DIGEST(RAW), result=summarize(cfg, rows),
                        wall_s=perf_counter() - tick))


def verify(workers):
    cfg, manifest = config(), checked()
    q3.committed(SUMMARY, RAW)
    counts = 0
    for old_fold, fresh in zip(manifest["folds"], run_folds(cfg, False, workers), strict=True):
        descriptor, models, totals, groups = fresh
        if any(old_fold[k] != v for k, v in descriptor.items()) or READZ(Path(old_fold["model"])) != models:
            raise ValueError("local Q3 fold choice or model did not replay")
        with np.load(old_fold["paths"]) as saved:
            if not np.array_equal(saved["total"], totals) or not np.array_equal(saved["group"], groups):
                raise ValueError("local Q3 physical paths did not replay")
        counts += totals.size + groups.size
    rows = scored(cfg, manifest)
    if rows != READZ(RAW) or summarize(cfg, rows) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("local Q3 risks did not replay")
    WRITE(AUDIT, dict(exact=True, components=counts, risk_records=len(rows), folds=len(manifest["folds"])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("project", "forecast", "verify"):
        {"project": project, "forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
