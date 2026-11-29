"""Compare the widths of compact Q3 contact groups on frozen native R1 folds."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_compact_control as compact, q3_subgroup_width as width
from prism.v3.q3_partition_memory import fit_partition_memory
from prism.v3.q3_partition_relaxation import adjust_partition
from scripts import v3_screen_q3_local_patches as prior


q3, memory, fixed = prior.q3, prior.memory, prior.fixed
READZ, WRITE, DIGEST = prior.READZ, prior.WRITE, prior.DIGEST
DEST = prior.DEST.with_name("atlas_v3_q3_subgroup_width_v1")
CONFIG, PROJECTED, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "projected.json.gz", "predictions.json", "scores.json.gz", "summary.json", "audit.json"))
OLD = {"boundary_4": "boundary", "toggling_4": "toggling"}
POLICIES = ("calibrated", "conditional", "protein_shared", "sister_swap")


def freeze():
    registered, archived = prior.config(), prior.checked()
    sources = [Path(__file__), Path(width.__file__), Path(compact.__file__),
               Path("prism/v3/q3_partition_memory.py"), Path("prism/v3/q3_partition_relaxation.py"),
               prior.CONFIG, prior.PRED, prior.RAW, fixed.CATALOG, fixed.TRAIN, q3.LABELS]
    sources.extend(Path(f[k]) for f in archived["folds"] for k in ("model", "paths"))
    keys = ("folds", "observed", "stride_ns", "horizon", "seed", "seeds", "draws", "lags", "ridge", "pooling",
            "recursions", "bootstrap_draws", "minimum_relative_gain")
    WRITE(CONFIG, dict(**{k: registered[k] for k in keys}, base=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in sources},
        roles=width.ROLES, choices=width.CHOICES, policies=POLICIES, persistent_bytes=20, rank_ridge=.25,
        design="Use the same original edge universe. Fit nested one eighth, quarter or half supports ranked "
               "by reference margin or initial observed switches. The adaptive policy takes enough edges to "
               "account for 60 percent of initial switches, limited to one eighth through half; no switches "
               "use the old quarter. Refit a disjoint same-capacity distance-matched swap. Preserve both "
               "quarter specialists and all archived half lives and noise settings exactly.",
        selection="Rank physical actions using only R1 calibration path scores from groups withheld from "
                  "kernel fitting. Global fixed action, query-dependent ridge, identical protein-shared "
                  "ridge and sister-query feature intervention, with equal candidate queues. Held choices "
                  "use the first legal 21-frame prefix. Report raw fitted policies, assigned widths and "
                  "mappings. Compare held original score against strong 20-byte specialists and old time. "
                  "The original 5 percent gain plus paired 95 percent interval is required for promotion. "
                  "Held minima are descriptive and do not feed prediction. Development and confirmation sealed."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != v for p, v in cfg["sources"].items()):
        raise ValueError("Q3 subgroup width dependencies changed")
    return cfg


def project_case(job):
    cfg, root, case, catalog, old = job
    start = perf_counter()
    static, masses, residues, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    if case["track"] != "train" or case["replica"] != 1 or fixed.identify(case) != old["identity"]:
        raise ValueError("subgroup width requires original R1 identity")
    xyz = q3.measured_centers(replica, stride, masses, residues)
    origins = old["origins"]
    if origins[0] != cfg["observed"] - 1:
        raise ValueError("first prefix changed")
    records = {}
    for entry, reference in zip(catalog["query"], old["queries"], strict=True):
        task = entry["task"]
        edges = np.asarray(task["pairs"])
        if (task["name"], len(edges)) != (reference["task"], reference["edges"]) or [
                [addresses[i], addresses[j]] for i, j in edges] != entry["names"]:
            raise ValueError("original Q3 registered support changed")
        supports, context = width.bind(static, xyz[:cfg["observed"]], edges, task["threshold_nm"])
        present = np.linalg.norm(xyz[:, edges[:, 0]] - xyz[:, edges[:, 1]], axis=-1) < task["threshold_nm"]
        total = present.sum(axis=1)
        if not np.array_equal(total, reference["counts"]):
            raise ValueError("subgroup width changed original observable")
        lengths = np.linalg.norm(static[edges[:, 0]] - static[edges[:, 1]], axis=-1)
        mismatch = float(np.abs(np.sort(lengths[supports["adaptive"]]) - np.sort(lengths[supports["swap"]])).mean())
        groups = {a: dict(pairs=[entry["names"][i] for i in ids], counts=present[:, ids].sum(1).tolist())
                  for a, ids in supports.items()}
        records[task["name"]] = dict(origins=origins, edges=len(edges), total=total.tolist(),
            groups=groups, context=context.tolist(), swap_mean_distance_nm=mismatch)
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("Q3 R1 trajectory source changed")
    return case["cluster"], records, perf_counter() - start


def collect(cfg, workers):
    _, cases, _ = fixed.registered()
    catalogs = {r["system"]: r for r in READZ(fixed.CATALOG)["rows"]}
    reference = {tuple(r["identity"]): r for r in READZ(fixed.TRAIN)["rows"]}
    jobs = ((cfg, q3.base.deploy.source_root(), c, catalogs[c["system"]], reference[tuple(fixed.identify(c))])
            for c in cases)
    return q3.support.parallel(project_case, jobs, workers)


def project(workers):
    cfg = config()
    q3.committed(CONFIG)
    start = perf_counter()
    values = collect(cfg, workers)
    rows = {c: t for c, t, _ in values}
    if len(rows) != 120 or sum(len(t["origins"]) for queries in rows.values() for t in queries.values()) != 3360:
        raise ValueError("subgroup width risk denominator changed during projection")
    q3.seal(PROJECTED, dict(config=DIGEST(CONFIG), rows=rows, wall_s=perf_counter() - start,
                            worker_s=sum(row[-1] for row in values)))


def inputs(trace, arm, grid):
    group = trace["groups"][arm]
    return np.asarray(trace["total"])[grid], np.asarray(group["counts"])[grid], trace["edges"], len(group["pairs"])


def paths(cfg, models, cluster, query, trace):
    origins = trace["origins"]
    past = np.asarray(origins)[:, None] - np.arange(cfg["observed"] - 1, -1, -1)
    prefixes = {a: inputs(trace, a, past) for a in width.ROLES}
    result = []
    for seed in cfg["seeds"]:
        noise = memory.prior.innovations(cfg, cluster, query, seed, len(origins))
        result.append([np.stack(compact.rollout(models[a], *prefixes[a], noise)[:2], axis=-1) for a in width.ROLES])
    return np.asarray(result)


def scores(cfg, generated, truth, edges, scale):
    return np.array([[memory.prior.old.metrics(cfg, p[..., 0], truth, edges, scale)["primary"] for p in seed]
                     for seed in generated])


def true_counts(cfg, trace):
    future = np.asarray(trace["origins"])[:, None] + np.arange(1, cfg["horizon"] + 1)
    return np.asarray(trace["total"])[future]


def choose(fit, records, global_action):
    names = sorted(records)
    if len(names) != 2:
        raise ValueError("Q3 task intervention requires two original tasks per protein")
    context = np.asarray([records[a]["context"] for a in names])
    query_risks = width.ranks(fit["conditional"], context)
    shared_risk = width.ranks(fit["protein_shared"], context.mean(0))
    shared = width.CHOICES[shared_risk.argmin()]
    chosen = [width.CHOICES[i] for i in query_risks.argmin(axis=1)]
    return {name: dict(calibrated=global_action, conditional=a, protein_shared=shared,
                       sister_swap=b, rank=value.tolist())
            for name, a, b, value in zip(names, chosen, reversed(chosen), query_risks, strict=True)}


def run_fold(job):
    cfg, ref, archive, persist = job
    fit, cal = set(ref["fit_groups"]), set(ref["calibration_groups"])
    held = {c for c, _ in ref["refs"]}
    if fit & cal or (fit | cal) & held or (fit | cal | held) != set(archive):
        raise ValueError("Q3 width fit and fold groups changed")
    start = perf_counter()
    original = READZ(Path(ref["model"]))["specialist"]
    train = [t for c in sorted(fit) for t in archive[c].values()]
    choices = ref["setup"]
    models = {a: original[b] for a, b in OLD.items()}
    for a in width.ROLES:
        if a not in models:
            model = fit_partition_memory([inputs(t, a, slice(None)) for t in train], width=cfg["observed"],
                    dt=cfg["stride_ns"], half=choices[:2], ridge=cfg["ridge"], pooling=cfg["pooling"],
                    recursions=cfg["recursions"])
            models[a] = adjust_partition(model, damping=1., noise=choices[2])
    fit_s = perf_counter() - start
    start = perf_counter()
    features, shared, risks = [], [], []
    for c in sorted(cal):
        cases = archive[c]
        common = np.mean([t["context"] for t in cases.values()], axis=0)
        for name, t in cases.items():
            features.append(t["context"])
            shared.append(common)
            risks.append(scores(cfg, paths(cfg, models, c, name, t), true_counts(cfg, t), t["edges"],
                                ref["scale"]).mean(0)[:len(width.CHOICES)])
    ranks = dict(conditional=width.fit_ranker(features, risks, cfg["rank_ridge"]),
                 protein_shared=width.fit_ranker(shared, risks, cfg["rank_ridge"]))
    mean = np.mean(risks, axis=0)
    baseline = width.CHOICES[np.argmin(mean)]
    calibration_s = perf_counter() - start
    start = perf_counter()
    decisions = {c: choose(ranks, archive[c], baseline) for c in sorted(held)}
    outputs = np.asarray([paths(cfg, models, c, n, archive[c][n]) for c, n in ref["refs"]])
    descriptor = {k: ref[k] for k in ("index", "refs", "fit_groups", "calibration_groups", "scale", "setup")}
    descriptor.update(decisions=decisions, calibration_risks=dict(zip(width.CHOICES, mean.tolist(), strict=True)),
                      calibrated=baseline)
    snapshot = dict(models=models, ranks=ranks)
    if not persist:
        return descriptor, snapshot, outputs
    model_path, path = (DEST / f"{name}_{ref['index']}.{suffix}" for name, suffix in
                        [("fit", "json.gz"), ("paths", "npz")])
    q3.seal(model_path, snapshot)
    with path.open("xb") as f:
        np.savez_compressed(f, counts=outputs)
    return descriptor | dict(model=str(model_path), model_hash=DIGEST(model_path), paths=str(path),
        path_hash=DIGEST(path), fit_s=fit_s, calibration_s=calibration_s, inference_s=perf_counter() - start)


def run(cfg, workers, persist):
    q3.committed(CONFIG, PROJECTED)
    archive = READZ(PROJECTED)
    if archive["config"] != DIGEST(CONFIG):
        raise ValueError("Q3 subgroup width input provenance changed")
    with ProcessPoolExecutor(max_workers=workers) as processes:
        return list(processes.map(run_fold, ((cfg, ref, archive["rows"], persist) for ref in prior.checked()["folds"])))


def forecast(workers):
    cfg = config()
    start = perf_counter()
    folds = run(cfg, workers, True)
    WRITE(PRED, dict(config=DIGEST(CONFIG), projected=DIGEST(PROJECTED), folds=folds,
                     wall_s=perf_counter() - start, workers=workers))


def checked():
    p = q3.base.read(PRED)
    q3.committed(PRED, *(Path(f[k]) for f in p["folds"] for k in ("model", "paths")))
    if (p["config"], p["projected"]) != (DIGEST(CONFIG), DIGEST(PROJECTED)) or any(
            DIGEST(Path(f[k])) != f[f"{name}_hash"] for f in p["folds"] for k, name in (("model", "model"), ("paths", "path"))):
        raise ValueError("sealed Q3 width predictions changed")
    return p


def scored(cfg, prediction):
    archive = READZ(PROJECTED)["rows"]
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    controls = {(r["cluster"], r["task"], r["seed"]): r for r in READZ(prior.RAW)}
    old = {f["index"]: f for f in prior.checked()["folds"]}
    records = []
    for f in prediction["folds"]:
        desc = old[f["index"]]
        with np.load(f["paths"]) as saved, np.load(desc["paths"]) as previous:
            paths_ = saved["counts"]
            for a, b in OLD.items():
                prev = prior.ROLES.index(b)
                current = width.ROLES.index(a)
                if not np.array_equal(paths_[:, :, current, ..., 0], previous["total"][:, :, 0, prev]) or not np.array_equal(
                        paths_[:, :, current, ..., 1], previous["group"][:, :, 0, prev]):
                    raise ValueError("original quarter subgroup paths failed exact replay")
        for (c, n), value in zip(f["refs"], paths_, strict=True):
            t = archive[c][n]
            truth = np.rint(np.asarray([labels[c, n][i] for i in t["origins"]]) * t["edges"])
            if not np.array_equal(truth, true_counts(cfg, t)):
                raise ValueError("Q3 width original future label changed")
            selection = f["decisions"][c][n]
            for seed, score in zip(cfg["seeds"], scores(cfg, value, truth, t["edges"], f["scale"]), strict=True):
                old_score = controls.pop((c, n, seed))
                arms = dict(zip(width.ROLES, score.tolist(), strict=True))
                if any(arms[a] != old_score["scores"]["specialist"][b] for a, b in OLD.items()):
                    raise ValueError("original quarter subgroup risk changed")
                arms.update({p: arms[selection[p]] for p in POLICIES}, time=old_score["controls"]["time"])
                records.append(dict(cluster=c, query=n, seed=seed, windows=len(truth), arms=arms,
                                    widths={a: len(x["pairs"]) for a, x in t["groups"].items()},
                                    selection={p: selection[p] for p in POLICIES}))
    if controls or len(records) != 720 or sum(r["windows"] for r in records if r["seed"] == cfg["seeds"][0]) != 3360:
        raise ValueError("Q3 width scoring denominators changed")
    return records


def summarize(cfg, rows):
    arms = (*width.ROLES, *POLICIES, "time")
    grouped = q3.support.equal_clusters((r["cluster"], [r["arms"][a] for a in arms]) for r in rows)
    samples = np.random.default_rng(cfg["seed"]).integers(len(grouped), size=(cfg["bootstrap_draws"], len(grouped)))
    means = dict(zip(arms, grouped.mean(0).tolist(), strict=True))

    def contrast(a, b):
        diff = grouped[:, arms.index(a)] - grouped[:, arms.index(b)]
        return dict(delta=float(diff.mean()), gain=1. - means[a] / means[b],
                    ci95=np.quantile(diff[samples].mean(1), [.025, .975]).tolist())

    references = (*OLD, "time", "calibrated", "protein_shared", "sister_swap", "swap")
    paired = {a: {b: contrast(a, b) for b in references if b != a} for a in arms}
    promotable = [a for a in (*width.CHOICES, *POLICIES[:2]) if a not in OLD and all(
        paired[a][b]["gain"] >= cfg["minimum_relative_gain"] and paired[a][b]["ci95"][1] < 0.
        for b in (*OLD, "time"))]
    first = [r for r in rows if r["seed"] == cfg["seeds"][0]]
    assignment = {a: dict(Counter(r["selection"][a] for r in first)) for a in POLICIES}
    swaps = sum(r["selection"]["conditional"] != r["selection"]["sister_swap"] for r in first)
    query_rows = {(r["cluster"], r["query"]): [] for r in first}
    for r in rows:
        query_rows[r["cluster"], r["query"]].append([r["arms"][a] for a in (*width.CHOICES, "calibrated")])
    query_mean = {key: np.mean(value, axis=0) for key, value in query_rows.items()}
    oracle = q3.support.equal_clusters((c, float(v[:-1].min())) for (c, _), v in query_mean.items()).mean()
    return dict(means=means, paired=paired, promotable=promotable, assignment=assignment,
                sister_action_changes=swaps, pairs=len(rows), clusters=len(grouped),
                windows=sum(r["windows"] for r in first), retrospective_best=float(oracle))


def score():
    cfg, p = config(), checked()
    start = perf_counter()
    rows = scored(cfg, p)
    q3.seal(RAW, rows)
    result = summarize(cfg, rows)
    WRITE(SUMMARY, dict(forecast=DIGEST(PRED), scores=DIGEST(RAW), result=result, wall_s=perf_counter() - start))
    print(result["means"], result["promotable"], flush=True)


def verify(workers):
    cfg, p = config(), checked()
    start = perf_counter()
    stored = READZ(PROJECTED)
    if stored["rows"] != {c: t for c, t, _ in collect(cfg, workers)}:
        raise ValueError("Q3 subgroup addresses or native trajectory projections failed replay")
    size = 0
    for f, (desc, models, paths_) in zip(p["folds"], run(cfg, workers, False), strict=True):
        if any(f[k] != v for k, v in desc.items()) or READZ(Path(f["model"])) != models:
            raise ValueError("Q3 subgroup width fit or held choice changed")
        with np.load(f["paths"]) as file:
            if not np.array_equal(file["counts"], paths_):
                raise ValueError("Q3 subgroup width generated counts failed replay")
        size += paths_.size
    rows = scored(cfg, p)
    if rows != READZ(RAW) or summarize(cfg, rows) != q3.base.read(SUMMARY)["result"]:
        raise ValueError("Q3 subgroup width original scores failed replay")
    WRITE(AUDIT, dict(exact=True, components=size, risks=len(rows), folds=len(p["folds"]), wall_s=perf_counter() - start))
    print("exact native width, fit, action, free path and risk replay", size, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "project", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("freeze", "score"):
        {"freeze": freeze, "score": score}[args.stage]()
    else:
        {"project": project, "forecast": forecast, "verify": verify}[args.stage](args.workers)
