"""Learn and test a hard Q3 subgroup pointer with R1-only free-rollout supervision."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prism.v3.q3_partition_memory import fit_partition_memory, rollout
from prism.v3.q3_partition_relaxation import adjust_partition
from prism.v3.q3_proposer import Q3Ranker, ROLES, candidate_bank, encode_query
from scripts import v3_transfer_q3_partition_memory as fixed_transfer


fixed, q3, memory = fixed_transfer.fixed, fixed_transfer.q3, fixed_transfer.memory
DIGEST, READZ, WRITE = memory.DIGEST, memory.READZ, memory.WRITE
DEST = memory.DEST.with_name("atlas_v3_q3_proposer_v1")
CONFIG, TRAIN_PREFIX, TEACH, FIT, DEV_PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST/f for f in (
    "config.json", "r1_prefix.json.gz", "crossfit.json", "fit.json", "dev_prefix.json.gz", "predictions.json",
    "scores.json.gz", "summary.json", "audit.json"))
MODES = ("attention", "pooled", "blind")
POLICIES = (*MODES, "task_swap", "finite_search", "shared_boundary", "fixed_boundary", "time")


def freeze():
    selected = fixed_transfer.registered()
    r1 = memory.config()
    files = (Path(__file__), Path("prism/v3/q3_proposer.py"), Path("prism/v3/alignment.py"),
             Path("prism/v3/q3_partition_memory.py"), Path("prism/v3/q3_contact_partition.py"),
             Path("prism/v3/q3_partition_relaxation.py"), fixed_transfer.CONFIG, fixed_transfer.SUMMARY,
             fixed_transfer.RAW, memory.CONFIG, memory.prior.PREFIX, fixed.CONFIG, fixed.CATALOG, fixed.TRAIN,
             fixed.PREFIX, fixed.OUTCOMES, fixed.MODEL, q3.LABELS,
             *(memory.prior.data_path(i) for i in range(5)))
    keys = "seeds", "draws", "observed", "horizon", "stride_ns", "lags", "bootstrap_draws", "seed", "ridge", "pooling", "recursions"
    WRITE(CONFIG, dict(**{k: selected[k] for k in keys}, commit=q3.support.git("rev-parse", "HEAD"),
        files={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files}, folds=r1["folds"],
        choice=selected["choice"], tracks=selected["tracks"], development=selected["development"], roles=ROLES,
        modes=MODES, policies=POLICIES, width=16, epochs=12, batch=16, lr=.002, temperature=.03,
        budget_bytes=32, seed_policy="Ensemble mean logits across the same three R1 training seeds per mode.",
        proposal="For each canonical Q3 query choose one quarter of registered edges using only its first legal 21 "
                 "frames. Freeze the layout for all 14 evaluation origins. The contact universe, physical threshold, "
                 "aggregate readout, full state and 32-byte limit are unchanged. The dual fusion heads use compact "
                 "anchored contact-task tokens and interaction tokens rather than whole-protein atom tokens.",
        teacher="Use four R1 folds to fit task-independent shared subgroup dynamics over the five candidate roles. "
                "Generate paired free paths for the fifth, and seal before using its real future to create labels. "
                "Use the original 5 ns normalized W1 plus ACF loss and train all rankers only on these labels.",
        controls="Pooled and blind heads have the same parameters and share the same legality-filtered menu. Swap "
                 "only query-anchor tokens between the two native queries on the same protein. Finite search uses a "
                 "static five-role risk table estimated on R1 labels; compare fixed boundary under the same shared "
                 "kernel and the archived boundary-specific kernel separately. Dev full-menu forecasts are batched "
                 "for audit; all reported policies choose one layout before scoring."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["files"].items()):
        raise ValueError("Q3 proposer source changed")
    return cfg


def training_file(fold):
    return DEST/f"r1_{fold}.json.gz"


def load_permitted_centers(cfg, replica, stride, mass, ids, origins):
    samples = []
    with fixed.md.open(str(replica.path)) as f:
        for origin in origins:
            start = origin-cfg["observed"]+1
            f.seek(int(start*stride))
            xyz, times, _, _ = f.read(n_frames=cfg["observed"], stride=stride)
            expected = replica.time_origin_ns+(start+np.arange(cfg["observed"]))*stride*replica.dt_ns
            if len(xyz) != cfg["observed"] or not np.allclose(times.astype(float)/1000, expected, rtol=0, atol=1e-5):
                raise ValueError("adaptive Q3 read outside the declared physical prefix")
            samples.append(fixed.residue_centers(xyz, mass, ids))
    return np.stack(samples)


def project_case(job):
    cfg, root, case, catalog, old, train = job
    tick = perf_counter()
    static, mass, ids, addresses = q3.read_reference(root, case)
    replica, stride = q3.base.kernel.geometry(root, case)
    if fixed.identify(case) != old["identity"] or case["cluster"] != old["cluster"]:
        raise ValueError("native query identity changed")
    if train:
        centers = q3.measured_centers(replica, stride, mass, ids)
        observation = centers[:cfg["observed"]]
        origins = old["origins"]
        grid = np.asarray(origins)[:, None]-np.arange(cfg["observed"]-1, -1, -1)
    else:
        origins = old["origins"]
        centers = load_permitted_centers(cfg, replica, stride, mass, ids, origins)
        observation = centers[0]
        grid = slice(None)
    queries, traces = {}, {}
    for binding, registered in zip(catalog["query"], old["queries"], strict=True):
        task = binding["task"]
        name, cutoff = task["name"], task["threshold_nm"]
        edges = np.asarray(task["pairs"], dtype=int)
        if (name, len(edges)) != (registered["task"], registered["edges"]) or [[addresses[i], addresses[j]] for i, j in edges] != binding["names"]:
            raise ValueError("original Q3 physical registry changed")
        if origins[0] != cfg["observed"]-1:
            raise ValueError("selector no longer sees only first legal prefix")
        support, factors = candidate_bank(static, observation, edges, cutoff)
        presence = np.linalg.norm(centers[..., edges[:, 0], :] - centers[..., edges[:, 1], :], axis=-1) < cutoff
        total = presence.sum(-1)
        if not np.array_equal(total, registered["counts"]):
            raise ValueError("adaptive projection changed original Q3 totals")
        groups = {role: presence[..., support[role]].sum(-1) for role in ROLES}
        physical = dict(origins=origins, edges=len(edges), selected=len(edges)//4)
        queries[name] = dict(**physical, total=total[grid].tolist(), groups={a: v[grid].tolist() for a, v in groups.items()},
            edge_features=factors.tolist(), anchors=encode_query(factors, cutoff, task["horizon_ns"], 32).tolist(),
            supports=support, residues={a: [binding["names"][i] for i in idx] for a, idx in support.items()})
        if train:
            traces[name] = dict(**physical, total=total.tolist(), groups={a: v.tolist() for a, v in groups.items()})
    if q3.base.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("source changed during initial-state projection")
    return dict(identity=old["identity"], cluster=case["cluster"], queries=queries, time_s=perf_counter()-tick), traces


def project(part, workers):
    cfg = config()
    q3.committed(CONFIG) if part == "r1" else q3.committed(CONFIG, FIT)
    _, training, dev = fixed.registered()
    catalog = {r["system"]: r for r in READZ(fixed.CATALOG)["rows"]}
    selected = training if part == "r1" else dev
    old = {tuple(r["identity"]): r for r in READZ(fixed.TRAIN if part == "r1" else fixed.PREFIX)["rows"]}
    root = q3.base.deploy.source_root()
    tick = perf_counter()
    jobs = ((cfg, root, c, catalog[c["system"]], old[tuple(fixed.identify(c))], part == "r1") for c in selected)
    pairs = q3.support.parallel(project_case, jobs, workers)
    if part == "r1":
        for fold in range(5):
            rows = {r["cluster"]: arrays for r, arrays in pairs if cfg["folds"][r["cluster"]] == fold}
            q3.seal(training_file(fold), dict(config=DIGEST(CONFIG), traces=rows))
    q3.seal(TRAIN_PREFIX if part == "r1" else DEV_PREFIX, dict(config=DIGEST(CONFIG), rows=[r for r, _ in pairs],
              wall_s=perf_counter()-tick, worker_s=sum(r["time_s"] for r, _ in pairs)))


def training_traces(folds):
    result = {}
    for fold in folds:
        data = READZ(training_file(fold))
        if data["config"] != DIGEST(CONFIG) or result.keys() & data["traces"].keys():
            raise ValueError("cross-fitted teacher read overlapping training groups")
        result.update(data["traces"])
    return result


def fit_shared(cfg, cases):
    traces = [(query["total"], group, query["edges"], query["selected"]) for row in cases.values()
              for query in row.values() for group in query["groups"].values()]
    q, g, noise = cfg["choice"]
    return adjust_partition(fit_partition_memory(traces, width=cfg["observed"], dt=cfg["stride_ns"], half=(q, g),
                            ridge=cfg["ridge"], pooling=cfg["pooling"], recursions=cfg["recursions"]),
                            damping=1., noise=noise)


def generate(cfg, model, row, task, query):
    totals, subgroup = [], []
    for seed in cfg["seeds"]:
        shape = len(query["origins"]), cfg["draws"], cfg["horizon"]
        key = (*row["identity"], task, seed)
        cores = np.random.default_rng(q3.paired.seed_for(*key)).standard_normal(shape)
        attached = np.random.default_rng(q3.paired.seed_for(*key, "subgroup-innovation")).standard_normal(shape)
        noise = np.stack((cores, attached), axis=-1)
        cells = [rollout(model, query["total"], query["groups"][a], query["edges"], query["selected"], noise)[:2] for a in ROLES]
        total, group = zip(*cells, strict=True)
        totals.append(np.stack(total))
        subgroup.append(np.stack(group))
    return np.stack(totals), np.stack(subgroup)


def teacher_fold(job):
    cfg, fold, active = job
    started = perf_counter()
    fits = training_traces(i for i in range(5) if i != fold)
    roster = {r["cluster"] for r in active}
    if roster & fits.keys() or len(roster) + len(fits) != 120:
        raise ValueError("teacher fitting includes an R1 held cluster")
    model = fit_shared(cfg, fits)
    scale = float(np.median([np.std(np.asarray(q["total"])/q["edges"]) for r in fits.values() for q in r.values()]))
    fit_s = perf_counter()-started
    ids, samples = [], []
    for r in active:
        for task, query in sorted(r["queries"].items()):
            ids.append((r["cluster"], task))
            samples.append(generate(cfg, model, r, task, query)[0])
    file = DEST/f"teacher_{fold}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, total=np.stack(samples))
    return dict(fold=fold, ids=ids, fit_groups=sorted(fits), file=str(file), sha=DIGEST(file), scale=scale,
                model=model, fit_s=fit_s, wall_s=perf_counter()-started)


def teachers(workers):
    cfg = config()
    q3.committed(TRAIN_PREFIX, *(training_file(i) for i in range(5)))
    proposed = READZ(TRAIN_PREFIX)
    if proposed["config"] != DIGEST(CONFIG):
        raise ValueError("wrong R1 proposal prefixes")
    prefix = proposed["rows"]
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(teacher_fold, ((cfg, i, [r for r in prefix if cfg["folds"][r["cluster"]] == i]) for i in range(5))))
    WRITE(TEACH, dict(config=DIGEST(CONFIG), prefix=DIGEST(TRAIN_PREFIX), folds=folds, wall_s=perf_counter()-tick))


def features(query, token_swap=None):
    return tuple(torch.as_tensor(x) for x in (np.asarray(query["edge_features"], dtype=np.float32),
        np.asarray([query["supports"][a] for a in ROLES], dtype=np.int64),
        np.asarray((token_swap or query)["anchors"], dtype=np.float32)))


def fit_rankers():
    cfg = config()
    training = q3.base.read(TEACH)
    q3.committed(TEACH, *(Path(f["file"]) for f in training["folds"]))
    if training["config"] != DIGEST(CONFIG) or training["prefix"] != DIGEST(TRAIN_PREFIX):
        raise ValueError("teacher candidate paths do not match training registration")
    torch.set_num_threads(1)
    prefix = {r["cluster"]: r["queries"] for r in READZ(TRAIN_PREFIX)["rows"]}
    labels = {(r["cluster"], q["task"]): dict(zip(q["starts"], q["truth"], strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    tick = perf_counter()
    learned, records = [], []
    for fold in training["folds"]:
        if DIGEST(Path(fold["file"])) != fold["sha"]:
            raise ValueError("R1 teacher rollouts changed")
        with np.load(fold["file"]) as file:
            for (cluster, name), array in zip(fold["ids"], file["total"], strict=True):
                if cluster in fold["fit_groups"]:
                    raise ValueError("in-sample candidate supervision")
                query = prefix[cluster][name]
                truth = np.rint(np.asarray([labels[cluster, name][i] for i in query["origins"]])*query["edges"])
                risks = [[memory.prior.old.metrics(cfg, path, truth, query["edges"], fold["scale"])["primary"]
                          for path in seed_paths] for seed_paths in array]
                if np.asarray(risks).dtype.kind != "f" or not np.isfinite(risks).all():
                    raise ValueError("candidate teacher missing original Q3 scoring")
                value = np.mean(risks, axis=0)
                learned.append((features(query), torch.softmax(torch.from_numpy((-value/cfg["temperature"]).astype(np.float32)), 0)))
                records.append(dict(cluster=cluster, task=name, risks=risks, mean=value.tolist()))
    if len(learned) != 240:
        raise ValueError("teacher lost native R1 supervision")
    supervision = DEST/"r1_risks.json.gz"
    q3.seal(supervision, records)
    mean = q3.support.equal_clusters((r["cluster"], r["mean"]) for r in records).mean(0)
    bank, duration = {}, {}
    for mode in MODES:
        started = perf_counter()
        bank[mode] = []
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Q3Ranker(cfg["width"], mode=mode)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.005)
            log = []
            for _ in range(cfg["epochs"]):
                order = rng.permutation(len(learned))
                loss_epoch = 0.
                for offset in range(0, len(order), cfg["batch"]):
                    examples = order[offset:offset+cfg["batch"]]
                    loss = torch.stack([-(learned[i][1]*torch.log_softmax(model(*learned[i][0]), 0)).sum()
                                       for i in examples]).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite Q3 proposal training")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    loss_epoch += float(loss.detach())*len(examples)
                log.append(loss_epoch/len(learned))
            path = DEST/f"{mode}_{seed}.pt"
            with path.open("xb") as stream:
                torch.save(model.state_dict(), stream)
            bank[mode].append(dict(path=str(path), sha=DIGEST(path), loss=log, seed=seed))
        duration[mode] = perf_counter()-started
    started = perf_counter()
    shared = fit_shared(cfg, training_traces(range(5)))
    WRITE(FIT, dict(config=DIGEST(CONFIG), teacher=DIGEST(TEACH), checkpoint=bank, shared=shared,
       finite_choice=ROLES[int(mean.argmin())], finite_risks=dict(zip(ROLES, mean, strict=True)),
       supervised_queries=len(learned), training_s=duration, shared_fit_s=perf_counter()-started,
       wall_s=perf_counter()-tick, r1_risks=DIGEST(supervision)))


def load_models(cfg, fit):
    q3.committed(FIT, *(Path(item["path"]) for bank in fit["checkpoint"].values() for item in bank))
    if fit["config"] != DIGEST(CONFIG) or fit["teacher"] != DIGEST(TEACH):
        raise ValueError("wrong task pointer checkpoint")
    result = {}
    for mode, bank in fit["checkpoint"].items():
        result[mode] = []
        for item in bank:
            if DIGEST(Path(item["path"])) != item["sha"]:
                raise ValueError("pointer weights changed")
            model = Q3Ranker(cfg["width"], mode=mode)
            model.load_state_dict(torch.load(item["path"], map_location="cpu", weights_only=True))
            result[mode].append(model.eval())
    return result


def decisions(row, models, fit):
    result = {}
    names = sorted(row["queries"])
    for name, other in zip(names, names[::-1], strict=True):
        q, swap = row["queries"][name], row["queries"][other]
        pred = {}
        with torch.inference_mode():
            for policy in (*MODES, "task_swap"):
                source = "attention" if policy == "task_swap" else policy
                values = features(q, swap if policy == "task_swap" else None)
                pred[policy] = torch.stack([r(*values) for r in models[source]]).mean(0).tolist()
        choices = {a: ROLES[int(np.argmax(x))] for a, x in pred.items()}
        choices.update(shared_boundary="boundary", finite_search=fit["finite_choice"])
        result[name] = dict(choices=choices, scores=pred, selected_residues={a: q["residues"][r] for a, r in choices.items()})
    return result


def dev_job(job):
    cfg, kernel, row = job
    return np.stack([generate(cfg, kernel, row, task, query)[0] for task, query in sorted(row["queries"].items())])


def dev_forecast(workers):
    cfg = config()
    q3.committed(DEV_PREFIX)
    torch.set_num_threads(1)
    fit = q3.base.read(FIT)
    models = load_models(cfg, fit)
    source = READZ(DEV_PREFIX)
    if source["config"] != DIGEST(CONFIG) or Counter(r["identity"][0] for r in source["rows"]) != cfg["tracks"]:
        raise ValueError("wrong native proposer development cohort")
    rows = source["rows"]
    tick = perf_counter()
    choices = [decisions(row, models, fit) for row in rows]
    rank_s = perf_counter()-tick
    with ProcessPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(dev_job, ((cfg, fit["shared"], row) for row in rows)))
    file = DEST/"dev_paths.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, totals=np.stack(paths))
    WRITE(PRED, dict(config=DIGEST(CONFIG), prefix=DIGEST(DEV_PREFIX), fit=DIGEST(FIT), file=str(file), sha=DIGEST(file),
                    identities=[r["identity"] for r in rows], choices=choices, rank_s=rank_s, wall_s=perf_counter()-tick))


def summarize(cfg, rows):
    result = {}
    for track in cfg["tracks"]:
        selected = [r for r in rows if r["identity"][0] == track]
        valid = [r for r in selected if all(r["risks"][p] is not None for p in POLICIES)]
        values = q3.support.equal_clusters((r["cluster"], [r["risks"][a] for a in POLICIES]) for r in valid)
        boots = np.random.default_rng(cfg["seed"]).integers(len(values), size=(cfg["bootstrap_draws"], len(values)))
        means, samples = values.mean(0), values[boots].mean(1)
        paired = {a: dict(delta=float(means[0]-means[j]), ci95=np.quantile(samples[:, 0]-samples[:, j],[.025,.975]).tolist(),
                         relative_gain=float(1-means[0]/means[j])) for j, a in enumerate(POLICIES) if j}
        queries = [r for r in selected if r["seed"] == cfg["seeds"][0]]
        result[track] = dict(queries=len(queries), pairs=len(selected), valid=len(valid), clusters=len(values),
            windows=sum(r["windows"] for r in queries), means=dict(zip(POLICIES, means, strict=True)), paired=paired,
            selections={p: dict(Counter(r["choices"][p] for r in queries)) for p in (*MODES, "task_swap")},
            anchor_changes=sum(r["anchor_changed"] for r in queries),
            oracle_regret=float(q3.support.equal_clusters((r["cluster"], r["risks"]["attention"]-min(r["candidate"]))
                for r in valid).mean()))
    return result


def load_prediction():
    pred = q3.base.read(PRED)
    q3.committed(PRED, Path(pred["file"]))
    if (pred["config"], pred["prefix"], pred["fit"], pred["sha"]) != tuple(DIGEST(p) for p in (CONFIG, DEV_PREFIX, FIT, Path(pred["file"]))):
        raise ValueError("sealed adaptive candidate paths changed")
    return pred


def score():
    cfg = config()
    pred = load_prediction()
    fixed_scores = {(tuple(r["identity"]), r["task"], r["seed"]): r["scores"] for r in READZ(fixed_transfer.RAW)}
    native = {tuple(r["identity"]): r for r in READZ(fixed.OUTCOMES)["rows"]}
    scale = q3.base.read(fixed.MODEL)["normalization"]
    results = []
    tick = perf_counter()
    with np.load(pred["file"]) as archive:
        for identity, choices, sample in zip(pred["identities"], pred["choices"], archive["totals"], strict=True):
            key = tuple(identity)
            row = native.pop(key)
            for query, paths in zip(sorted(row["queries"], key=lambda r: r["task"]), sample, strict=True):
                q = query["task"]
                truth = np.asarray(query["counts"])
                policy = choices[q]["choices"]
                resolved = choices[q]["selected_residues"]
                anchor_changed = resolved["attention"] != resolved["task_swap"]
                for seed, seed_paths in zip(cfg["seeds"], paths, strict=True):
                    candidate = [memory.prior.old.metrics(cfg, value, truth, query["edges"], scale)["primary"] for value in seed_paths]
                    reference = fixed_scores.pop((key, q, seed))
                    risks = {a: candidate[ROLES.index(role)] for a, role in policy.items()}
                    risks.update(fixed_boundary=reference["split_memory"]["primary"], time=reference["time"]["primary"])
                    results.append(dict(identity=key, cluster=row["cluster"], task=q, seed=seed, windows=len(truth),
                        choices=policy, anchor_changed=anchor_changed, candidate=candidate, risks=risks))
    if native or fixed_scores or len(results) != 666:
        raise ValueError("adaptive comparison lost native Q3 pairs")
    q3.seal(RAW, results)
    WRITE(SUMMARY, dict(tracks=summarize(cfg, results), predictions=DIGEST(PRED), raw=DIGEST(RAW), wall_s=perf_counter()-tick))


def verify(workers):
    cfg = config()
    torch.set_num_threads(1)
    pred = load_prediction()
    q3.committed(RAW, SUMMARY)
    fit = q3.base.read(FIT)
    models = load_models(cfg, fit)
    rows = READZ(DEV_PREFIX)["rows"]
    if pred["choices"] != [decisions(r, models, fit) for r in rows]:
        raise ValueError("chosen hard Q3 memberships did not replay")
    components = 0
    with np.load(pred["file"]) as archive, ProcessPoolExecutor(max_workers=workers) as pool:
        replay = pool.map(dev_job, ((cfg, fit["shared"], r) for r in rows))
        for predicted, reconstructed in zip(archive["totals"], replay, strict=True):
            if not np.array_equal(predicted, reconstructed):
                raise ValueError("frozen candidate rollout did not replay")
            components += reconstructed.size
    if q3.base.read(SUMMARY)["tracks"] != summarize(cfg, READZ(RAW)):
        raise ValueError("adaptive comparison statistics did not reproduce")
    WRITE(AUDIT, dict(exact=True, trajectory_decisions=len(rows), exact_target_counts=components))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "r1", "teacher", "fit", "dev", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in ("r1", "dev"):
        project(args.stage, args.workers)
    elif args.stage in ("teacher", "forecast", "verify"):
        {"teacher": teachers, "forecast": dev_forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit_rankers, "score": score}[args.stage]()
