"""Compare static physical support expansion with equal-search and tuned-history controls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v2.operators import execute
from prism.v2.query_projector import _operand_supports
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3 import auxiliary_opportunity as prior_probe, region_critic as critic
from prism.v3.region_library import RegionLibrary, physical_key
from scripts import v3_audit_auxiliary_opportunity as prior

DEST = prior.DEST.with_name("atlas_v3_region_coverage_v1")
CONFIG, EVIDENCE, DECISIONS, SCORES, SUMMARY = (DEST / p for p in
    ("config.json", "selection_evidence.json.gz", "decisions.json.gz", "scores.json.gz", "summary.json"))
native = prior.native
digest, write = native.file_hash, native.coverage._write
HISTORY = tuple((h, order, ridge) for h in range(1, 6) for order, ridge in ((1, .03), (1, .3), (2, .15), (2, 1.)))
BASE = (2, .15)
CHOICES = ("sparse", "matched", "expanded")
SOURCES = ("whole_chain", "sidechain", "query_backbone", "query_nonlocal", "query_template")
CONTRASTS = (("expanded", "matched"), ("matched", "sparse"), ("expanded", "sparse"),
             ("expanded", "tuned_H5"), ("expanded", "tuned_history"), ("expanded", "local_tuned_history"),
             ("expanded", "replace_region"), ("fold_ranked", "tuned_history"),
             ("fold_ranked", "tuned_H5"), ("fold_ranked", "fold_blind_head"), ("fold_ranked", "topology_rule"))
PRIMARY = {("matched", "sparse"), ("expanded", "tuned_history"), ("fold_ranked", "tuned_history")}


def freeze():
    parent, cases = prior.registered()
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    paths = [Path(__file__), prior.CONFIG, Path(prior.__file__), Path(prior_probe.__file__), Path(critic.__file__),
             Path("prism/v3/region_library.py"), Path("prism/v2/context_projector.py"),
             *map(Path, parent["sources"])]
    write(CONFIG, dict(
        **{k: parent[k] for k in ("blocks", "observed_frames", "horizon_frames", "stride_ns", "minimum_eligible",
                                 "t03_layout_max_dim", "balanced_shortlist_per_operator", "residual_draws", "seed",
                                 "bootstrap_draws", "train", "folds", "minimum_family_clusters", "brier_effect",
                                 "relative_continuous_effect", "minimum_event_clusters", "minimum_disjoint_event_windows")},
        commit=prior.git("rev-parse", "HEAD"), sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        history_grid=HISTORY, fixed_critic=BASE, ranker_ridge=.15, templates_per_operator=3,
        comparisons=CONTRASTS, primary_family_interval=.99, metrics=parent["metrics"],
        split="All 120 ATLAS train R1, same previously exposed temporal blocks for paired comparison. "
              "A fits a per-task representation diagnostic. B selects within-case oracle or trains held-cluster "
              "static layout ranking and history model selection. C uses archived choices with no C fit. "
              "No independent development, validation or confirmation trajectories are read.",
        banks="Retain current sparse bank for control; extend with unique task-local backbone, tertiary segment "
              "geometry and existing physical templates. Operator-matched substitution keeps the identical "
              "number of admitted singles per task and operator. All search arms cap and log B pair attempts.",
        predictors="All chosen auxiliaries use 40 bytes (H4+1 or H3+1+1). Tuned H5 uses 40 bytes. "
                   "Tuned history uses at most 40 bytes. The latter searches H1–H5, linear/quadratic features "
                   "and two ridge strengths each, either on foreign R1 fold data or local B as marked.",
        policy="Fixed static menu, three proposed coordinates per operator total, preferentially include one "
               "existing global program. No held-cluster observed data or scores in the held-cluster ranker "
               "or in its static menu. Ridge predicts B risks relative to H5 from other R1 folds. "
               "Blind head sees the same task-seeded proposal menu, but has no target-relative or source descriptors.",
        inference="All decision, model and timing archives are committed before C. Native score by protein cluster. "
                  "The five-family primary intervals are 99% separately per contrast; the three contrasts "
                  "separately assess library coverage, signal opportunity and fold-transferred selection. "
                  "No joint familywise claim across the three contrasts.",
        contrasts_definition="Signs are test arm minus comparator; lower is better. Same-operator replacement uses "
                             "original atom-disjoint alternative and equal byte budget or is recorded missing.",
    ))


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != sha for p, sha in cfg["sources"].items()):
        raise ValueError("frozen physical bank dependencies changed")
    return cfg, prior.registered()[1]


def encode_program(reference, c):
    return dict(name=c.name, kind=c.node.op, source=c.library, program=repr(c.node), atoms=prior.named(reference, c.atoms))


def support_geometry(reference, task, bank):
    groups = tuple(_operand_supports(task.observable, reference))
    xyz = reference.xyz_nm[0]
    anchors = np.stack([xyz[list(g)].mean(axis=0) for g in groups])
    target = set().union(*map(set, groups))
    centers, generic, specific, distances = [], [], [], []
    for option in bank:
        ids = list(option.atoms)
        points = xyz[ids]
        center = points.mean(axis=0)
        centers.append(center)
        distance = np.linalg.norm(anchors - center, axis=1)
        distances.append(float(distance.min()))
        kind = tuple(option.node.op == key for key in prior.KINDS)
        generic.append([*kind, np.log1p(len(ids)), np.mean(np.linalg.norm(points-center, axis=1)),
                        np.log1p(np.ptp(reference.residue_index[ids])), np.arcsinh(option.reference_value)])
        source = tuple(option.library == key for key in SOURCES)
        specific.append([*source, len(target.intersection(ids)) / len(ids), np.log1p(distance.min()),
                         np.log1p(distance.max()), option.name.endswith("_phi"), option.name.endswith("_psi")])
    return np.asarray(centers), np.asarray(generic), np.asarray(specific), np.asarray(distances)


def static_catalog(cfg, bank, allowed, sparse, kinds):
    result = []
    for kind in prior.KINDS:
        first = [i for i in allowed if kinds[i] == kind and i < sparse]
        contextual = [i for i in allowed if kinds[i] == kind and i >= sparse]
        # At least one whole-chain alternative when available; topology ordering is fixed.
        source_first = list(dict.fromkeys(bank[i].library for i in contextual))
        ordered = [next(i for i in contextual if bank[i].library == label) for label in source_first]
        priorities = [*first[:1], *ordered, *contextual, *first[1:]]
        result.extend(list(dict.fromkeys(priorities))[:cfg["templates_per_operator"]])
    return tuple(sorted(result))


def action_design(members, bank, geom):
    centers, generic, specific, _ = geom
    i = members[0]
    if len(members) == 1:
        base = np.r_[generic[i], np.zeros_like(generic[i]), 0., 0., 0.]
        relative = np.r_[specific[i], np.zeros_like(specific[i])]
        return base, np.r_[base, relative]
    j = members[1]
    a, b = set(bank[i].atoms), set(bank[j].atoms)
    base = np.r_[generic[i] + generic[j], abs(generic[i] - generic[j]), 1.,
                 np.log1p(np.linalg.norm(centers[i] - centers[j])), len(a & b) / len(a | b)]
    rel = np.r_[specific[i] + specific[j], abs(specific[i] - specific[j])]
    return base, np.r_[base, rel]


def program_traces(nodes, observed, cache):
    for node in nodes:
        if node not in cache:
            values = execute(node, observed)
            if not np.isfinite(values).all():
                raise ValueError("non-finite geometry in native trajectory")
            cache[node] = values
    return np.stack([cache[node] for node in nodes])


def fold_evidence(cfg, case, reference, observed, origins, family, task, library, sparse, cache):
    target = program_traces([task.observable], observed, cache)[0]
    fit, yfit = prior.responses(family, task, target, origins["fit"])
    moments, target_truth = prior.responses(family, task, target, origins["select"])
    item = dict(cluster=case["cluster"], family=family, task_hash=task.hash, task_id=task.id,
                fit=fit.tolist(), select=moments.tolist())
    if min(len(fit), len(moments)) < cfg["minimum_eligible"]:
        return dict(item, status="insufficient_fit_or_selection_origins")
    bank = library.augment(task, sparse)
    sparse_n = len(sparse)
    kinds = tuple(c.node.op for c in bank)
    nodes = tuple(c.node for c in bank)
    values = program_traces(nodes, observed, cache)
    keys = [physical_key(c.node, reference) for c in bank]
    budget = prior.diagnostic_budget(cfg, family, task)
    operands = [tuple(tuple(sorted(g)) for g in _operand_supports(c.node, reference)) for c in bank]
    xyz = np.stack([reference.xyz_nm[0, list(c.atoms)].mean(axis=0) for c in bank])
    legal, distances = prior.scope(reference, task, budget, bank, operands, xyz)
    target_key = physical_key(task.observable, reference)
    allowed = []
    # Within one bank, a singleton contact and a distance can represent the same degree of freedom.
    seen = {target_key}
    for i in legal:
        if keys[i] not in seen:
            allowed.append(i)
            seen.add(keys[i])
    if not allowed:
        return dict(item, status="insufficient_candidates")
    eligible = [i for i in allowed if values[i, fit].std() > 1e-7]
    control = tuple(i for i in eligible if i < sparse_n)
    added = tuple(i for i in eligible if i >= sparse_n)
    if not control:
        return dict(item, status="no_matched_sparse_control")
    pools = dict(sparse=control, expanded=tuple(eligible), matched=critic.matched_pool(control, added, kinds))
    catalog = static_catalog(cfg, bank, allowed, sparse_n, kinds)
    valid = lambda pair: prior.legal_pair(task, budget, bank, pair)
    series, ops = np.vstack((target, values)), (task.observable.op, *kinds)

    def scores(layouts, order=BASE[0], ridge=BASE[1]):
        return critic.risks(series, ops, layouts, fit, moments, yfit, target_truth, family,
                            draws=cfg["residual_draws"], order=order, ridge=ridge).mean(axis=1)

    history = [float(scores([((0, h),)], order, ridge)[0]) for h, order, ridge in HISTORY]
    tested = sorted(set(eligible) | set(catalog))
    add = dict(zip(tested, scores([prior.layout(4, i) for i in tested]).tolist(), strict=True))
    beam_add = dict(zip(eligible, scores([prior.layout(3, i) for i in eligible]).tolist(), strict=True))
    menus = {name: [(min(ids, key=add.__getitem__),)] for name, ids in pools.items()}
    for name, ids in pools.items():
        values4 = np.full(len(bank), np.inf)
        values4[list(ids)] = [beam_add[i] for i in ids]
        finalists = prior_probe.shortlist(values4, kinds, cfg["balanced_shortlist_per_operator"])
        menus[name].extend(pair for pair in combinations(finalists, 2) if valid(pair))
    static = [(i,) for i in catalog] + [pair for pair in combinations(catalog, 2) if valid(pair)]
    layouts = sorted({pair for pairs in menus.values() for pair in pairs if len(pair) == 2}
                     | {pair for pair in static if len(pair) == 2})
    lookup = {(i,): score for i, score in add.items()}
    if layouts:
        lookup.update(zip(layouts, scores([prior.layout(3, *pair) for pair in layouts]).tolist(), strict=True))
    chosen = {name: min(members, key=lambda action: (lookup[action], action)) for name, members in menus.items()}
    swap = prior.choose_swaps(chosen["expanded"], allowed, kinds, bank, distances)
    refit_swap = swap is not None and (len(swap) == 1 or valid(swap))
    base_gain = history[HISTORY.index((5, *BASE))]
    geometry = support_geometry(reference, task, bank)
    designs = tuple(action_design(action, bank, geometry) for action in static)
    return dict(item, status="selected", history=history, choices=chosen, replace_region=swap if refit_swap else None,
                bank_additions=[encode_program(reference, c) for c in bank[sparse_n:]],
                size_by_type={name: dict(Counter(kinds[i] for i in ids)) for name, ids in pools.items()},
                library_added=dict(Counter(bank[i].library for i in added)), menus=menus,
                b_risk={name: [lookup[action] for action in actions] for name, actions in menus.items()},
                static=static, gain=[base_gain-lookup[action] for action in static],
                blind_design=[a.tolist() for a, _ in designs], design=[b.tolist() for _, b in designs],
                # Same catalog first choices are determined by physical source, not by the time block.
                topology_rule=(next((i for i in catalog if i >= sparse_n), catalog[0]),))


def select_case(job):
    case, cfg = job
    start = perf_counter()
    ref, observed, indices, origins, tasks = prior.structure(case, cfg, blocks="select")
    bank = expanded_bank(ref)
    lib, cache = RegionLibrary(ref), {}
    evidence = [fold_evidence(cfg, case, ref, observed, origins, family, task, lib, bank, cache) for family, task in tasks]
    return dict(cluster=case["cluster"], system=case["system"], sparse=[encode_program(ref, c) for c in bank],
                rows=evidence, read_frames=len(indices), seconds=perf_counter()-start)


def assignments(cfg, records):
    rows = [row for case in records for row in case["rows"] if row["status"] == "selected"]
    models = {}
    for fold in sorted(set(cfg["folds"].values())):
        models[str(fold)] = {arm: critic.fit_foreign_fold(rows, cfg["folds"], fold, ridge=cfg["ranker_ridge"], design=field)
                             for arm, field in (("fold_ranked", "design"), ("fold_blind_head", "blind_design"))}
    results = []
    h5 = [i for i, (h, _, _) in enumerate(HISTORY) if h == 5]
    for case in records:
        details = []
        fold = models[str(cfg["folds"][case["cluster"]])]
        for row in case["rows"]:
            shared = {key: row[key] for key in ("family", "task_hash", "task_id", "status", "fit", "select")}
            if row["status"] != "selected":
                details.append(shared)
                continue
            bank = [*case["sparse"], *row["bank_additions"]]
            choices = dict(row["choices"], topology_rule=row["topology_rule"])
            for arm, field in (("fold_ranked", "design"), ("fold_blind_head", "blind_design")):
                fitted = fold[arm][row["family"]]
                rewards = np.asarray(row[field]) @ fitted["coefficient"] + fitted["intercept"]
                choices[arm] = row["static"][int(rewards.argmax())]
            if row["replace_region"] is not None:
                choices["replace_region"] = row["replace_region"]
            fitted = fold["fold_ranked"][row["family"]]
            histories = dict(tuned_history=fitted["history"],
                             tuned_H5=min(h5, key=lambda i: fitted["history_risks"][i]),
                             local_tuned_history=int(np.argmin(row["history"])))
            arms = {name: dict(layout=prior.layout(5-len(members), *members), probe=BASE,
                               programs=[bank[i] for i in members]) for name, members in choices.items()}
            for name, i in histories.items():
                h, order, ridge = HISTORY[i]
                arms[name] = dict(layout=((0, h),), probe=(order, ridge), programs=[])
            details.append(dict(shared, arms=arms, bank_additions=row["bank_additions"],
                                size_by_type=row["size_by_type"], library_added=row["library_added"],
                                pair_attempts={name: len(menu)-1 for name, menu in row["menus"].items()},
                                static_layouts=len(row["static"])))
        results.append(dict(cluster=case["cluster"], system=case["system"], sparse=case["sparse"], rows=details))
    return models, results


def select(workers):
    if EVIDENCE.exists() or DECISIONS.exists():
        raise FileExistsError(DECISIONS)
    cfg, cases = registered()
    started = perf_counter()
    records = prior.parallel(select_case, ((case, cfg) for case in cases), workers)
    native.writez(EVIDENCE, dict(config_sha256=digest(CONFIG), records=records))
    models, assignments_by_fold = assignments(cfg, records)
    native.writez(DECISIONS, dict(config_sha256=digest(CONFIG), evidence_sha256=digest(EVIDENCE), models=models,
        records=assignments_by_fold, seconds=perf_counter()-started, workers=workers,
        worker_seconds=sum(case["seconds"] for case in records)))


def score_case(job):
    case, cfg, selected = job
    start = perf_counter()
    ref, observed, indices, windows, tasks = prior.structure(case, cfg, blocks="score")
    sparse, library = expanded_bank(ref), RegionLibrary(ref)
    if [encode_program(ref, c) for c in sparse] != selected["sparse"]:
        raise ValueError("sparse candidate definitions changed after measurement")
    aux_frames = np.r_[windows["fit"], windows["held"]]
    prefix = replace(observed, xyz_nm=observed.xyz_nm[np.searchsorted(indices, aux_frames)])
    rows, main_cache, aux_cache = [], {}, {}
    for (family, task), decision in zip(tasks, selected["rows"], strict=True):
        if (family, task.hash) != (decision["family"], decision["task_hash"]):
            raise ValueError("native task identity changed")
        details = {k: decision[k] for k in ("family", "task_hash", "task_id", "status")}
        if decision["status"] != "selected":
            rows.append(details)
            continue
        target = np.full(indices[-1]+1, np.nan)
        target[indices] = program_traces([task.observable], observed, main_cache)[0]
        fit, truth_fit = prior.responses(family, task, target, windows["fit"])
        held, truth = prior.responses(family, task, target, windows["held"])
        if fit.tolist() != decision["fit"]:
            raise ValueError("unchanged registered fit origins failed to replay")
        events = [] if family in ("T01", "T02") else list(held[truth[:, -1] > .5])
        independent = []
        for origin in events:
            if not independent or origin - independent[-1] >= cfg["observed_frames"] + cfg["horizon_frames"]:
                independent.append(origin)
        details.update(held=held.tolist(), events=len(events), disjoint_events=len(independent))
        if len(held) < cfg["minimum_eligible"]:
            rows.append(dict(details, status="insufficient_held_origins"))
            continue
        bank = library.augment(task, sparse)
        if [encode_program(ref, c) for c in bank[len(sparse):]] != decision["bank_additions"]:
            raise ValueError("query-conditioned supports changed after measurement")
        arms = decision["arms"]
        used = sorted({i for arm in arms.values() for i, _ in arm["layout"] if i})
        values = np.full((len(used) + 1, len(target)), np.nan)
        values[0] = target
        if used:
            values[1:, aux_frames] = program_traces([bank[i-1].node for i in used], prefix, aux_cache)
        kinds = (task.observable.op, *(bank[i-1].node.op for i in used))
        legacy_ids = dict(zip([0, *used], range(len(used)+1), strict=True))
        grouped = defaultdict(list)
        for arm, item in arms.items():
            layout = tuple((legacy_ids[i], h) for i, h in item["layout"])
            count = sum(h for _, h in layout)
            if count > 5 or (arm not in ("tuned_history", "local_tuned_history") and count != 5):
                raise ValueError("mismatched physical storage on held score")
            order, ridge = item["probe"]
            grouped[count, order, ridge].append((arm, layout))
        scores = {}
        for (_, order, ridge), group in grouped.items():
            risk = critic.risks(values, kinds, [lay for _, lay in group], fit, held, truth_fit, truth, family,
                                draws=cfg["residual_draws"], order=order, ridge=ridge)
            scores.update((arm, list(v)) for (arm, _), v in zip(group, risk, strict=True))
        rows.append(dict(details, scores=scores, truth_sha256=sha256(truth.tobytes()).hexdigest()))
    return dict(cluster=case["cluster"], system=case["system"], rows=rows, seconds=perf_counter()-start)


def summarize(cfg, records):
    results = {}
    for family in prior.FAMILIES:
        all_rows = [(c["cluster"], q) for c in records for q in c["rows"] if q["family"] == family]
        stats = {}
        for method, baseline in CONTRASTS:
            paired = [(root, q) for root, q in all_rows if {method, baseline} <= q.get("scores", {}).keys()]
            if not paired:
                continue
            values = prior.equal_clusters((root, [np.mean(q["scores"][k]) for k in (method, baseline)]) for root, q in paired)
            n = len(values)
            rng = np.random.default_rng(cfg["seed"])
            draws = values[rng.integers(0, n, size=(cfg["bootstrap_draws"], n))].mean(axis=1)
            delta = draws[:, 0] - draws[:, 1]
            coverage = dict(clusters=n, queries=len(paired), windows=sum(len(q["held"]) for _, q in paired),
                            positive_clusters=len({root for root, q in paired if q["events"]}),
                            positive_windows=sum(q["disjoint_events"] for _, q in paired))
            effect = cfg["primary_family_interval"] if (method, baseline) in PRIMARY else .95
            lower, upper = (1 - effect) / 2, (1 + effect) / 2
            enough = n >= cfg["minimum_family_clusters"] and (family in ("T01", "T02") or (
                coverage["positive_clusters"] >= cfg["minimum_event_clusters"] and
                coverage["positive_windows"] >= cfg["minimum_disjoint_event_windows"]))
            minimum = (cfg["relative_continuous_effect"] * draws[:, 1] if family in ("T01", "T02") else cfg["brier_effect"])
            stats[f"{method}-{baseline}"] = dict(scores=values.mean(axis=0).tolist(),
                delta=float((values[:, 0] - values[:, 1]).mean()), ci=np.quantile(delta, [lower, upper]).tolist(),
                ci_level=effect, coverage=coverage, effect_locked=bool(enough and np.quantile(delta+minimum, upper) < 0))
        results[family] = dict(status=dict(Counter(q["status"] for _, q in all_rows)), contrasts=stats)
    return results


def score(workers):
    if SCORES.exists():
        raise FileExistsError(SCORES)
    started = perf_counter()
    cfg, roster = registered()
    for path in (CONFIG, EVIDENCE, DECISIONS):
        if prior.git("rev-parse", f"HEAD:{path}") != prior.git("hash-object", str(path)):
            raise ValueError("archive configurations, selection evidence and choices before C reads")
    selections = native.read_gzip(DECISIONS)
    if (selections["config_sha256"], selections["evidence_sha256"]) != (digest(CONFIG), digest(EVIDENCE)):
        raise ValueError("wrong evidence lineage")
    jobs = []
    for case, record in zip(roster, selections["records"], strict=True):
        if (case["system"], case["cluster"]) != (record["system"], record["cluster"]):
            raise ValueError("crossing the wrong registered case")
        jobs.append((case, cfg, record))
    records = prior.parallel(score_case, jobs, workers)
    native.writez(SCORES, dict(decisions_sha256=digest(DECISIONS), records=records))
    write(SUMMARY, dict(families=summarize(cfg, records), scores_sha256=digest(SCORES),
                        decision_sha256=digest(DECISIONS), workers=workers, wall_s=perf_counter()-started,
                        worker_seconds=sum(row["seconds"] for row in records)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "select", "score"))
    cli.add_argument("--workers", type=int, default=18)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"select": select, "score": score}[args.stage](args.workers)
