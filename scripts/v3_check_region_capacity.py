"""Repeat the frozen R1 physical menu with the same probe family as tuned H5."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v2.query_projector import _operand_supports
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3.region_library import RegionLibrary, physical_key
from scripts import v3_audit_region_coverage as base

native, prior, write, digest = base.native, base.prior, base.write, base.digest
DEST = base.DEST.with_name("atlas_v3_region_capacity_v1")
CONFIG, DECISIONS, SCORES, SUMMARY = (DEST / name for name in ("config.json", "decisions.json.gz", "scores.json.gz", "summary.json"))


def freeze():
    parent, _ = base.registered()
    source_paths = [Path(__file__), base.CONFIG, base.EVIDENCE, base.DECISIONS, *map(Path, parent["sources"])]
    parent["sources"] = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in source_paths}
    selected = native.read_gzip(base.DECISIONS)
    h5 = [i for i, program in enumerate(base.HISTORY) if program[0] == 5]
    probes = {fold: {family: base.HISTORY[min(h5, key=lambda i: row["history_risks"][i])][1:]
                     for family, row in arms["fold_ranked"].items()} for fold, arms in selected["models"].items()}
    parent.update(commit=prior.git("rev-parse", "HEAD"), probes=probes,
                  scope="Method sensitivity on the same already exposed R1 diagnostic. No new trajectories, task or score.",
                  design="Reuse previously sealed physical menus. The tuned H5 probe family comes solely from B on "
                         "the other four cluster folds. Use that same probe for all 40-byte layouts including H5. "
                         "Rerank the fixed oracle menus on B under the new probe, then seal choices before C is opened. "
                         "Keep the previously cross-fitted ranker's and blind head's physical selections fixed; their "
                         "scores characterize capacity sensitivity, not retraining. Shorter histories keep their prior rules.",
                  variation="Frozen B menus retain prior screening under the original quadratic probe and cover only "
                            "its shortlisted pairs. This audit tests sensitivity for those physical layouts.")
    write(CONFIG, parent)


def registered():
    cfg, cases = native.read(CONFIG), base.registered()[1]
    if any(digest(Path(path)) != value for path, value in cfg["sources"].items()):
        raise ValueError("changed frozen common-critic inputs")
    return cfg, cases


def decision_case(job):
    case, cfg, old, frozen = job
    began = perf_counter()
    ref, observed, indices, origins, tasks = prior.structure(case, cfg, blocks="select")
    sparse, lib, cache = expanded_bank(ref), RegionLibrary(ref), {}
    if [base.encode_program(ref, c) for c in sparse] != old["sparse"]:
        raise ValueError("changed common candidate library")
    methods = cfg["probes"][str(cfg["folds"][case["cluster"]])]
    records = []
    for (family, task), old_choice, menu in zip(tasks, old["rows"], frozen["rows"], strict=True):
        if (family, task.hash) != (old_choice["family"], old_choice["task_hash"]) or task.hash != menu["task_hash"]:
            raise ValueError("changed task fingerprint")
        if menu["status"] != "selected":
            records.append(old_choice)
            continue
        bank = lib.augment(task, sparse)
        if [base.encode_program(ref, c) for c in bank[len(sparse):]] != old_choice["bank_additions"]:
            raise ValueError("frozen auxiliary program no longer binds")
        actions = sorted({tuple(pair) for members in menu["menus"].values() for pair in members})
        touched = sorted({i for action in actions for i in action})
        index = {slot: j+1 for j, slot in enumerate(touched)}
        nodes = (task.observable, *(bank[i].node for i in touched))
        values = base.program_traces(nodes, observed, cache)
        fit, yfit = prior.responses(family, task, values[0], origins["fit"])
        b, truth = prior.responses(family, task, values[0], origins["select"])
        if fit.tolist() != old_choice["fit"] or b.tolist() != old_choice["select"]:
            raise ValueError("candidate fit and selection origins changed")
        order, ridge = methods[family]
        numbered = [((0, 5-len(a)), *((index[i], 1) for i in a)) for a in actions]
        score = base.critic.risks(values, tuple(n.op for n in nodes), numbered, fit, b, yfit, truth, family,
                                  draws=cfg["residual_draws"], order=order, ridge=ridge).mean(axis=1)
        lookup = dict(zip(actions, score, strict=True))
        winners = {key: min(map(tuple, menu["menus"][key]), key=lambda a: (lookup[a], a)) for key in base.CHOICES}
        arms = {}
        for label, arm in old_choice["arms"].items():
            if label != "replace_region":
                arms[label] = arm if label in ("tuned_history", "local_tuned_history") else dict(arm, probe=(order, ridge))
        budget = prior.diagnostic_budget(cfg, family, task)
        kinds = tuple(c.node.op for c in bank)
        coords = np.stack([ref.xyz_nm[0, list(c.atoms)].mean(axis=0) for c in bank])
        operands = [tuple(tuple(sorted(g)) for g in _operand_supports(c.node, ref)) for c in bank]
        legal, distances = prior.scope(ref, task, budget, bank, operands, coords)
        target_key = physical_key(task.observable, ref)
        seen = {target_key}
        allowed = []
        for i in legal:
            key = physical_key(bank[i].node, ref)
            if key not in seen:
                allowed.append(i)
                seen.add(key)
        swap = prior.choose_swaps(winners["expanded"], allowed, kinds, bank, distances)
        if swap is not None and (len(swap) == 1 or prior.legal_pair(task, budget, bank, swap)):
            winners["replace_region"] = swap
        for key, members in winners.items():
            arms[key] = dict(layout=prior.layout(5-len(members), *members), probe=(order, ridge),
                             programs=[base.encode_program(ref, bank[i]) for i in members])
        records.append(dict(old_choice, arms=arms, validated_menus=len(actions),
                            replacement_scores={k: float(lookup[a]) for k, a in winners.items() if k in base.CHOICES}))
    return dict(cluster=case["cluster"], system=case["system"], sparse=old["sparse"], rows=records,
                read_frames=len(indices), seconds=perf_counter()-began)


def select(workers):
    if DECISIONS.exists():
        raise FileExistsError(DECISIONS)
    cfg, cases = registered()
    started = perf_counter()
    old = native.read_gzip(base.DECISIONS)
    trial = native.read_gzip(base.EVIDENCE)
    jobs = []
    for case, a, b in zip(cases, old["records"], trial["records"], strict=True):
        if {a["cluster"], b["cluster"], case["cluster"]} != {case["cluster"]}:
            raise ValueError("crossing study protein clusters")
        jobs.append((case, cfg, a, b))
    records = prior.parallel(decision_case, jobs, workers)
    native.writez(DECISIONS, dict(config_sha256=digest(CONFIG), records=records, workers=workers,
        wall_seconds=perf_counter()-started, worker_seconds=sum(r["seconds"] for r in records)))


def score(workers):
    if SCORES.exists():
        raise FileExistsError(SCORES)
    cfg, cases = registered()
    start = perf_counter()
    for path in (CONFIG, DECISIONS):
        if prior.git("rev-parse", f"HEAD:{path}") != prior.git("hash-object", str(path)):
            raise ValueError("seal common-capacity decisions before reading C")
    sealed = native.read_gzip(DECISIONS)
    if sealed["config_sha256"] != digest(CONFIG):
        raise ValueError("frozen capacity protocol changed")
    records = prior.parallel(base.score_case, ((c, cfg, a) for c, a in zip(cases, sealed["records"], strict=True)), workers)
    native.writez(SCORES, dict(decisions_sha256=digest(DECISIONS), records=records))
    prior_data = native.read_gzip(base.DECISIONS)
    changes = {family: Counter() for family in prior.FAMILIES}
    for a, b in zip(prior_data["records"], sealed["records"], strict=True):
        for original, new in zip(a["rows"], b["rows"], strict=True):
            if "arms" in new:
                for arm in base.CHOICES:
                    changes[new["family"]][arm] += original["arms"][arm]["layout"] != new["arms"][arm]["layout"]
    write(SUMMARY, dict(families=base.summarize(cfg, records), changed_hard_selections=changes,
        scores_sha256=digest(SCORES), decisions_sha256=digest(DECISIONS), workers=workers,
        wall_seconds=perf_counter()-start, worker_seconds=sum(row["seconds"] for row in records)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "select", "score"))
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"select": select, "score": score}[args.stage](args.workers)
