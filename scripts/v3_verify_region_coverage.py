"""Rebind both native region audits and reconcile their archived decisions and scores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import v3_audit_region_coverage as base
from scripts import v3_check_region_capacity as capacity
from scripts.v3_verify_auxiliary_opportunity import compare_or_write


def plain(value):
    return json.loads(json.dumps(value, allow_nan=False))


def replay():
    cfg, cases = base.registered()
    equal, _ = capacity.registered()
    evidence = base.native.read_gzip(base.EVIDENCE)
    first, second = (base.native.read_gzip(run.DECISIONS) for run in (base, capacity))
    measured, matched = (base.native.read_gzip(run.SCORES) for run in (base, capacity))
    models, choices = base.assignments(cfg, evidence["records"])
    if (first["evidence_sha256"] != base.digest(base.EVIDENCE)
            or plain(models) != first["models"] or plain(choices) != first["records"]):
        raise ValueError("sealed B evidence does not reproduce fold fits and hard decisions")
    for run, settings, raw in ((base, cfg, measured), (capacity, equal, matched)):
        summary = base.native.read(run.SUMMARY)
        if (raw["decisions_sha256"] != base.digest(run.DECISIONS)
                or summary["scores_sha256"] != base.digest(run.SCORES)
                or summary["families"] != base.summarize(settings, raw["records"])):
            raise ValueError("recorded scores or cluster summaries changed")
    counts = Counter()
    coverage, chosen, paired_shapes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    max_baseline_roundoff = 0.
    for past, now, before, after, evidence_case in zip(first["records"], second["records"], measured["records"],
            matched["records"], evidence["records"], strict=True):
        if len({c["cluster"] for c in (past, now, before, after, evidence_case)}) != 1:
            raise ValueError("mismatched canonical group between runs")
        for old, new, raw, equalized, menu in zip(past["rows"], now["rows"], before["rows"], after["rows"],
                evidence_case["rows"], strict=True):
            family = old["family"]
            if len({r["task_hash"] for r in (old, new, raw, equalized, menu)}) != 1:
                raise ValueError("changed task semantics")
            if "arms" not in old:
                continue
            counts["eligible_query_menus"] += 1
            if old["size_by_type"]["sparse"] != old["size_by_type"]["matched"]:
                raise ValueError("substitution changes operator-specific search counts")
            coverage[family].update(old["library_added"])
            coverage[family].update({name: sum(kinds.values()) for name, kinds in old["size_by_type"].items()})
            paired_shapes[family].update(old["pair_attempts"])
            tuned = new["arms"]["tuned_H5"]["probe"]
            for arm, selected in new["arms"].items():
                if arm not in ("tuned_history", "local_tuned_history"):
                    if selected["probe"] != tuned or sum(h for _, h in selected["layout"]) != 5:
                        raise ValueError("equal capacity or dynamic storage drifted")
                if arm in ("fold_ranked", "fold_blind_head", "topology_rule"):
                    if selected["layout"] != old["arms"][arm]["layout"]:
                        raise ValueError("frozen OOF selection moved in capacity check")
                if arm in base.CHOICES:
                    ids = [i-1 for i, _ in selected["layout"][1:]]
                    if ids not in menu["menus"][arm]:
                        raise ValueError("capacity sensitivity selected outside sealed menu")
                    chosen[family][f"{arm}_changed"] += old["arms"][arm]["layout"] != selected["layout"]
                    chosen[family][f"{arm}_contains_new"] += any(i >= len(past["sparse"]) for i in ids)
                    chosen[family][f"{arm}_pair"] += len(ids) == 2
            if "scores" not in raw:
                continue
            error = float(np.max(abs(np.asarray(raw["scores"]["tuned_H5"]) - equalized["scores"]["tuned_H5"])))
            max_baseline_roundoff = max(error, max_baseline_roundoff)
            if (raw["held"] != equalized["held"] or raw["truth_sha256"] != equalized["truth_sha256"] or error > 1e-12):
                raise ValueError("capacity experiment changed the target baseline or held outcomes")
            if not all(np.isfinite(v).all() for r in (raw, equalized) for v in r["scores"].values()):
                raise ValueError("non-finite archived risk")
            counts["scored_queries"] += 1
            counts["scored_task_windows"] += len(raw["held"])
    repeats = []
    for i in (0, len(cases)//2, len(cases)-1):
        case = cases[i]
        fresh = base.select_case((case, cfg))
        if plain(fresh["rows"]) != evidence["records"][i]["rows"]:
            raise ValueError("A/B native physical menu and its rewards failed replay")
        refit = capacity.decision_case((case, equal, first["records"][i], evidence["records"][i]))
        if plain(refit["rows"]) != second["records"][i]["rows"]:
            raise ValueError("native B-block common-capacity choices failed replay")
        for cfg2, path, raw in ((cfg, first, measured), (equal, second, matched)):
            replayed = base.score_case((case, cfg2, path["records"][i]))
            if plain(replayed["rows"]) != raw["records"][i]["rows"]:
                raise ValueError("C-block native replay differs")
        repeats.append(dict(cluster=case["cluster"], task_windows=sum(len(r["held"]) for r in matched["records"][i]["rows"]
                                                                         if "scores" in r)))
    compare_or_write(capacity.DEST / "audit.json", dict(counts=counts, source_counts=coverage,
        B_pair_attempts=paired_shapes, matched_capacity_selection=chosen, exact_native_replays=repeats,
        max_tuned_h5_roundoff=max_baseline_roundoff))


def replay_pooled_angles():
    from scripts import v3_score_t02_pooled_angles as pooled

    config, (_, cohort, _) = pooled.registered()
    weights = pooled.native.read(pooled.FIT)["models"]
    models = {name: pooled.TokenDynamics(m["history"], *(np.asarray(m[k]) for k in ("mean", "scale", "coef", "noise")),
                                      config["ridge"]) for name, m in weights.items()}
    seal = pooled.native.read(pooled.SEAL)
    scored = pooled.native.read_gzip(pooled.SCORES)
    summary = pooled.native.read(pooled.SUMMARY)
    if (scored["forecast_sha256"] != pooled.digest(pooled.SEAL) or summary["score_sha256"] != pooled.digest(pooled.SCORES)
            or len(seal["records"]) != 111):
        raise ValueError("pooled angle lineage does not replay")
    for track in pooled.TRACKS:
        rows = [c for c in scored["records"] if c["track"] == track]
        mean = np.mean([[np.mean([r["scores"][arm] for r in c["rows"]]) for arm in pooled.ARMS] for c in rows], axis=0)
        np.testing.assert_array_equal(mean, [summary["tracks"][track]["scores"][arm] for arm in pooled.ARMS])
    replicas = pooled.native.read(pooled.MIXED)
    mixed_windows = Counter()
    for r in replicas["records"]:
        mixed_windows.update(r["windows"])
    if len(replicas["records"]) != 60 or set(mixed_windows.values()) != {3360}:
        raise ValueError("physical scalar replay did not cover both earlier layout arms")
    replay_ids = []
    with TemporaryDirectory(prefix="prism-t02-pooled-angle-replay-") as scratch:
        for track in pooled.TRACKS:
            i = next(i for i, a in enumerate(cohort) if a["track"] == track)
            frozen = seal["records"][i]
            root, pooled.RAW = pooled.RAW, Path(scratch)
            try:
                fresh = pooled.predict_case((cohort[i], config, models))
            finally:
                pooled.RAW = root
            if (plain(fresh["task_paths"]) != frozen["task_paths"] or fresh["origins"] != frozen["origins"]
                    or fresh["sha256"] != frozen["sha256"]):
                raise ValueError("scalar pooled forecasts diverged on native replay")
            replay_ids.append(dict(track=track, cluster=frozen["cluster"], case_path_hash=frozen["sha256"],
                                   task_windows=len(frozen["origins"]) * len(frozen["task_paths"])))
    compare_or_write(pooled.DEST / "audit.json", dict(replays=replay_ids, checked_score_clusters=len(seal["records"]),
        prior_mixed_scalar_windows=dict(mixed_windows), pooled_score_sha256=pooled.digest(pooled.SCORES)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-angles", action="store_true")
    if parser.parse_args().pooled_angles:
        replay_pooled_angles()
    else:
        replay()
