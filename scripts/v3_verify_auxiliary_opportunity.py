"""Verify sealed R1 bindings and replay native measurements in JSON form."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import v3_audit_auxiliary_opportunity as x


def json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def compare_or_write(path, result):
    if path.exists():
        if x.native.read(path) != json_value(result):
            raise ValueError(f"verification result differs from {path}")
    else:
        x.native.coverage._write(path, result)


def verify():
    cfg, cases = x.registered()
    chosen = x.native.read_gzip(x.DECISIONS)
    scored = x.native.read_gzip(x.SCORES)
    previous = x.native.read_gzip(x.PREVIOUS / x.SCORES.name)
    archive = x.native.read(x.SUMMARY)
    if (archive["families"] != x.summarize(cfg, scored["records"])
            or x.native.file_hash(x.SCORES) != archive["scores_sha256"]
            or x.native.file_hash(x.DECISIONS) != scored["decisions_sha256"]
            or x.git("hash-object", str(x.DECISIONS)) != archive["decisions_git_blob"]):
        raise ValueError("archival seal or reported aggregates changed")
    checks, candidates = Counter(), defaultdict(Counter)
    distinct_origins = defaultdict(lambda: defaultdict(set))
    outcomes = defaultdict(list)
    for case, selected, held, old in zip(cases, chosen["records"], scored["records"], previous["records"], strict=True):
        if len({entry["cluster"] for entry in (case, selected, held, old)}) != 1:
            raise ValueError("mismatched canonical clusters")
        for row, h, prior in zip(selected["rows"], held["rows"], old["rows"], strict=True):
            family = row["family"]
            if (family, row["task_hash"]) != (h["family"], h["task_hash"]):
                raise ValueError("changed task fingerprint")
            if family != "T03":
                if h != prior:
                    raise ValueError("T03 layout override changed another family's score")
                checks["other_family_query_exact_parity"] += 1
            if row["status"] != "selected":
                continue
            arms = row["layouts"]
            candidates[family].update(single=len(row["candidates"]), joint=len(row["pair_candidates"]))
            for name, layout in arms.items():
                if sum(length for _, length in layout) * 8 != cfg["storage"].get(name, 40):
                    raise ValueError("physical storage changed")
                if len({i for i, _ in layout}) != len(layout) or any(i - 1 not in row["candidates"] for i, _ in layout if i):
                    raise ValueError("inadmissible or duplicate auxiliary")
                checks["hard_layouts"] += 1
            for arm in ("ADD4", "ADD5"):
                best = row["candidates"][int(np.argmin(row[f"{arm}_risk"]))]
                if arms[arm][1][0] - 1 != best:
                    raise ValueError("single search used an inconsistent validation score")
            if "BUNDLE" in arms:
                i = int(np.argmin(row["pair_risk"]))
                if row["pair_candidates"][i] != [j-1 for j, _ in arms["BUNDLE"][1:]]:
                    raise ValueError("BUNDLE used an inconsistent validation score")
            if "REPLACE" in arms:
                support = lambda arm: [selected["bank"][i-1] for i, _ in arms[arm][1:]]
                original, replacement = support("BUNDLE"), support("REPLACE")
                if sorted(x["op"] for x in original) != sorted(x["op"] for x in replacement):
                    raise ValueError("replacement changes operator")
            if "scores" in h:
                if set(arms) != set(h["scores"]) or any(len(r) != len(h["held"]) or not np.isfinite(r).all()
                                                      for r in h["scores"].values()):
                    raise ValueError("unpaired or nonfinite held score")
                checks["scored_queries"] += 1
                checks["scored_window_arm_pairs"] += len(h["held"]) * len(h["scores"])
                distinct_origins[family][selected["cluster"]].update(h["held"])
                if "BUNDLE" in h["scores"]:
                    validation_delta = row["pair_risk"][int(np.argmin(row["pair_risk"]))] - row["base_risk"][2]
                    delta = np.mean(h["scores"]["BUNDLE"]) - np.mean(h["scores"]["H5"])
                    outcomes[family].append((selected["cluster"], (validation_delta, delta)))
    if chosen["finite_by_fold"] != x.rules_by_fold(chosen["records"], cfg["folds"]):
        raise ValueError("cross-fitted ROIs did not replay")

    replay = []
    for i in (0, len(cases) // 2, len(cases) - 1):
        frozen, expected = chosen["records"][i], scored["records"][i]
        fresh = json_value(x.select_case((cases[i], cfg)))
        for new, old in zip(fresh["rows"], frozen["rows"], strict=True):
            if new["status"] == "selected":
                new["finite_rule"] = old["finite_rule"]
                new["finite_fallback"] = old["finite_fallback"]
                new["layouts"]["FINITE"] = old["layouts"]["FINITE"]
            if new != old:
                raise ValueError("raw A/B selection does not replay")
        if fresh["bank"] != frozen["bank"] or x.score_case((cases[i], cfg, fresh))["rows"] != expected["rows"]:
            raise ValueError("native support or held score does not replay")
        replay.append(dict(cluster=frozen["cluster"], queries=len(frozen["rows"]),
                           windows=sum(len(q["held"]) for q in expected["rows"] if "scores" in q)))

    transfer = {}
    for family, rows in outcomes.items():
        cluster_values = x.equal_clusters(rows)
        middle, late = cluster_values.T
        leave_one = (late.sum() - late) / (len(late) - 1)
        transfer[family] = dict(selection_delta=float(middle.mean()), held_delta=float(late.mean()),
                                cluster_median_delta=float(np.median(late)), clusters_positive=int(np.sum(late < 0)),
                                leave_one_cluster_delta_span=[float(leave_one.min()), float(leave_one.max())])
    compare_or_write(x.AUDIT, dict(checks=checks, raw_native_replay=replay, candidate_evaluations=candidates,
        distinct_cluster_origins={family: sum(map(len, indices.values())) for family, indices in distinct_origins.items()},
        bundle_relative_h5_selection_and_held=transfer))


def verify_rollout():
    from scripts import v3_replay_t02_bundle as replay

    cfg, cases = replay.registered()
    seal = x.native.read(replay.SEAL)
    raw_scores = x.native.read_gzip(replay.SCORES)
    summary = x.native.read(replay.SUMMARY)
    if (raw_scores["seal_sha256"] != x.native.file_hash(replay.SEAL)
            or summary["score_sha256"] != x.native.file_hash(replay.SCORES)):
        raise ValueError("rollout records do not match their seal")
    chosen = replay.choices()
    fits = {row["cluster"]: row["weights"] for row in x.native.read_gzip(replay.FIT)["records"]}
    shared = [replay.load_model(p) for p in replay.WEIGHTS]
    native = x.native.read_gzip(replay.ARCHIVE)
    reference = {(record["identity"]["system"], record["identity"]["replica"]):
                 {q["query"]: q["trace_rad"] for q in record["queries"]} for record in native["traces"]}
    cohort = {(c["cluster"], c["track"]): c for track in replay.TRACKS for c in cases[track]}
    measurements = {(r["cluster"], r["track"]): r for r in raw_scores["records"]}
    if set(cohort) != set(measurements):
        raise ValueError("registered R2/R3 cases do not match scores")
    checked, physical_replays, metric_errors = 0, [], []
    for record in seal["records"]:
        file = Path(record["path_file"])
        if x.native.file_hash(file) != record["file_sha256"]:
            raise ValueError("a sealed target path file changed")
        checked += 1
    with TemporaryDirectory(prefix="prism-t02-rollout-replay-") as scratch:
        for track in replay.TRACKS:
            frozen = next(r for r in seal["records"] if r["track"] == track)
            key = frozen["cluster"], track
            original_paths = Path(frozen["path_file"])
            raw_root, replay.RAW = replay.RAW, Path(scratch)
            try:
                regenerated = replay.forecast_case((cohort[key], cfg, chosen[key[0]], fits[key[0]], shared))
            finally:
                replay.RAW = raw_root
            if (json_value(regenerated["layouts"]) != frozen["layouts"] or regenerated["origins"] != frozen["origins"]):
                raise ValueError("raw prefixes did not reproduce full physical path hashes")
            with np.load(original_paths, allow_pickle=False) as saved, np.load(regenerated["path_file"], allow_pickle=False) as fresh:
                if set(saved.files) != set(fresh.files):
                    raise ValueError("mismatched forecast arm keys")
                for field in saved.files:
                    np.testing.assert_array_equal(saved[field], fresh[field])
                    task, arm, method = field.split("/")
                    row = next(r for r in measurements[key]["scores"] if r["task"] == task and r["arm"] == arm)
                    horizon = cfg["forecast_frames"]
                    origin = frozen["origins"][0]
                    truth = reference[frozen["system"], frozen["replica"]][task][origin+1:origin+1+horizon]
                    for seed in range(len(cfg["seeds"])):
                        error = abs(row[method][seed][0] - x.native.coverage.circular_energy(saved[field][seed, 0], truth))
                        metric_errors.append(error)
                        if error > 1e-12:
                            raise ValueError("score differs from published native circular energy")
            physical_replays.append(dict(track=track, cluster=key[0], origins=len(frozen["origins"]),
                                         task_windows=4*len(frozen["origins"]), arms=len(frozen["layouts"])))
    compare_or_write(replay.DEST / "audit.json", dict(sha_checked_raw_path_files=checked,
        physical_replays=physical_replays, native_scores_checked=len(metric_errors),
        max_native_score_difference=max(metric_errors)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", action="store_true", help="verify the independent T02 replica crossover")
    if parser.parse_args().rollout:
        verify_rollout()
    else:
        verify()
