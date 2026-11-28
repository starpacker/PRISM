"""Verify sealed R1 bindings and replay native measurements in JSON form."""

from collections import Counter, defaultdict
import json

import numpy as np

from scripts import v3_audit_auxiliary_opportunity as x


def json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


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
                    length = row["pair_risk"][int(np.argmin(row["pair_risk"]))] - row["base_risk"][2]
                    delta = np.mean(h["scores"]["BUNDLE"]) - np.mean(h["scores"]["H5"])
                    outcomes[family].append((selected["cluster"], (length, delta)))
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
    x.native.coverage._write(x.AUDIT, dict(checks=checks, raw_native_replay=replay, candidate_evaluations=candidates,
        distinct_cluster_origins={family: sum(map(len, indices.values())) for family, indices in distinct_origins.items()},
        bundle_relative_h5_selection_and_held=transfer))


if __name__ == "__main__":
    verify()
