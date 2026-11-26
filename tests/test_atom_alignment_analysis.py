import csv
import gzip

import pytest

from scripts.analyze_atom_alignment import analyze, sign_flip


HEADER = ["fold", "protein", "cluster", "replica", "temp", "time", "task", "query",
          "seed", "method", "score", "target"]


def observation(protein, cluster, method, score, target, time=0, seed=1, task="0"):
    return ["unseen_protein", protein, cluster, "A", 300, time, task, "q",
            seed, method, score, target]


def scores(tmp_path, rows):
    path = tmp_path / "scores.csv.gz"
    with gzip.open(path, "wt") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(reversed(rows))
    return path


def test_weights_missingness_and_multiplicity(tmp_path):
    rows = []
    # Three proteins in two clusters. Extra windows and repeated seeds do not
    # increase a protein's or a case's weight in the final contrast.
    for protein, cluster, times, gain in [
            ("a", "c1", range(5), .1), ("b", "c1", [0], .3), ("d", "c2", [0], .4)]:
        for t in times:
            for seed in ([1, 2] if t == 0 else [1]):
                for method, val in [("aligned", .1), ("wide", .1 + gain),
                                    ("direct", .2 + gain)]:
                    if method != "direct" or (protein, t, seed) != ("a", 1, 1):
                        rows.append(observation(protein, cluster, method, val,
                                                int(protein == "d"), t, seed))
    summary = analyze(scores(tmp_path, rows))
    block = summary["folds"]["unseen_protein"]["0"]
    assert block["cases"] == 7
    assert block["seed_cases"] == 10
    assert block["clusters"] == 2
    assert block["strongest_baseline"] == "wide"
    assert block["methods"]["aligned"]["score"] == pytest.approx(.1)
    wide = block["comparisons"]["wide"]
    assert wide["gain"] == pytest.approx(.3)
    assert wide["gain_ci95"] == pytest.approx([.2, .4])
    assert wide["p_one_sided"] == .25
    assert wide["p_holm"] == 1
    assert summary["protocol"]["holm_family_size"] == 60
    assert block["comparisons"]["direct"]["status"] == "incomplete_pairs"
    assert block["comparisons"]["direct"]["paired_rows"] == 9
    assert block["comparisons"]["direct"]["p_one_sided"] is None
    assert block["comparisons"]["universal"]["status"] == "method_missing"
    assert summary["folds"]["unseen_protein"]["9"]["status"] == "no_rows"


def test_events_count_cases_once_and_abstain_for_constant_target(tmp_path):
    rows = [observation(p, p, m, s, 1, seed=seed, task="3") for p in ("a", "b")
            for seed in (1, 2) for m, s in [("aligned", .2), ("persistence", .8)]]
    block = analyze(scores(tmp_path, rows))["folds"]["unseen_protein"]["3"]
    assert block["events"] == 2
    assert block["seed_cases"] == 4
    assert block["event_clusters"] == 2
    assert block["comparisons"]["persistence"]["gain"] == pytest.approx(.6)
    assert block["comparisons"]["persistence"]["status"] == "constant_target"
    assert block["comparisons"]["persistence"]["p_holm"] is None


@pytest.mark.parametrize("invalid", ["duplicate", "target", "cluster"])
def test_inconsistent_records_are_rejected(tmp_path, invalid):
    first = observation("a", "c", "aligned", .1, 0)
    second = first.copy()
    if invalid == "target":
        second[8], second[-1] = 2, 1
    if invalid == "cluster":
        second[2] = "other"
    with pytest.raises(ValueError, match=invalid):
        analyze(scores(tmp_path, [first, second]))


def test_sign_flip_exact_for_negative_and_tied_effects():
    assert sign_flip([-1., -1., 0.], 3)[0] == 1
    assert sign_flip([1., 1., 0.], 3)[0] == .25


def test_nonfinite_and_single_cluster_are_descriptive_only(tmp_path):
    rows = [observation("a", "c", method, score, t, time=t)
            for t in (0, 1) for method, score in
            [("aligned", .1), ("swapped", "nan" if t else .1), ("observable", .3)]]
    block = analyze(scores(tmp_path, rows))["folds"]["unseen_protein"]["0"]
    assert block["methods"]["swapped"]["failed_rows"] == 1
    assert block["comparisons"]["swapped"]["status"] == "incomplete_pairs"
    comparison = block["comparisons"]["observable"]
    assert comparison["status"] == "insufficient_clusters"
    assert comparison["gain"] == pytest.approx(.2)
    assert comparison["gain_ci95"] is None
    assert comparison["p_holm"] is None


def test_constant_paired_gains_abstain_and_keep_absolute_scores(tmp_path):
    rows = [observation(str(t), str(t), method, score, t) for t in (0, 1)
            for method, score in [("aligned", .3), ("observable", .4)]]
    block = analyze(scores(tmp_path, rows))["folds"]["unseen_protein"]["0"]
    assert block["methods"]["observable"]["score"] == .4
    comparison = block["comparisons"]["observable"]
    assert comparison["status"] == "constant_cluster_gain"
    assert comparison["p_holm"] is None
