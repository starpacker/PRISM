"""Verify the ATLAS replay controls and aggregation."""

import pytest

from scripts.v3_atlas_alignment import balanced_weights, counterfactual_indices


def test_balancing_counts_clusters_once_within_each_family():
    labels = [("a", "A"), ("a", "A"), ("b", "A"), ("b", "B")]
    assert balanced_weights(labels).tolist() == pytest.approx([.125, .125, .25, .5])


def test_region_swap_changes_only_the_observable_with_same_family_and_semantics():
    scopes = [
        ("A", "below", 1.0, "attn"),
        ("A", "above", 1.0, "attn"),
        ("A", "below", 1.0, "alternative"),
        ("B", "below", 1.0, "unrelated"),
    ]
    encodings = tuple((row[0], row[1:3], row[3]) for row in scopes)
    assert counterfactual_indices(encodings, 0) == (3, 2)
    assert counterfactual_indices(encodings, 1) == (3, None)
