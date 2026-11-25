from hashlib import sha256
from itertools import combinations

from Bio.Align import PairwiseAligner, substitution_matrices


def stable_rank(seed, key):
    return sha256(f"{seed}:{key}".encode()).hexdigest()


def groups(records, identity, coverage):
    """Connected components of common PDB IDs or qualifying local alignments."""
    records = sorted(records)
    parents = list(range(len(records)))
    aligner = PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                              open_gap_score=-11, extend_gap_score=-1)

    def root(i):
        while i != parents[i]:
            i = parents[i]
        return i

    for i, j in combinations(range(len(records)), 2):
        _, left_id, left = records[i]
        _, right_id, right = records[j]
        same_pdb = left_id[:4].lower() == right_id[:4].lower()
        homolog = left == right
        if not (same_pdb or homolog) and min(len(left), len(right)) / max(len(left), len(right)) >= coverage:
            try:
                alignment = aligner.align(left, right)[0]
            except IndexError:
                continue
            left_span, right_span = [int(row[-1] - row[0]) for row in alignment.coordinates]
            count = alignment.counts()
            homolog = (min(left_span / len(left), right_span / len(right)) >= coverage
                       and count.identities / alignment.length >= identity)
        if same_pdb or homolog:
            a, b = sorted((root(i), root(j)))
            parents[b] = a
    return {(dataset, system): f"{records[root(i)][0]}:{records[root(i)][1]}"
            for i, (dataset, system, _) in enumerate(records)}


def assign_splits(clusters, seed):
    ordered = sorted(set(clusters.values()), key=lambda group: stable_rank(seed, group))
    n = len(ordered)
    if n < 3:
        raise ValueError("three independent groups are required")
    n_holdout = max(1, round(.15 * n))
    assignment = {group: ("train" if i < n - 2 * n_holdout else
                          "validation" if i < n - n_holdout else "test")
                  for i, group in enumerate(ordered)}
    return {key: assignment[group] for key, group in clusters.items()}


def purged_ranges(n_frames, max_history, max_horizon):
    gap = max_history + max_horizon
    first = (n_frames - gap) * 3 // 4
    second = first + gap
    if min(first, n_frames - second) < gap:
        raise ValueError("trajectory too short for non-overlapping fit/select windows")
    return (0, first), (second, n_frames)
