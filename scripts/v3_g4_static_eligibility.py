"""Count MDCATH-G4 eligible secondary-structure segment pairs from static references only."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts import v3_mdcath_t16_expansion as expansion

REGISTRY = Path("results/v3/task_admission_v1/family_registry_v1.json")
OUT = Path("results/v3/task_admission_v1/g4_static_eligibility.json")
MIN_RESIDUES, MIN_EDGES = 4, 8


def residue(address):
    """(chain key, residue number). Insertion-coded numbers have no integer index and raise ValueError."""
    model, chain, number = address.split(":")
    return f"{model}:{chain}", int(number)


def segments(regular):
    """Maximal runs of consecutive residues with one regular class, at least MIN_RESIDUES long."""
    items = sorted((*residue(a), c) for a, c in regular)
    runs, current = [], [items[0]]
    for item in items[1:]:
        if item[0] == current[-1][0] and item[1] == current[-1][1] + 1 and item[2] == current[-1][2]:
            current.append(item)
        else:
            runs.append(current)
            current = [item]
    runs.append(current)
    return [(r[0][0], r[0][1], r[-1][1]) for r in runs if len(r) >= MIN_RESIDUES]


def eligible_pairs(reference):
    segs = segments(reference["reference_regular"])
    where = {}
    for k, (chain, a, b) in enumerate(segs):
        for r in range(a, b + 1):
            where[(chain, r)] = k
    counts = Counter()
    for left, right in reference["native_edge_addresses"]:
        i, j = where.get(residue(left)), where.get(residue(right))
        if i is not None and j is not None and i != j:
            counts[tuple(sorted((i, j)))] += 1
    return len(segs), sorted(n for n in counts.values() if n >= MIN_EDGES)


def main():
    registry = json.loads(REGISTRY.read_bytes())
    if "No counts" not in registry["status"] or (MIN_RESIDUES, MIN_EDGES) != (4, 8):
        raise ValueError("registered G4 rules changed")
    doc = expansion.io.READZ(expansion.TRAIN)
    per_track = {"fit": {}, "calibration": {}}
    for protein in doc["rows"]:
        tracks = {t["track"] for t in protein["trajectories"] if t["failure"] is None}
        try:
            segs, pairs = eligible_pairs(protein["reference"])
        except ValueError:
            for track in tracks:
                per_track[track][protein["identity"]] = dict(excluded="insertion-coded residue address")
            continue
        for track in tracks:
            per_track[track][protein["identity"]] = dict(segments=segs, eligible_pairs=len(pairs), edges=pairs)
    summary = {}
    for track, groups in per_track.items():
        n = np.array([g["eligible_pairs"] for g in groups.values() if "excluded" not in g])
        summary[track] = dict(groups=len(groups), excluded=sum("excluded" in g for g in groups.values()), groups_with_pair=int((n > 0).sum()), total_pairs=int(n.sum()),
                              median_pairs_given_eligible=float(np.median(n[n > 0])) if (n > 0).any() else None)
    OUT.write_text(json.dumps(dict(rules=dict(min_residues=MIN_RESIDUES, min_edges=MIN_EDGES), summary=summary,
                                   groups=per_track), indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
