"""Executable regional C-alpha context for the registered T07 instability target."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from prism.v2.operators import Node, angle, atom, contact_fraction, distance, execute


@dataclass(frozen=True)
class PhysicalPair:
    role: str
    primary: tuple
    alternate: tuple
    node: Node
    replacement: Node


def candidate_pairs(reference, target):
    """Bind every candidate and same-operator comparator using static C-alpha geometry."""
    if reference.n_frames != 1 or not np.all(reference.atom_name == "CA") or len(target) < 3:
        raise ValueError("T07 bindings require one static C-alpha frame and a registered region")
    target = tuple(target)
    fixed = set(target)
    xyz = reference.xyz_nm[0]
    residues, chain = reference.residue_index, reference.chain_id
    if len(fixed) != len(target) or any(i < 0 or i >= len(xyz) for i in target):
        raise ValueError("T07 target must bind unique in-range atoms")
    groups = []
    for start in range(len(xyz) - 2):
        ids = tuple(range(start, start+3))
        if (len(set(chain[list(ids)])) == 1 and np.all(np.diff(residues[list(ids)]) == 1)
                and np.all(np.linalg.norm(np.diff(xyz[list(ids)], axis=0), axis=-1) < .5)):
            groups.append(ids)

    def site(indices):
        return atom(chain=str(chain[indices[0]]), resseq=[int(residues[i]) for i in indices], name="CA")

    def make(kind, members):
        points = tuple(site(g) for g in members)
        if kind == "distance":
            return distance(*points, quantize=-1)
        if kind == "angle":
            return angle(*points)
        return contact_fraction(*points, cutoff_nm=.8, softness_nm=.15)

    def nearest(left, right):
        return float(np.linalg.norm(xyz[list(left)][:, None] - xyz[list(right)][None, :], axis=-1).min())

    def far_sequence(left, right):
        return all(chain[a] != chain[b] or abs(int(residues[a])-int(residues[b])) >= 4 for a in left for b in right)

    def paired(role, kind, members, options):
        if not options:
            return None
        node = make(kind, members)
        value = float(execute(node, reference)[0])
        if not np.isfinite(value):
            return None
        choices = []
        for alt in options:
            replacement = make(kind, alt)
            alternative = float(execute(replacement, reference)[0])
            if np.isfinite(alternative):
                choices.append((round(abs(value-alternative), 10), alt, replacement))
        if choices:
            _, indices, other = min(choices, key=lambda x: x[:2])
            return PhysicalPair(role, members, indices, node, other)
        return None

    candidates = []
    free = [g for g in groups if fixed.isdisjoint(g)]
    width = len(target)
    triplet = ((target[0],), (target[width//2],), (target[-1],))
    alternate = []
    for start in range(len(xyz)-width+1):
        ids = tuple(range(start, start+width))
        if (fixed.isdisjoint(ids) and len(set(chain[list(ids)])) == 1
                and np.all(np.diff(residues[list(ids)]) == 1)
                and np.all(np.linalg.norm(np.diff(xyz[list(ids)], axis=0), axis=-1) < .5)):
            alternate.append(((ids[0],), (ids[width//2],), (ids[-1],)))
    candidates.append(paired("region_span", "distance", (triplet[0], triplet[-1]), [(a, c) for a, _, c in alternate]))
    candidates.append(paired("region_bend", "angle", triplet, alternate))

    nonlocal_groups = [g for g in free if far_sequence(target, g)]
    ranked = sorted(nonlocal_groups, key=lambda g: (round(nearest(target, g), 10), g))
    neighbors = []
    for g in ranked:
        if nearest(target, g) > 1.4 or len(neighbors) == 3:
            break
        if all(set(g).isdisjoint(k) for k in neighbors):
            neighbors.append(g)
    off_region = [g for g in ranked if all(set(g).isdisjoint(k) for k in neighbors)]
    for slot, g in enumerate(neighbors, 1):
        controls = [(target, other) for other in off_region]
        candidates.append(paired(f"packing_span_{slot}", "distance", (target, g), controls))
        candidates.append(paired(f"packing_contact_{slot}", "soft_contact", (target, g), controls))

    if len(neighbors) >= 2:
        outer = (neighbors[0], neighbors[1])
        # The candidate and its comparison carry similar spans without reusing either endpoint.
        supports = [(a, b) for a, b in combinations(off_region[:24], 2) if far_sequence(a, b)]
        candidates.append(paired("outside_span", "distance", outer, supports))
        candidates.append(paired("outside_contact", "soft_contact", outer, supports))
    return tuple(c for c in candidates if c is not None)


def layout_features(target, auxiliary, static, slots):
    """Expose the declared causal samples and static descriptors to a probe."""
    target, static = np.asarray(target, dtype=float), np.asarray(static, dtype=float)
    a, b = slots
    if (target.ndim != 2 or static.ndim != 2 or static.shape[0] != len(target) or not 0 < a <= target.shape[1]
            or not np.isfinite(target).all() or not np.isfinite(static).all() or b < 0):
        raise ValueError("invalid target histories, metadata or allocation")
    if not b:
        return np.column_stack((target[:, -a:], static))
    auxiliary = np.asarray(auxiliary, dtype=float)
    if auxiliary.shape != target.shape or b > auxiliary.shape[1] or not np.isfinite(auxiliary).all():
        raise ValueError("auxiliary history must use the same permitted native grid")
    return np.column_stack((target[:, -a:], auxiliary[:, -b:], static))
