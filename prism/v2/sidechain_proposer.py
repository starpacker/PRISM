"""Whole-chain side-chain programs and training on paired geometric tasks."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from mdtraj.geometry.dihedral import CHI1_ATOMS

from prism.v2.context_projector import ContextCandidate, GainRanker
from prism.v2.operators import MappingSpec, Variable, atom, contact_fraction, execute, torsion
from prism.v2.query_projector import _operand_supports
from prism.v2.region_proposer import candidate_bank, query_features

SIDECHAIN = ("sidechain_chi1", "sidechain_packing")
BACKBONE_NAMES = frozenset(("N", "CA", "C", "O", "OXT", "OT1", "OT2"))


def expanded_bank(reference, *, limit=16):
    """Add every complete named chi1 and sparse nonlocal side-chain contacts."""
    base = candidate_bank(reference, limit=limit)
    sites = {}
    for index, (chain, residue, name) in enumerate(zip(reference.chain_id, reference.residue_index,
                                                       reference.atom_name, strict=True)):
        sites.setdefault((str(chain), int(residue)), {}).setdefault(str(name), []).append(index)
    programs = {candidate.node: candidate for candidate in base}
    xyz = reference.xyz_nm[0]

    def point(key, names):
        return atom(chain=key[0], resseq=key[1], name=names)

    def add(name, node):
        if node in programs:
            return
        supports = tuple(sorted({i for group in _operand_supports(node, reference) for i in group}))
        measured = float(execute(node, reference)[0])
        if np.isfinite(measured):
            programs[node] = ContextCandidate(name, supports, node, "sidechain", measured)

    groups = {}
    for key, names in sites.items():
        for quartet in CHI1_ATOMS:
            if all(len(names.get(name, ())) == 1 for name in quartet):
                indices = [names[name][0] for name in quartet]
                a, b, c = np.diff(xyz[indices], axis=0)
                if min(np.linalg.norm(np.cross(a, b)), np.linalg.norm(np.cross(b, c))) > 1e-10:
                    add("sidechain_chi1", torsion(*(point(key, name) for name in quartet)))
                break
        heavy = tuple(sorted(name for name, indices in names.items()
                             if name not in BACKBONE_NAMES and len(indices) == 1
                             and reference.element[indices[0]] not in ("H", "D")))
        if heavy and len(names.get("CA", ())) == 1:
            groups[key] = heavy, xyz[[names[name][0] for name in heavy]].mean(axis=0)
    keys = tuple(groups)
    order = {key: i for i, key in enumerate(sites)}
    for i in np.rint(np.linspace(0, len(keys) - 1, min(limit, len(keys)))).astype(int):
        key = keys[i]
        neighbors = [other for other in keys if other[0] != key[0] or abs(order[other] - order[key]) >= 4]
        if neighbors:
            nearest = min(neighbors, key=lambda k: (round(float(np.linalg.norm(
                          groups[k][1] - groups[key][1])), 12), order[k]))
            pair = sorted((key, nearest), key=order.__getitem__)
            add("sidechain_packing", contact_fraction(*(point(k, groups[k][0]) for k in pair),
                                                       cutoff_nm=.45, softness_nm=.08))
    return tuple(programs.values())


def feature_rows(task, reference, observed, candidates, *, values=None):
    """Add physical candidate-type flags and mark direct observable equivalence."""
    original = query_features(task, reference, observed, candidates, values=values)
    target = tuple(_operand_supports(task.observable, reference))
    extra = []
    for candidate in candidates:
        direct = False
        if candidate.node.op == task.observable.op:
            support = tuple(_operand_supports(candidate.node, reference))
            if candidate.node.op == "distance":
                direct = frozenset(support) == frozenset(target) and candidate.node.args[2:] == task.observable.args[2:]
            elif candidate.node.op == "torsion":
                direct = support in (target, target[::-1])
        extra.append([*(candidate.name == name for name in SIDECHAIN), direct])
    return np.column_stack((original, extra))


def fit_region_ranker(entries, matched, *, match_weight, ridge=.02):
    """Fit shared coefficients on in-query utility and same-candidate task contrasts."""
    x = np.concatenate([row for row, _, _ in entries])
    base_weights = np.concatenate([np.full(len(row), w / len(row)) for row, _, w in entries])
    base_weights /= base_weights.sum()
    mean = base_weights @ x
    scale = np.sqrt(base_weights @ (x - mean)**2)
    scale[scale < 1e-12] = 1.
    width = len(mean)

    def moments(data):
        weight_sum = sum(weight for _, _, weight in data)
        gram, rhs = np.zeros((width, width)), np.zeros(width)
        for values, gain, weight in data:
            centered = (values - values.mean(axis=0)) / scale
            coef = weight / (len(centered) * weight_sum)
            gram += coef * (centered.T @ centered)
            rhs += coef * (centered.T @ (gain - gain.mean()))
        return gram, rhs

    gram, rhs = moments(entries)
    if match_weight and matched:
        paired_gram, paired_rhs = moments(matched)
        gram = (1 - match_weight) * gram + match_weight * paired_gram
        rhs = (1 - match_weight) * rhs + match_weight * paired_rhs
    return GainRanker(mean, scale, solve(gram + ridge * np.eye(width), rhs, assume_a="pos"), 0.)


@dataclass(frozen=True)
class SidechainRegionProposer:
    ranker: GainRanker
    anchor_limit: int

    @classmethod
    def from_state(cls, state):
        model = state["ranker"]
        return cls(GainRanker(*(np.asarray(model[key], dtype=float) for key in ("mean", "scale", "coef")),
                              float(model["intercept"])), int(state["anchor_limit"]))

    def propose(self, task, reference, observed, *, indirect_only=False):
        candidates = tuple(c for c in expanded_bank(reference, limit=self.anchor_limit)
                           if task.budget.allows(MappingSpec((Variable("z1", c.node),)), 0.))
        rows = feature_rows(task, reference, observed, candidates)
        scores = self.ranker.predict(rows)
        feasible = np.flatnonzero(rows[:, -1] == 0) if indirect_only else np.arange(len(rows))
        if not len(feasible):
            raise ValueError("no indirect physical candidate meets the task budget")
        index = int(feasible[scores[feasible].argmax()])
        winner = candidates[index]
        return MappingSpec((Variable("z1", winner.node),), provenance=dict(
            atom_indices=winner.atoms, atoms=[
                [str(reference.chain_id[k]), int(reference.residue_index[k]), str(reference.atom_name[k])]
                for k in winner.atoms], program_name=winner.name, direct_observable=bool(rows[index, -1]),
            estimated_utility=float(scores[index])))
