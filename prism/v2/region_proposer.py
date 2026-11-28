"""Executable whole-chain candidates and task-conditioned first-action proposals."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from prism.v2.context_projector import ContextCandidate, GainRanker
from prism.v2.operators import MappingSpec, Variable, angle, atom, contact_fraction, distance, execute, torsion
from prism.v2.query_projector import _operand_supports

KINDS = ("distance", "torsion", "angle", "soft_contact")
TARGETS = ("distance", "torsion", "gyration")
PREDICTIONS = ("path", "first_passage", "circular_first_passage")


def candidate_bank(reference, *, limit=16):
    """Choose evenly spaced residue anchors and compile local and long-range programs."""
    if reference.n_frames != 1 or limit < 1:
        raise ValueError("candidate construction needs one static structure and a positive anchor limit")
    sites = {}
    for i, (chain, residue, name) in enumerate(zip(reference.chain_id, reference.residue_index,
                                                    reference.atom_name, strict=True)):
        key = (str(chain), int(residue))
        sites.setdefault(key, {}).setdefault(str(name), []).append(i)
    residues = [key for key, names in sites.items() if len(names.get("CA", ())) == 1]
    if len(residues) < 3:
        raise ValueError("candidate construction needs at least three unambiguous alpha carbons")
    positions = {key: i for i, key in enumerate(residues)}
    ca = np.array([reference.xyz_nm[0, sites[key]["CA"][0]] for key in residues])
    separation = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    programs = {}

    def point(key, name="CA"):
        return atom(chain=key[0], resseq=key[1], name=name)

    def add(kind, node):
        if node in programs:
            return
        indices = tuple(sorted({i for group in _operand_supports(node, reference) for i in group}))
        value = float(execute(node, reference)[0])
        if np.isfinite(value) and (node.op != "distance" or value > 0.):
            programs[node] = ContextCandidate(kind, indices, node, "whole_chain", value)

    scheduled = set(np.rint(np.linspace(0, len(residues) - 1, min(limit, len(residues)))).astype(int))
    for _, neighbors in groupby(residues, key=lambda key: key[0]):
        chain = list(neighbors)
        for j, key in enumerate(chain):
            pos = positions[key]
            if pos not in scheduled:
                continue
            other = [k for k, anchor in enumerate(residues) if anchor[0] != key[0] or abs(k - pos) >= 4]
            if other:
                pair = tuple(sorted((key, residues[min(other, key=lambda k: (separation[pos, k], k))])))
                add("packing_span", distance(*(point(v) for v in pair), quantize=-1))
                groups = []
                for endpoint in pair:
                    k = positions[endpoint]
                    nearby = [r[1] for r in residues[max(0, k-1):k+2] if r[0] == endpoint[0]]
                    groups.append(atom(chain=endpoint[0], resseq=nearby, name="CA"))
                add("packing_contact", contact_fraction(*groups, cutoff_nm=.8, softness_nm=.15))
            if 0 < j < len(chain) - 1:
                add("backbone_bend", angle(*(point(x) for x in chain[j-1:j+2])))
            if j > 0:
                atoms = ((chain[j-1], "C"), (key, "N"), (key, "CA"), (key, "C"))
                if all(len(sites[k].get(n, ())) == 1 for k, n in atoms):
                    add("backbone_phi", torsion(*(point(k, n) for k, n in atoms)))
    if not programs:
        raise ValueError("no legal physical candidates found")
    return tuple(programs.values())


def _motion(node, values, reference_value):
    if node.op == "torsion":
        delta = np.angle(np.exp(1j * (values - reference_value)))
    else:
        scale = max(abs(reference_value), .2)
        delta = (values - reference_value) / scale
    return [delta[-1], delta.mean(), delta.std(), np.mean(np.abs(np.diff(delta))) if len(delta) > 1 else 0.]


def query_features(task, reference, observed, candidates, *, values=None, static_only=False, task_blind=False):
    """Encode the existing TaskSpec and soft spatial anchor with legal data only."""
    if reference.n_frames != 1 or not 1 <= observed.n_frames <= task.protocol.history_frames:
        raise ValueError("invalid observed history for task-conditioned region selection")
    for name in ("residue_index", "atom_name", "chain_id", "mass", "element", "residue_name"):
        if not np.array_equal(getattr(reference, name), getattr(observed, name)):
            raise ValueError("observed history uses a different atom table")
    groups = tuple(_operand_supports(task.observable, reference))
    xyz = reference.xyz_nm[0]
    anchors = np.stack([xyz[list(g)].mean(axis=0) for g in groups])
    target_atoms = set().union(*map(set, groups))
    threshold = task.prediction.threshold
    if threshold is None:
        threshold = 0.
    tokens = np.array([*(task.observable.op == name for name in TARGETS),
                       *(task.prediction.type == name for name in PREDICTIONS),
                       task.prediction.direction == "above", task.prediction.direction == "below",
                       float(np.arcsinh(threshold)), task.prediction.horizon_ns / 5,
                       task.prediction.dwell_ns, task.protocol.stride_ns,
                       (task.condition.temperature_k or 300.) / 300.], dtype=float)
    if task_blind:
        tokens[:] = 0.

    if values is None and not static_only:
        values = [execute(c.node, observed) for c in candidates]
    if not static_only and (len(values) != len(candidates) or any(np.shape(z) != (observed.n_frames,) for z in values)):
        raise ValueError("candidate features require exactly the supplied observed samples")

    rows = []
    for index, c in enumerate(candidates):
        points = xyz[list(c.atoms)]
        center = points.mean(axis=0)
        distances = np.linalg.norm(anchors - center, axis=-1)
        region = np.array([len(set(c.atoms) & target_atoms) / len(c.atoms), distances.min(),
                           distances.max(), np.linalg.norm(points[:, None] - anchors[None], axis=-1).min()])
        if task_blind:
            region[:] = 0.
        dynamics = np.zeros(4) if static_only else _motion(c.node, np.asarray(values[index]), c.reference_value)
        geometry = [np.log1p(len(points)), np.mean(np.linalg.norm(points - center, axis=-1)),
                    np.linalg.norm(center - xyz.mean(axis=0)), np.arcsinh(c.reference_value)]
        kinds = np.array([c.node.op == name for name in KINDS], dtype=float)
        base = np.r_[geometry, region, dynamics]
        categorical = tokens[:8]
        rows.append(np.r_[base, tokens, kinds, np.outer(kinds, base).ravel(),
                          np.outer(categorical, np.r_[region, kinds, dynamics]).ravel()])
    features = np.asarray(rows, dtype=float)
    if not len(features) or not np.isfinite(features).all():
        raise ValueError("no finite region candidate features")
    return features


@dataclass(frozen=True)
class RegionProposer:
    ranker: GainRanker
    anchor_limit: int
    static_only: bool = False
    task_blind: bool = False

    @classmethod
    def from_state(cls, state):
        model = state["ranker"]
        ranker = GainRanker(*(np.asarray(model[k], dtype=float) for k in ("mean", "scale", "coef")),
                            float(model["intercept"]))
        return cls(ranker, state["anchor_limit"], state["static_only"], state["task_blind"])

    def propose(self, task, reference, observed):
        candidates = candidate_bank(reference, limit=self.anchor_limit)
        eligible = tuple(c for c in candidates if task.budget.allows(
            MappingSpec((Variable("z1", c.node),)), 0.))
        x = query_features(task, reference, observed, eligible, static_only=self.static_only,
                           task_blind=self.task_blind)
        gains = self.ranker.predict(x)
        i = int(gains.argmax())
        return MappingSpec((Variable("z1", eligible[i].node),),
                           provenance=dict(atom_indices=eligible[i].atoms, atoms=[
                               [str(reference.chain_id[k]), int(reference.residue_index[k]), str(reference.atom_name[k])]
                               for k in eligible[i].atoms], estimated_utility=float(gains[i]),
                               program_name=eligible[i].name))
