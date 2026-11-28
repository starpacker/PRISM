"""Propose executable physical context and learn its marginal forecast utility."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from prism.v2.operators import MappingSpec, Node, Variable, atom, distance
from prism.v2.query_projector import QueryProjection, project_query


@dataclass(frozen=True)
class ContextCandidate:
    name: str
    atoms: tuple[int, int]
    node: Node


def _residue_keys(reference, atoms):
    return {(str(reference.chain_id[i]), int(reference.residue_index[i])) for i in atoms}


def _anchor_cas(reference, bound):
    anchors = _residue_keys(reference, bound.atom_indices)
    ca = np.flatnonzero(reference.atom_name == "CA")
    selected = tuple(int(i) for i in ca if (str(reference.chain_id[i]), int(reference.residue_index[i])) in anchors)
    if len(selected) != len(anchors) or len(_residue_keys(reference, selected)) != len(anchors):
        raise ValueError("every query residue must have one unambiguous alpha carbon")
    return selected


def propose_context(reference, bound: QueryProjection):
    """Build a bounded library around a two-residue query on one chain."""
    if reference.n_frames != 1:
        raise ValueError("candidate construction requires one static reference frame")
    anchors = _anchor_cas(reference, bound)
    if len(anchors) != 2 or reference.chain_id[anchors[0]] != reference.chain_id[anchors[1]]:
        raise ValueError("context library requires two query residues on the same chain")
    left, right = anchors
    chain = str(reference.chain_id[left])
    ca = np.flatnonzero((reference.atom_name == "CA") & (reference.chain_id == chain)).tolist()
    if len(_residue_keys(reference, ca)) != len(ca):
        raise ValueError("ambiguous alpha-carbon topology")
    pos = {index: i for i, index in enumerate(ca)}
    coords = reference.xyz_nm[0]
    used = {tuple(sorted(anchors))}
    candidates = []

    def insert(name, i, j):
        pair = tuple(sorted((i, j)))
        if i == j or pair in used:
            return
        points = [atom(chain=chain, resseq=int(reference.residue_index[a]), name="CA") for a in pair]
        candidates.append(ContextCandidate(name, pair, distance(*points, quantize=-1)))
        used.add(pair)

    for name, anchor in (("left", left), ("right", right)):
        for side, offset in (("backward", -2), ("forward", 2)):
            j = pos[anchor] + offset
            if 0 <= j < len(ca) and abs(reference.residue_index[ca[j]] - reference.residue_index[anchor]) == 2:
                insert(f"{name}_{side}", anchor, ca[j])
    for side, offset in (("backward", -2), ("forward", 2)):
        j = pos[right] + offset
        if 0 <= j < len(ca) and abs(reference.residue_index[ca[j]] - reference.residue_index[right]) == 2:
            insert(f"bridge_{side}", left, ca[j])
    spatial = [(i, j) for i in anchors for j in ca if abs(pos[i] - pos[j]) >= 4
               and tuple(sorted((i, j))) not in used]
    if spatial:
        i, j = min(spatial, key=lambda pair: (np.linalg.norm(coords[pair[0]] - coords[pair[1]]), pair))
        insert("spatial", i, j)
    # A deterministic distant reference with the same type and width as a local candidate.
    remote = [(i, j) for i, j in zip(ca, ca[4:]) if all(
        min(abs(pos[a] - pos[i]), abs(pos[a] - pos[j])) >= 3 for a in anchors)]
    if remote:
        i, j = max(remote, key=lambda pair: min(
            np.linalg.norm(coords[anchor] - coords[endpoint]) for anchor in anchors for endpoint in pair))
        insert("remote", i, j)
    if not candidates:
        raise ValueError("query has no physical context candidates")
    return tuple(candidates)


def measure_context(structure, candidates):
    """Measure the nominated distances on the supplied frames in nanometres."""
    pairs = np.asarray([candidate.atoms for candidate in candidates], dtype=int)
    delta = structure.xyz_nm[:, pairs[:, 0]] - structure.xyz_nm[:, pairs[:, 1]]
    values = np.linalg.norm(delta, axis=-1)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("context distances must be finite and positive")
    return values


def context_mapping(task, bound, candidate):
    """Append one named physical variable within the task's program budget."""
    if candidate is None:
        return bound.mapping
    mapping = MappingSpec(
        (*bound.mapping.variables, Variable("context", candidate.node)),
        schema=task.schema,
        provenance={"task_sha256": task.hash, "binding_sha256": bound.binding_hash,
                    "target_atoms": bound.atom_indices, "context_atoms": candidate.atoms},
    )
    if not task.budget.allows(mapping, task.protocol.observed_history_ns):
        raise ValueError("context exceeds the task budget")
    return mapping


def context_features(task, reference, bound, candidates, target, context):
    """Candidate features from static geometry and exactly the allowed prefixes."""
    target, context = np.asarray(target, dtype=float), np.asarray(context, dtype=float)
    single = target.ndim == 2
    if single:
        target, context = target[None], context[None]
    history = task.protocol.history_frames
    if (target.ndim != 3 or target.shape[1:] != (history, 1)
            or context.shape != (len(target), history, len(candidates))):
        raise ValueError("selector requires exactly the task's observed history")
    if not np.isfinite(target).all() or not np.isfinite(context).all() or np.any(context <= 0):
        raise ValueError("selector history has invalid physical values")
    anchors = _anchor_cas(reference, bound)
    pairs = np.asarray([candidate.atoms for candidate in candidates])
    residues = reference.residue_index
    gap = np.abs(residues[pairs, None] - residues[np.asarray(anchors)]).min(axis=-1)
    xyz = reference.xyz_nm[0]
    geom_gap = np.linalg.norm(xyz[pairs, None] - xyz[np.asarray(anchors)], axis=-1).min(axis=-1)
    is_torsion = task.observable.op == "torsion"
    direction = {"above": 1.0, "below": -1.0}.get(task.prediction.direction, 0.0)
    topology = np.column_stack((
        np.log1p(gap.min(axis=1)), np.log1p(gap.max(axis=1)), (gap == 0).sum(axis=1),
        np.log1p(np.abs(residues[pairs[:, 0]] - residues[pairs[:, 1]])),
        geom_gap.min(axis=1), geom_gap.max(axis=1),
        np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1),
    ))
    static = np.column_stack((topology, topology * is_torsion, topology * direction,
                             np.full(len(pairs), is_torsion), np.full(len(pairs), direction)))
    static = np.broadcast_to(static, (len(target), *static.shape))
    z = np.log(context)
    q = np.concatenate((np.sin(target), np.cos(target)), axis=2) if is_torsion else target
    centered_z = z - z.mean(axis=1, keepdims=True)
    centered_q = q - q.mean(axis=1, keepdims=True)
    cov = np.einsum("bhi,bhj->bij", centered_z, centered_q)
    norm = np.linalg.norm(centered_z, axis=1)[..., None] * np.linalg.norm(centered_q, axis=1)[:, None, :]
    corr = np.divide(cov, norm, where=norm > 1e-12, out=np.zeros_like(cov))
    margin = np.zeros(len(target)) if not direction else (target[:, -1, 0] - task.prediction.threshold) * direction
    trend = np.linalg.norm(q[:, -1] - q[:, 0], axis=1)
    temporal = np.stack((
        z[:, -1], z.mean(axis=1), z.std(axis=1), z[:, -1] - z[:, 0],
        np.max(np.abs(corr), axis=2),
        np.broadcast_to(margin[:, None], z[:, -1].shape),
        np.broadcast_to(trend[:, None], z[:, -1].shape),
    ), axis=-1)
    full = np.concatenate((static, temporal, temporal * is_torsion, temporal * direction), axis=-1)
    return (static[0], full[0]) if single else (static, full)


@dataclass(frozen=True)
class GainRanker:
    """Weighted ridge predictor of held-out marginal gain, relative to STOP."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, features, gain, weights, *, ridge):
        features, gain, weights = (np.asarray(x, dtype=float) for x in (features, gain, weights))
        if features.ndim != 2 or not len(features) or gain.shape != (len(features),) or weights.shape != gain.shape:
            raise ValueError("ranker requires aligned rows, gains and weights")
        if not all(np.isfinite(x).all() for x in (features, gain, weights)) or np.any(weights <= 0) or ridge <= 0:
            raise ValueError("ranker requires finite training data and positive weights and ridge")
        weights = weights / weights.sum()
        mean = weights @ features
        centered = features - mean
        scale = np.sqrt(weights @ centered**2)
        scale[scale < 1e-12] = 1.0
        x = centered / scale
        wx = x * weights[:, None]
        intercept = float(weights @ gain)
        coef = solve(wx.T @ x + ridge * np.eye(x.shape[1]), wx.T @ (gain - intercept), assume_a="pos")
        return cls(mean, scale, coef, intercept)

    def predict(self, features):
        features = np.asarray(features, dtype=float)
        if features.ndim < 2 or features.shape[-1] != len(self.coef) or not np.isfinite(features).all():
            raise ValueError("candidate feature dimensions or values do not match the ranker")
        return ((features - self.mean) / self.scale) @ self.coef + self.intercept

    def choose(self, features, *, allow_stop):
        gains = self.predict(features)
        best = gains.argmax(axis=-1)
        if allow_stop:
            best = np.where(gains.max(axis=-1) > 0, best, -1)
        return best

    def project(self, task, reference, observed, *, allow_stop=True):
        """Execute the learned selector using a static reference and observed frames only."""
        fields = ("atom_name", "chain_id", "residue_index", "residue_name", "element", "mass")
        if any(not np.array_equal(getattr(reference, name), getattr(observed, name)) for name in fields):
            raise ValueError("reference and observation must share atom order and identities")
        bound = project_query(task, observed)
        if task.budget.max_dim == 1:
            return bound.mapping, bound.values
        candidates = tuple(candidate for candidate in propose_context(reference, bound)
                           if bound.mapping.n_nodes + candidate.node.n_nodes <= task.budget.max_program_nodes)
        if not candidates:
            return bound.mapping, bound.values
        context = measure_context(observed, candidates)
        static, full = context_features(task, reference, bound, candidates, bound.values, context)
        features = static if static.shape[1] == len(self.coef) else full
        chosen = int(self.choose(features, allow_stop=allow_stop))
        if chosen < 0:
            return bound.mapping, bound.values
        return context_mapping(task, bound, candidates[chosen]), np.column_stack((bound.values, context[:, chosen]))
