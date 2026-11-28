"""Propose executable physical context and learn its marginal forecast utility."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.linalg import solve

from prism.v2.operators import MappingSpec, Node, Variable, angle, atom, contact_fraction, distance, execute
from prism.v2.query_projector import QueryProjection, project_query


@dataclass(frozen=True)
class ContextCandidate:
    name: str
    atoms: tuple[int, ...]
    node: Node
    library: str = "base"
    reference_value: float | None = None


def candidate_indices(candidates, bank):
    libraries = {"base": {"base"}, "typed": {"base", "typed_extension"},
                 "size_matched_distance": {"base", "distance_extension"}}
    if bank not in libraries:
        raise ValueError(f"unknown context bank {bank!r}")
    return np.array([i for i, candidate in enumerate(candidates) if candidate.library in libraries[bank]], dtype=int)


def _residue_keys(reference, atoms):
    return {(str(reference.chain_id[i]), int(reference.residue_index[i])) for i in atoms}


def _anchor_cas(reference, bound):
    anchors = _residue_keys(reference, bound.atom_indices)
    ca = np.flatnonzero(reference.atom_name == "CA")
    selected = tuple(int(i) for i in ca if (str(reference.chain_id[i]), int(reference.residue_index[i])) in anchors)
    unique = len(_residue_keys(reference, selected))
    needs_all = bound.mapping.variables[0].node.op != "gyration"
    if len(selected) != unique or (needs_all and unique != len(anchors)):
        raise ValueError("every query residue must have one unambiguous alpha carbon")
    return selected


def _group_context(reference, bound, anchors, *, expanded):
    by_chain = {}
    for index in anchors:
        by_chain.setdefault(str(reference.chain_id[index]), []).append(index)
    blocks = [tuple(map(int, block)) for indices in by_chain.values()
              for block in np.array_split(indices, min(3, len(indices)))]
    if len(blocks) < 2:
        return ()
    groups = dict(first=blocks[0], last=blocks[-1])
    if len(blocks) > 2:
        groups = dict(first=blocks[0], middle=blocks[len(blocks) // 2], last=blocks[-1])

    def point(group):
        return atom(chain=str(reference.chain_id[group[0]]),
                    resseq=reference.residue_index[list(group)], name="CA")

    def representative(group):
        return (group[len(group) // 2],)

    target = bound.mapping.variables[0].node
    target_operands = {frozenset(group) for group in bound.operand_atom_indices} if target.op == "distance" else set()
    candidates = []
    available = set()

    def add_distance(name, a, b, library):
        endpoints = frozenset((frozenset(a), frozenset(b)))
        if endpoints in available or endpoints == target_operands:
            return False
        available.add(endpoints)
        candidates.append(ContextCandidate(name, tuple(sorted((*a, *b))), distance(point(a), point(b), quantize=-1), library))
        return True

    for (left, a), (right, b) in combinations(groups.items(), 2):
        if not expanded:
            a, b = representative(a), representative(b)
        add_distance(f"span_{left}_{right}", a, b, "base")
    if expanded:
        def matched(name, node, support):
            for a, b in combinations(groups.values(), 2):
                if add_distance(f"{name}_distance", representative(a), representative(b), "distance_extension"):
                    candidates.append(ContextCandidate(name, tuple(sorted(support)), node, "typed_extension"))
                    return

        if "middle" in groups:
            points = tuple(point(group) for group in groups.values())
            matched("group_bend", angle(*points), tuple(i for group in groups.values() for i in group))
        first, last = (tuple(group[i] for i in np.linspace(0, len(group) - 1, min(len(group), 4), dtype=int))
                       for group in (groups["first"], groups["last"]))
        matched("terminal_contact", contact_fraction(point(first), point(last), cutoff_nm=.8, softness_nm=.15), first + last)
        values = measure_context(reference, candidates)[0]
        candidates = [replace(candidate, reference_value=float(value))
                      for candidate, value in zip(candidates, values, strict=True)]
    return tuple(candidates)


def _sidechain_context(reference, bound, anchor, *, expanded):
    """Build local packing variables around an exactly resolved N–CA–CB–X torsion."""
    operands = bound.operand_atom_indices
    if len(operands) != 4 or any(len(group) != 1 for group in operands):
        return ()
    n, ca, cb, tip = (group[0] for group in operands)
    names, residues = reference.atom_name, reference.residue_index
    if (ca != anchor or tuple(names[[n, ca, cb]]) != ("N", "CA", "CB")
            or names[tip] not in {"CG", "CG1", "OG", "OG1", "SG"}):
        return ()

    chain = str(reference.chain_id[ca])
    site = int(residues[ca])
    chain_atoms = np.flatnonzero(reference.chain_id == chain)
    counts = Counter(zip(residues[chain_atoms], names[chain_atoms], strict=True))
    unique = {(int(residues[i]), str(names[i])): int(i) for i in chain_atoms
              if counts[residues[i], names[i]] == 1}
    if any(unique.get((site, str(names[i]))) != i for i in (n, ca, cb, tip)):
        return ()

    # Compare packing against other protein sites. Rank heavy side-chain atoms
    # in the static reference, taking one atom from each of two distinct sites.
    protein_sites = [r for r in dict.fromkeys(residues[chain_atoms]) if (int(r), "CA") in unique]
    ca_order = {r: j for j, r in enumerate(protein_sites)}
    coords = reference.xyz_nm[0]
    nearby = [i for (res, name), i in unique.items()
              if res in ca_order and abs(ca_order[res] - ca_order[site]) >= 2
              and name not in {"N", "CA", "C", "O", "OXT"} and reference.element[i] not in {"H", "D"}]
    nearest = {}
    for i in sorted(nearby, key=lambda i: (np.linalg.norm(coords[tip] - coords[i]), i)):
        nearest.setdefault(int(residues[i]), i)
        if len(nearest) == 2:
            break
    neighbors = list(nearest.values())

    def point(i):
        return atom(chain=chain, resseq=int(residues[i]), name=str(names[i]))

    candidates = []

    def add_distance(name, i, j, library="base"):
        candidates.append(ContextCandidate(name, tuple(sorted((i, j))),
                                           distance(point(i), point(j), quantize=-1), library))

    def matched_angle(name, i, j, k):
        add_distance(f"{name}_distance", i, k, "distance_extension")
        candidates.append(ContextCandidate(name, tuple(sorted((i, j, k))),
                                           angle(point(i), point(j), point(k)), "typed_extension"))

    if (site, "O") in unique:
        add_distance("chi_tip_carbonyl", tip, unique[site, "O"])
    if neighbors:
        add_distance("chi_tip_spatial", tip, neighbors[0])
        add_distance("chi_cb_spatial", cb, neighbors[0])
    if expanded:
        if neighbors:
            matched_angle("chi_packing_bend", ca, cb, neighbors[0])
        if (site, "C") in unique:
            matched_angle("chi_backbone_bend", n, ca, unique[site, "C"])
        if len(neighbors) == 2:
            other = neighbors[1]
            add_distance("chi_neighbor_contact_distance", tip, other, "distance_extension")
            candidates.append(ContextCandidate("chi_neighbor_contact", tuple(sorted((tip, other))),
                contact_fraction(point(tip), point(other), cutoff_nm=.8, softness_nm=.15), "typed_extension"))
        values = measure_context(reference, candidates)[0]
        candidates = [replace(c, reference_value=float(v)) for c, v in zip(candidates, values, strict=True)]
    return tuple(candidates)


def propose_context(reference, bound: QueryProjection, *, expanded=False):
    """Build a bounded library around a local or group-supported observable."""
    if reference.n_frames != 1:
        raise ValueError("candidate construction requires one static reference frame")
    anchors = _anchor_cas(reference, bound)
    if bound.mapping.variables[0].node.op == "torsion" and len(anchors) == 1:
        return _sidechain_context(reference, bound, anchors[0], expanded=expanded)
    if (bound.mapping.variables[0].node.op == "gyration" or len(anchors) != 2
            or reference.chain_id[anchors[0]] != reference.chain_id[anchors[1]]):
        return _group_context(reference, bound, anchors, expanded=expanded)
    left, right = anchors
    chain = str(reference.chain_id[left])
    ca = np.flatnonzero((reference.atom_name == "CA") & (reference.chain_id == chain)).tolist()
    if len(_residue_keys(reference, ca)) != len(ca):
        raise ValueError("ambiguous alpha-carbon topology")
    pos = {index: i for i, index in enumerate(ca)}
    coords = reference.xyz_nm[0]
    used = {tuple(sorted(anchors))}
    candidates = []

    def point(indices):
        resseq = [int(reference.residue_index[i]) for i in indices]
        return atom(chain=chain, resseq=resseq, name="CA")

    def insert(name, i, j, library="base"):
        pair = tuple(sorted((i, j)))
        if i == j or pair in used:
            return
        points = [point((a,)) for a in pair]
        candidates.append(ContextCandidate(name, pair, distance(*points, quantize=-1), library))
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
    if expanded:
        def segment(start, stop):
            if not 0 <= start < stop <= len(ca):
                return ()
            indices = tuple(ca[start:stop])
            return indices if np.all(np.diff(reference.residue_index[list(indices)]) == 1) else ()

        def add_matched(name, node, support, controls):
            unused = next((pair for pair in controls if tuple(sorted(pair)) not in used), None)
            if unused is None:
                return
            insert(f"{name}_distance", *unused, library="distance_extension")
            candidates.append(ContextCandidate(name, tuple(sorted(support)), node, "typed_extension"))

        for name, anchor in (("left_bend", left), ("right_bend", right)):
            support = segment(pos[anchor] - 1, pos[anchor] + 2)
            if support:
                points = [point((i,)) for i in support]
                pairs = sorted(combinations(support, 2), key=lambda pair: (-abs(pos[pair[0]] - pos[pair[1]]), pair))
                add_matched(name, angle(*points), support, pairs)
        flank_left = segment(pos[left] - 2, pos[left])
        flank_right = segment(pos[right] + 1, pos[right] + 3)
        if flank_left and flank_right:
            pairs = sorted(((i, j) for i in flank_left for j in flank_right),
                           key=lambda pair: (np.linalg.norm(coords[pair[0]] - coords[pair[1]]), pair))
            contact = contact_fraction(point(flank_left), point(flank_right), cutoff_nm=0.8, softness_nm=0.15)
            add_matched("flank_contact", contact, flank_left + flank_right, pairs)
        static_values = measure_context(reference, candidates)[0]
        candidates = [replace(candidate, reference_value=float(value))
                      for candidate, value in zip(candidates, static_values, strict=True)]
    return tuple(candidates)


def measure_context(structure, candidates):
    """Evaluate each candidate on the supplied frames in its physical units."""
    values = np.empty((structure.n_frames, len(candidates)))
    distance_columns = [i for i, candidate in enumerate(candidates) if candidate.node.op == "distance"]
    point_distances = {i for i in distance_columns if len(candidates[i].atoms) == 2 and candidates[i].node.args[2] < 0}
    if point_distances:
        columns = sorted(point_distances)
        pairs = np.asarray([candidates[i].atoms for i in columns], dtype=int)
        delta = structure.xyz_nm[:, pairs[:, 0]] - structure.xyz_nm[:, pairs[:, 1]]
        values[:, columns] = np.linalg.norm(delta, axis=-1)
    for i, candidate in enumerate(candidates):
        if i not in point_distances:
            values[:, i] = execute(candidate.node, structure)
    if not np.isfinite(values).all() or np.any(values[:, distance_columns] <= 0):
        raise ValueError("context geometry must be finite and distances positive")
    return values


def encode_context(values, candidates):
    """Map each operator into the real line, with optional static reference centering."""
    values = np.asarray(values, dtype=float)
    if candidates and values.shape[-1] != len(candidates):
        raise ValueError("context values do not match the candidate bank")
    if not candidates or all(candidate.reference_value is None for candidate in candidates):
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("context distances must be finite and positive")
        return np.log(values)

    def transform(x, candidate):
        if candidate.node.op == "distance":
            if np.any(x <= 0):
                raise ValueError("context distances must be positive")
            return np.log(x)
        bound = np.pi if candidate.node.op == "angle" else 1.0
        if candidate.node.op not in {"angle", "soft_contact"} or np.any((x < 0) | (x > bound)):
            raise ValueError("context values outside the operator's range")
        z = np.clip(x / bound, 1e-6, 1.0 - 1e-6)
        return np.log(z) - np.log1p(-z)

    if not np.isfinite(values).all() or any(c.reference_value is None for c in candidates):
        raise ValueError("typed context requires finite values and a fixed reference for every candidate")
    return np.stack([transform(values[..., i], c) - transform(np.asarray(c.reference_value), c)
                     for i, c in enumerate(candidates)], axis=-1)


def context_mapping(task, bound, candidate):
    """Append one named physical variable within the task's program budget."""
    if candidate is None:
        return bound.mapping
    mapping = MappingSpec(
        (*bound.mapping.variables, Variable("context", candidate.node)),
        schema=task.schema,
        provenance={"task_sha256": task.hash, "binding_sha256": bound.binding_hash,
                    "target_atoms": bound.atom_indices, "context_atoms": candidate.atoms,
                    "context_name": candidate.name, "context_operator": candidate.node.op,
                    "context_reference_value": candidate.reference_value},
    )
    span = task.protocol.observed_history_ns
    if "retained_frames" in bound.mapping.provenance:
        span = (bound.retained_frames - 1) * task.protocol.stride_ns
        mapping = replace(mapping, provenance=dict(mapping.provenance, observed_frames=bound.observed_frames,
                                                   retained_frames=bound.retained_frames))
    if not task.budget.allows(mapping, span):
        raise ValueError("context exceeds the task budget")
    return mapping


def _typed_topology(reference, anchors, candidates):
    residues = reference.residue_index
    xyz = reference.xyz_nm[0]
    features = []
    for candidate in candidates:
        support = np.asarray(candidate.atoms)
        gap = np.abs(residues[support, None] - residues[anchors]).min(axis=-1)
        geom_gap = np.linalg.norm(xyz[support, None] - xyz[anchors], axis=-1).min(axis=-1)
        diameter = np.linalg.norm(xyz[support, None] - xyz[support], axis=-1).max()
        features.append((np.log1p(gap.min()), np.log1p(gap.max()), (gap == 0).mean(),
                         np.log1p(np.ptp(residues[support])), geom_gap.min(), geom_gap.max(), diameter,
                         len(support), candidate.reference_value, candidate.node.op == "angle",
                         candidate.node.op == "soft_contact"))
    return np.asarray(features, dtype=float)


def context_features(task, reference, bound, candidates, target, context, *, semantic=False):
    """Candidate features from static geometry and exactly the allowed prefixes."""
    target, context = np.asarray(target, dtype=float), np.asarray(context, dtype=float)
    single = target.ndim == 2
    if single:
        target, context = target[None], context[None]
    history = task.protocol.history_frames
    if (target.ndim != 3 or target.shape[1:] != (history, 1)
            or context.shape != (len(target), history, len(candidates))):
        raise ValueError("selector requires exactly the task's observed history")
    if not np.isfinite(target).all():
        raise ValueError("selector history has invalid physical values")
    anchors = np.asarray(_anchor_cas(reference, bound))
    z = encode_context(context, candidates)
    is_torsion = task.observable.op == "torsion"
    direction = {"above": 1.0, "below": -1.0}.get(task.prediction.direction, 0.0)
    if candidates[0].reference_value is not None:
        topology = _typed_topology(reference, anchors, candidates)
    else:
        pairs = np.asarray([candidate.atoms for candidate in candidates])
        residues = reference.residue_index
        gap = np.abs(residues[pairs, None] - residues[anchors]).min(axis=-1)
        xyz = reference.xyz_nm[0]
        geom_gap = np.linalg.norm(xyz[pairs, None] - xyz[anchors], axis=-1).min(axis=-1)
        topology = np.column_stack((
            np.log1p(gap.min(axis=1)), np.log1p(gap.max(axis=1)), (gap == 0).sum(axis=1),
            np.log1p(np.abs(residues[pairs[:, 0]] - residues[pairs[:, 1]])),
            geom_gap.min(axis=1), geom_gap.max(axis=1),
            np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1),
        ))
    static = np.column_stack((topology, topology * is_torsion, topology * direction,
                             np.full(len(candidates), is_torsion), np.full(len(candidates), direction)))
    if semantic:
        is_gyration = task.observable.op == "gyration"
        descriptor = (is_gyration, task.prediction.horizon_ns, task.prediction.dwell_ns,
                      task.protocol.observed_history_ns, task.budget.max_dim, task.budget.max_program_nodes)
        static = np.column_stack((static, topology * is_gyration, np.tile(descriptor, (len(candidates), 1))))
    static = np.broadcast_to(static, (len(target), *static.shape))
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
    terms = (static, temporal, temporal * is_torsion, temporal * direction)
    full = np.concatenate((*terms, temporal * is_gyration) if semantic else terms, axis=-1)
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

    def project(self, task, reference, observed, *, allow_stop=True, bank=None, semantic=False, retained_frames=None):
        """Select using the legal observed history and return only the requested physical coordinate suffix."""
        fields = ("atom_name", "chain_id", "residue_index", "residue_name", "element", "mass")
        if any(not np.array_equal(getattr(reference, name), getattr(observed, name)) for name in fields):
            raise ValueError("reference and observation must share atom order and identities")
        bound = project_query(task, observed, retained_frames=retained_frames)
        if task.budget.max_dim == 1:
            return bound.mapping, bound.values
        pool = propose_context(reference, bound, expanded=bank is not None)
        if bank is not None:
            pool = tuple(pool[i] for i in candidate_indices(pool, bank))
        candidates = tuple(candidate for candidate in pool
                           if bound.mapping.n_nodes + candidate.node.n_nodes <= task.budget.max_program_nodes)
        if not candidates:
            return bound.mapping, bound.values
        context = measure_context(observed, candidates)
        target = bound.values
        if bound.retained_frames < observed.n_frames:
            earlier = replace(observed, xyz_nm=observed.xyz_nm[:-bound.retained_frames])
            target = np.concatenate((bound.mapping.project(earlier), target))
        static, full = context_features(task, reference, bound, candidates, target, context, semantic=semantic)
        features = static if static.shape[1] == len(self.coef) else full
        chosen = int(self.choose(features, allow_stop=allow_stop))
        if chosen < 0:
            return bound.mapping, bound.values
        values = np.column_stack((bound.values, context[-bound.retained_frames:, chosen]))
        if retained_frames is not None:
            values.flags.writeable = False
        return context_mapping(task, bound, candidates[chosen]), values
