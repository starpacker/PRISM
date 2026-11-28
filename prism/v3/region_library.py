"""Task-anchored backbone and tertiary-contact programs in the existing physical DSL."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from prism.v2.context_projector import ContextCandidate, candidate_indices, propose_context
from prism.v2.operators import Node, angle, atom, contact_fraction, distance, execute, torsion
from prism.v2.query_projector import _operand_supports, project_query


def physical_key(node, reference):
    """Identify equivalent bindings so a reformulation cannot add a coordinate."""
    groups = tuple(tuple(sorted(g)) for g in _operand_supports(node, reference))
    op = node.op
    if op in ("distance", "soft_contact") and all(len(g) == 1 for g in groups):
        # A two-atom soft contact is a monotone transform of the same distance.
        return "point_distance", min(groups, groups[::-1])
    operators = tuple(arg.op for arg in node.args if isinstance(arg, Node))
    points = tuple(zip(groups, operators))
    if op in ("angle", "distance", "torsion", "soft_contact"):
        points = min(points, points[::-1])
    params = tuple(arg for arg in node.args if not isinstance(arg, Node)) if op in ("soft_contact", "gyration") else ()
    return op, points, params


class RegionLibrary:
    def __init__(self, reference):
        if reference.n_frames != 1:
            raise ValueError("region library requires one static reference frame")
        self.reference = reference
        self.xyz = reference.xyz_nm[0]
        atoms = defaultdict(list)
        for i, (chain, residue, name) in enumerate(zip(reference.chain_id, reference.residue_index,
                                                        reference.atom_name, strict=True)):
            atoms[(str(chain), int(residue)), str(name)].append(i)
        self.atoms = {key: ids[0] for key, ids in atoms.items() if len(ids) == 1}
        self.sites = tuple(site for site, name in self.atoms if name == "CA")
        self.cas = np.stack([self.xyz[self.atoms[site, "CA"]] for site in self.sites])
        self.positions = dict(zip(self.sites, range(len(self.sites)), strict=True))

    def _point(self, site, name="CA"):
        chain, residue = site
        return atom(chain=chain, resseq=residue, name=name)

    def _segment(self, site):
        chain, residue = site
        neighborhood = tuple((chain, residue + offset) for offset in (-1, 0, 1))
        if any(member not in self.positions for member in neighborhood):
            return (), None
        # Consecutive labels can still be separated by a physical chain break.
        coords = self.cas[[self.positions[m] for m in neighborhood]]
        if np.any(np.linalg.norm(np.diff(coords, axis=0), axis=-1) > .46):
            return (), None
        return neighborhood, atom(chain=chain, resseq=[member[1] for member in neighborhood], name="CA")

    def _anchors(self, task):
        groups = tuple(_operand_supports(task.observable, self.reference))
        if task.observable.op == "gyration":
            indices = np.unique(np.rint(np.linspace(0, len(self.sites) - 1, min(5, len(self.sites)))).astype(int))
            return tuple(self.sites[i] for i in indices)
        if task.observable.op == "torsion":
            groups = groups[1:3]
        anchors = []
        for group in groups:
            sites = {(str(self.reference.chain_id[i]), int(self.reference.residue_index[i])) for i in group}
            choices = [s for s in sites if s in self.positions]
            if choices:
                center = self.xyz[list(group)].mean(axis=0)
                anchors.append(min(choices, key=lambda s: (round(np.linalg.norm(self.cas[self.positions[s]]-center), 10), s)))
        return tuple(dict.fromkeys(anchors))

    def _backbone(self, center):
        chain, index = center
        before, after = (chain, index - 1), (chain, index + 1)
        phi = ((before, "C"), (center, "N"), (center, "CA"), (center, "C"))
        psi = ((center, "N"), (center, "CA"), (center, "C"), (after, "N"))
        for name, quartet, bond in (("phi", phi, (0, 1)), ("psi", psi, (2, 3))):
            if not all(k in self.atoms for k in quartet):
                continue
            xyz = self.xyz[[self.atoms[k] for k in quartet]]
            vectors = np.diff(xyz, axis=0)
            if (np.linalg.norm(xyz[bond[0]] - xyz[bond[1]]) <= .20
                    and min(np.linalg.norm(np.cross(*vectors[:2])), np.linalg.norm(np.cross(*vectors[1:]))) > 1e-10):
                yield name, torsion(*(self._point(*k) for k in quartet))

    def augment(self, task, sparse):
        """Extend an existing bank with target-local and native tertiary geometry."""
        ref = self.reference
        if len(self.sites) < 3:
            return tuple(sparse)
        bound = project_query(task, ref)
        keys = {physical_key(task.observable, ref), *(physical_key(c.node, ref) for c in sparse)}
        candidates = list(sparse)

        def add(name, node, source):
            key = physical_key(node, ref)
            if key in keys:
                return
            measured = float(execute(node, ref)[0])
            if np.isfinite(measured) and (node.op != "distance" or measured > 0):
                atoms = tuple(sorted({i for support in _operand_supports(node, ref) for i in support}))
                candidates.append(ContextCandidate(name, atoms, node, source, measured))
                keys.add(key)

        for root in self._anchors(task):
            for offset in (0, -1, 1):
                residue = root[0], root[1] + offset
                if residue not in self.positions:
                    continue
                for name, node in self._backbone(residue):
                    add(f"{'anchor' if offset == 0 else 'flank'}_{name}", node, "query_backbone")
            region, near = self._segment(root)
            if not region:
                continue
            add("anchor_backbone_bend", angle(*(self._point(s) for s in region)), "query_backbone")
            xyz = self.cas[self.positions[root]]
            nearest = sorted((s for s in self.sites if s[0] != root[0] or abs(s[1]-root[1]) >= 5),
                             key=lambda s: (round(np.linalg.norm(self.cas[self.positions[s]]-xyz), 10), s))
            neigh = []
            for site in nearest:
                if np.linalg.norm(self.cas[self.positions[site]] - xyz) > 1.2:
                    break
                _, other = self._segment(site)
                if other is not None:
                    neigh.append((site, other))
                if len(neigh) == 2:
                    break
            for site, other in neigh:
                add("nonlocal_segment_span", distance(near, other, quantize=-1), "query_nonlocal")
                add("nonlocal_segment_contact", contact_fraction(near, other, softness_nm=.15), "query_nonlocal")
                for name, node in self._backbone(site):
                    add(f"contact_partner_{name}", node, "query_nonlocal")
            for (a, _), (b, _) in combinations(neigh, 2):
                add("nonlocal_hinge", angle(self._point(a), self._point(root), self._point(b)), "query_nonlocal")

        try:
            physical = propose_context(ref, bound, expanded=True)
        except ValueError as error:
            if "no physical context candidates" not in str(error):
                raise
            physical = ()
        for i in candidate_indices(physical, "typed"):
            c = physical[i]
            add(c.name, c.node, "query_template")
        return tuple(candidates)
