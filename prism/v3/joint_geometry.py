"""Named physical context for a pair of registered side-chain observables."""

from dataclasses import dataclass

import numpy as np

from prism.v2.operators import Node, angle, contact_fraction, distance, execute
from prism.v2.query_projector import _operand_supports
from prism.v3.region_library import RegionLibrary


ROLES = ("site_span", "site_contact", "shared_hinge", "a_phi", "a_psi", "b_phi", "b_psi")


@dataclass(frozen=True)
class JointGeometry:
    node: Node
    alternate: Node
    reference: float
    alternate_reference: float


def joint_geometry(reference, leaves):
    """Construct a spatially paired bank from the static PDB and two leaf anchors."""
    library = RegionLibrary(reference)
    anchors = [library._anchors(leaf) for leaf in leaves]
    if len(anchors) != 2 or any(len(site) != 1 for site in anchors) or anchors[0] == anchors[1]:
        raise ValueError("joint geometry requires two distinct registered anchors")
    a, b = (site[0] for site in anchors)
    point, xyz, positions = library._point, library.cas, library.positions
    outside = [site for site in library.sites if all(
        site[0] != anchor[0] or abs(site[1] - anchor[1]) >= 4 for anchor in (a, b))]
    result = {}

    def pair(role, node, alternatives):
        value = float(execute(node, reference)[0])
        if not np.isfinite(value):
            return
        matches = []
        for candidate in alternatives:
            alternate = float(execute(candidate, reference)[0])
            if np.isfinite(alternate):
                gap = alternate - value
                if node.op == "torsion":
                    gap = np.arctan2(np.sin(gap), np.cos(gap))
                matches.append((round(abs(gap), 10), candidate, alternate))
        if matches:
            _, replacement, alternate = min(matches, key=lambda item: item[0])
            result[role] = JointGeometry(node, replacement, value, alternate)

    # Match a distant, disjoint pair by its static separation before checking the contact kernel.
    left, right = np.triu_indices(len(outside), k=1)
    records = [(i, j) for i, j in zip(left, right, strict=True)
               if outside[i][0] != outside[j][0] or abs(outside[i][1] - outside[j][1]) >= 4]
    if records:
        i, j = np.asarray(records, dtype=int).T
        coords = xyz[[positions[s] for s in outside]]
        spans = np.linalg.norm(coords[i] - coords[j], axis=1)
        target = np.linalg.norm(xyz[positions[a]] - xyz[positions[b]])
        nearest = np.argsort(np.round(abs(spans - target), 10), kind="stable")[:32]
        pairs = [(outside[i[k]], outside[j[k]]) for k in nearest]
        pair("site_span", distance(point(a), point(b), quantize=-1),
             (distance(point(u), point(v), quantize=-1) for u, v in pairs[:1]))
        ra, pa = library._segment(a)
        rb, pb = library._segment(b)
        if ra and rb and set(ra).isdisjoint(rb):
            segments = {site: library._segment(site)[1] for item in pairs for site in item}
            pair("site_contact", contact_fraction(pa, pb, softness_nm=.15),
                 (contact_fraction(segments[u], segments[v], softness_nm=.15) for u, v in pairs
                  if segments[u] is not None and segments[v] is not None))

    if outside:
        d = np.linalg.norm(xyz[[positions[s] for s in outside], None] - xyz[[positions[a], positions[b]]], axis=-1)
        order = np.argsort(np.round(d.max(axis=1), 10), kind="stable")
        hub = outside[order[0]]
        if d[order[0]].max() <= 1.6:
            alternatives = [outside[k] for k in order[1:] if d[k].max() > 1.6]
            pair("shared_hinge", angle(point(a), point(hub), point(b)),
                 (angle(point(a), point(other), point(b)) for other in alternatives[:32]))

    backbone = [(kind, node, set.union(*(set(g) for g in _operand_supports(node, reference))))
                for site in outside for kind, node in library._backbone(site)]
    for label, site in zip(("a", "b"), (a, b), strict=True):
        for kind, node in library._backbone(site):
            support = set.union(*(set(g) for g in _operand_supports(node, reference)))
            pair(f"{label}_{kind}", node, (other for k, other, ids in backbone
                                           if kind == k and support.isdisjoint(ids)))
    return result
