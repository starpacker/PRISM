"""Backbone oxygen–nitrogen geometry for the existing T07 physical audit."""

import numpy as np

from prism.v2.operators import atom, contact_fraction, distance
from prism.v3.t07_physical import PhysicalPair


ROLES = ("helix_i_plus_4", "target_O_span", "target_N_span", "target_O_contact", "target_N_contact")


def backbone_pairs(reference, region, *, helix=False):
    """Select static peptide geometry and matched distinct partner supports."""
    if reference.n_frames != 1:
        raise ValueError("backbone bindings require an immutable reference frame")
    r, c, n = reference.residue_index, reference.chain_id, reference.atom_name
    xyz = reference.xyz_nm[0]
    d = np.linalg.norm(xyz[:,None,:]-xyz[None,:,:], axis=-1)
    ids = np.flatnonzero(np.isin(r, list(region)))
    inside = set(map(int, ids))

    def endpoint(sites):
        chain, name = str(c[sites[0]]), str(n[sites[0]])
        if any(c[i] != chain or n[i] != name for i in sites):
            raise ValueError("typed peptide group addresses must share one chain and atom name")
        return atom(chain=chain, resseq=[int(r[i]) for i in sites], name=name)

    def make(role, group, partners, other, *, patch=False):
        points = [endpoint(x) for x in (group,partners,other)]
        if patch:
            nodes = [contact_fraction(points[0], p, cutoff_nm=.35, softness_nm=.045) for p in points[1:]]
        else:
            nodes = [distance(points[0], p, quantize=-1) for p in points[1:]]
        return PhysicalPair(role, (group,partners), (group,other), *nodes)

    def pairs(name, flanks):
        other = "O" if name == "N" else "N"
        left = [int(i) for i in ids if n[i] == name]
        right = [int(j) for j in np.flatnonzero(n == other) if (j not in inside) == flanks]
        return sorted(((round(d[i,j], 10), i, j) for i in left for j in right if
                       (c[i] != c[j] or abs(int(r[i])-int(r[j])) >= 4)), key=lambda a:a)

    result = []
    if helix:
        turns = [(u,i,j) for u,i,j in pairs("O",False) if c[i] == c[j] and r[j]-r[i] == 4 and u <= .48]
        if turns:
            value,i,j = turns[0]
            options = [(abs(u-value),k) for u,a,k in pairs("O",True) if a == i]
            if options:
                _,k = min(options)
                result.append(make("helix_i_plus_4",(i,),(j,),(k,)))

    for symbol in ("O","N"):
        contacts = pairs(symbol, True)
        close = [t for t in contacts if t[0] <= .48]
        if not close:
            continue
        value, i, j = close[0]
        best = [(abs(w-value), k) for w,h,k in contacts if h == i and k != j]
        if best:
            result.append(make(f"target_{symbol}_span",(i,),(j,),(min(best)[1],)))
        patch_left, patch_right = [], []
        for _,a,b in close:
            if a not in patch_left and b not in patch_right and c[a]==c[i] and c[b]==c[j]:
                patch_left.append(a)
                patch_right.append(b)
            if len(patch_left)==3:
                break
        if len(patch_left)<2:
            continue
        alternate = []
        for a,b in zip(patch_left,patch_right,strict=True):
            candidates = [(abs(w-d[a,b]), k) for w,h,k in contacts if h==a and
                          k not in (*patch_right,*alternate) and c[k]==c[j]]
            if candidates:
                alternate.append(min(candidates)[1])
        if len(alternate)==len(patch_right):
            result.append(make(f"target_{symbol}_contact",tuple(patch_left),tuple(patch_right),tuple(alternate),patch=True))
    return tuple(result)
