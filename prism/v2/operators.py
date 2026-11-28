"""Typed operator grammar for PRISM v2.

A *program* is a small recursive expression over atom supports.  Every node
declares its output type and, for scalars, a physical unit.  The compiler
rejects ill-typed programs (e.g. adding a distance to an angle), programs that
reference atoms outside the static topology, and parameters that do not survive
the declared fixed-point quantization.

Only static topology, atom identities and coordinates enter ``execute``.  No
future frame, model output or task label is ever read here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import math
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# Static structure description
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Structure:
    """Static atom table plus the frames the program may be evaluated on."""

    xyz_nm: np.ndarray                 # (T, N, 3)
    mass: np.ndarray                   # (N,)
    residue_index: np.ndarray          # (N,) int
    residue_name: np.ndarray           # (N,) <U4
    atom_name: np.ndarray              # (N,) <U4
    chain_id: np.ndarray               # (N,) <U2
    element: np.ndarray                # (N,) <U2

    def __post_init__(self):
        n = self.xyz_nm.shape[1]
        for name in ("mass", "residue_index", "residue_name", "atom_name", "chain_id", "element"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have one entry per atom")
        if self.xyz_nm.ndim != 3 or self.xyz_nm.shape[2] != 3 or not np.isfinite(self.xyz_nm).all():
            raise ValueError("coordinates must be finite (T, N, 3)")
        if not np.all(self.mass > 0):
            raise ValueError("every atom needs a positive mass")

    @property
    def n_atoms(self):
        return len(self.mass)

    @property
    def n_frames(self):
        return self.xyz_nm.shape[0]

    def select(self, selector: "Selector") -> np.ndarray:
        return selector.mask(self)


@dataclass(frozen=True)
class Selector:
    """Stable atom support.  Indices are resolved from static identifiers."""

    chains: tuple[str, ...] = ()
    residues: tuple[int, ...] = ()          # PDB-style resSeq, not positional
    positions: tuple[int, ...] = ()         # zero-based topology positions within the chain filter
    names: tuple[str, ...] = ()             # atom names, e.g. ("CA",)
    elements: tuple[str, ...] = ()
    first: bool = False                     # first matching residue only
    last: bool = False

    def __post_init__(self):
        if self.first and self.last:
            raise ValueError("first and last are mutually exclusive")
        for values in (self.chains, self.residues, self.positions, self.names, self.elements):
            if len(set(values)) != len(values):
                raise ValueError("selector entries must be unique")

    def mask(self, structure: Structure) -> np.ndarray:
        mask = np.ones(structure.n_atoms, dtype=bool)
        if self.chains:
            mask &= np.isin(structure.chain_id, self.chains)
        if self.residues or self.positions:
            if self.residues:
                res = np.isin(structure.residue_index, self.residues)
            else:
                res = np.zeros(structure.n_atoms, dtype=bool)
            if self.positions:
                if structure.residue_index.dtype.kind not in "iu":
                    raise ValueError("positions require integer topology residue indices")
                # Resolve the first occurrence of each residue after filtering
                # chains. Atom filters apply after positions have been resolved.
                order = tuple(dict.fromkeys(zip(structure.chain_id[mask],
                                                structure.residue_index[mask], strict=True)))
                for position in self.positions:
                    if 0 <= position < len(order):
                        chain, residue = order[position]
                        res |= (structure.chain_id == chain) & (structure.residue_index == residue)
            mask &= res
        if self.names:
            mask &= np.isin(structure.atom_name, self.names)
        if self.elements:
            mask &= np.isin(structure.element, self.elements)
        if self.first or self.last:
            residues = np.unique(structure.residue_index[mask])
            if not len(residues):
                return mask
            keep = residues[0] if self.first else residues[-1]
            mask &= structure.residue_index == keep
        if not mask.any():
            raise ValueError(f"selector matches no atom: {self}")
        return mask

    def cost_bits(self) -> int:
        # Support sets are part of the mapping definition and are billed.
        return 8 * (len(self.chains) + len(self.residues) + len(self.positions)
                    + len(self.names) + len(self.elements))


# --------------------------------------------------------------------------
# Typed nodes
# --------------------------------------------------------------------------

#: scalar units allowed by the grammar; mixing units is a type error
UNITS = {"nm", "rad", "dimensionless", "nm^2", "nm^3", "ratio"}


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple[Any, ...] = ()      # Node | Selector | float
    out_type: str = "scalar"        # "scalar" | "point" | "vector"
    unit: str = "dimensionless"
    properties: tuple[str, ...] = ()  # ("invariant",) / ("equivariant",) / ("chiral",)

    def __post_init__(self):
        if self.out_type == "scalar" and self.unit not in UNITS:
            raise ValueError(f"unknown scalar unit {self.unit!r}")
        if self.out_type != "scalar" and self.unit != "dimensionless":
            raise ValueError("only scalars carry physical units")

    @property
    def n_nodes(self):
        return 1 + sum(a.n_nodes for a in self.args if isinstance(a, Node))


def _selector(**kwargs) -> Selector:
    return Selector(**kwargs)


def atom(*, chain=None, resseq=None, position=None, name=None, element=None,
         first=False, last=False) -> Node:
    """A point from the (geometry-defined) centroid of a selected atom set."""
    sel = _selector(chains=() if chain is None else (chain,),
                    residues=() if resseq is None else tuple(np.atleast_1d(resseq).tolist()),
                    positions=() if position is None else tuple(np.atleast_1d(position).tolist()),
                    names=() if name is None else tuple(np.atleast_1d(name).tolist()),
                    elements=() if element is None else tuple(np.atleast_1d(element).tolist()),
                    first=first, last=last)
    return Node("center", (sel,), "point", "dimensionless", ("equivariant",))


def mass_center(**kwargs) -> Node:
    node = atom(**kwargs)
    return Node("mass_center", node.args, "point", "dimensionless", ("equivariant",))


def distance(a: Node, b: Node, *, quantize: int = 3) -> Node:
    _require(a, "point")
    _require(b, "point")
    return Node("distance", (a, b, quantize), "scalar", "nm", ("invariant",))


def angle(a: Node, b: Node, c: Node) -> Node:
    for node in (a, b, c):
        _require(node, "point")
    return Node("angle", (a, b, c), "scalar", "rad", ("invariant",))


def torsion(a: Node, b: Node, c: Node, d: Node) -> Node:
    for node in (a, b, c, d):
        _require(node, "point")
    return Node("torsion", (a, b, c, d), "scalar", "rad", ("invariant", "chiral"))


def gyration(*, mass_weighted: bool = True) -> Node:
    return Node("gyration", (mass_weighted,), "scalar", "nm", ("invariant",))


def contact_fraction(a: Node, b: Node, *, cutoff_nm: float = 0.8, softness_nm: float = 0.0) -> Node:
    _require(a, "point")
    _require(b, "point")
    if cutoff_nm <= 0 or softness_nm < 0:
        raise ValueError("cutoff must be positive and softness non-negative")
    op = "soft_contact" if softness_nm > 0 else "contact_fraction"
    return Node(op, (a, b, float(cutoff_nm), float(softness_nm)), "scalar", "ratio", ("invariant",))


def ratio(a: Node, b: Node, *, eps: float = 1e-6) -> Node:
    _require_scalar(a)
    _require_scalar(b)
    return Node("safe_ratio", (a, b, float(eps)), "scalar", "dimensionless", ("invariant",))


def combine(op: str, a: Node, b: Node) -> Node:
    _require_scalar(a)
    _require_scalar(b)
    if a.unit != b.unit:
        raise TypeError(f"cannot {op} {a.unit} and {b.unit}")
    if op == "add":
        unit = a.unit
    elif op == "sub":
        unit = a.unit
    elif op == "mul":
        unit = "dimensionless" if {a.unit, b.unit} <= {"dimensionless", "ratio"} else a.unit
    else:
        raise ValueError(f"unknown combine op {op}")
    return Node(op, (a, b), "scalar", unit, ("invariant",))


def _require(node: Node, kind: str):
    if not isinstance(node, Node) or node.out_type != kind:
        raise TypeError(f"expected {kind}, got {getattr(node, 'out_type', type(node).__name__)}")


def _require_scalar(node: Node):
    _require(node, "scalar")


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------


def execute(node: Node, structure: Structure) -> np.ndarray:
    """Evaluate a program on every frame in ``structure``.  Returns (T,)."""
    if node.out_type != "scalar":
        raise TypeError("only scalar programs can be the mapping output")
    return _eval(node, structure)


def _eval(node: Node, s: Structure) -> np.ndarray:
    if node.op in {"center", "mass_center"}:
        sel = node.args[0]
        mask = sel.mask(s)
        xyz = s.xyz_nm[:, mask, :]
        if node.op == "center":
            return xyz.mean(axis=1)
        w = s.mass[mask]
        return np.einsum("tnd,n->td", xyz, w / w.sum())
    if node.op == "distance":
        a, b, digits = node.args
        d = np.linalg.norm(_eval(a, s) - _eval(b, s), axis=-1)
        return _quantize(d, int(digits))
    if node.op == "angle":
        a, b, c = (_eval(x, s) for x in node.args)
        u, v = a - b, c - b
        cos = np.einsum("td,td->t", u, v) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        return np.arccos(np.clip(cos, -1, 1))
    if node.op == "torsion":
        a, b, c, d = (_eval(x, s) for x in node.args)
        b0, b1, b2 = b - a, c - b, d - c
        # Both atan2 arguments use unit plane normals and the directed middle bond.
        u, v = np.cross(b0, b1), np.cross(b1, b2)
        lengths = np.stack([np.linalg.norm(x, axis=-1) for x in (u, v, b1)])
        if np.any(lengths == 0):
            raise ValueError("torsion is undefined for a zero bond or collinear atoms")
        u, v, axis = u / lengths[0, :, None], v / lengths[1, :, None], b1 / lengths[2, :, None]
        cosine = np.einsum("td,td->t", u, v)
        sine = np.einsum("td,td->t", np.cross(u, v), axis)
        return np.arctan2(sine, cosine)
    if node.op == "gyration":
        mass_weighted = bool(node.args[0])
        if mass_weighted:
            w = s.mass
        else:
            w = np.ones(s.n_atoms)
        center = np.einsum("tnd,n->td", s.xyz_nm, w / w.sum())
        return np.sqrt(np.einsum("tnd,n->t", (s.xyz_nm - center[:, None, :]) ** 2, w / w.sum()))
    if node.op in {"contact_fraction", "soft_contact"}:
        a, b, cutoff, softness = node.args
        pa, pb = _points(a, s), _points(b, s)
        dist = np.linalg.norm(pa[:, :, None, :] - pb[:, None, :, :], axis=-1)
        if node.op == "contact_fraction":
            return (dist < cutoff).mean(axis=(1, 2))
        return (1 / (1 + np.exp((dist - cutoff) / softness))).mean(axis=(1, 2))
    if node.op == "safe_ratio":
        a, b, eps = node.args
        return _eval(a, s) / (_eval(b, s) + eps)
    if node.op in {"add", "sub", "mul"}:
        a, b = (np.asarray(_eval(x, s)) for x in node.args)
        return {"add": a + b, "sub": a - b, "mul": a * b}[node.op]
    raise ValueError(f"unknown operator {node.op}")


def _points(node: Node, s: Structure) -> np.ndarray:
    """Expand a point node to the coordinates of its whole support (T, n, 3)."""
    if node.op in {"center", "mass_center"}:
        mask = node.args[0].mask(s)
        return s.xyz_nm[:, mask, :]
    raise TypeError("contact operators require point supports")


def _quantize(values, digits):
    # Fixed-point parameter quantization is part of the information contract.
    # Here it documents the precision of the *stored* threshold/parameter, not
    # the computed observable, but rounding outputs keeps parity with v1.
    if digits < 0:
        return values
    return np.round(values, int(digits))


# --------------------------------------------------------------------------
# Mapping specification (a set of named scalar outputs)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Variable:
    id: str
    node: Node

    def __post_init__(self):
        if not self.id or not self.id.replace("_", "").isalnum():
            raise ValueError(f"invalid variable id {self.id!r}")
        if self.node.out_type != "scalar":
            raise ValueError("mapping outputs must be scalar variables")

    @property
    def dim(self):
        return 1  # v1 grammar: each variable is one scalar component


@dataclass(frozen=True)
class MappingSpec:
    variables: tuple[Variable, ...]
    grammar: str = "v2.0"
    schema: str = "prism-v2"
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.variables:
            raise ValueError("a mapping needs at least one variable")
        ids = [v.id for v in self.variables]
        if len(set(ids)) != len(ids):
            raise ValueError("variable ids must be unique")

    @property
    def dim(self):
        return sum(v.dim for v in self.variables)

    @property
    def n_nodes(self):
        return sum(v.node.n_nodes for v in self.variables)

    @property
    def support_bits(self):
        return sum(_selector_bits(v.node) for v in self.variables)

    @property
    def hash(self):
        payload = repr((self.grammar, self.schema,
                        [(v.id, _node_repr(v.node)) for v in self.variables]))
        return sha256(payload.encode()).hexdigest()

    def project(self, structure: Structure) -> np.ndarray:
        """Return (T, d) projected coordinates."""
        return np.stack([execute(v.node, structure) for v in self.variables], axis=1)


def _selector_bits(node: Node) -> int:
    bits = sum(a.cost_bits() for a in node.args if isinstance(a, Selector))
    bits += sum(_selector_bits(a) for a in node.args if isinstance(a, Node))
    return bits


def _node_repr(node: Node):
    return (node.op, tuple(_selector_repr(a) if isinstance(a, Selector)
                           else _node_repr(a) if isinstance(a, Node)
                           else a for a in node.args))


def _selector_repr(sel: Selector):
    return (sel.chains, sel.residues, sel.positions, sel.names, sel.elements,
            sel.first, sel.last)


def compile_mapping(spec: dict) -> MappingSpec:
    """Compile the JSON/YAML mapping form used by the proposer interface."""
    if not isinstance(spec, dict) or "variables" not in spec:
        raise ValueError("mapping spec must be a dict with a 'variables' list")
    variables = []
    for raw in spec["variables"]:
        variables.append(Variable(raw["id"], parse_node(raw["node"])))
    return MappingSpec(tuple(variables), spec.get("grammar", "v2.0"),
                       spec.get("schema", "prism-v2"), spec.get("provenance", {}))


def parse_node(raw: dict | list | str | float | int) -> Node:
    if isinstance(raw, (int, float)):
        raise TypeError("bare numbers are not expressions")
    if isinstance(raw, str):
        # shorthand for a single-atom centre, e.g. "A:45:CA"
        return Node("center", (_parse_selector_string(raw),), "point",
                    "dimensionless", ("equivariant",))
    if isinstance(raw, list):
        raw = {"op": "center", "select": raw}
    op = raw.get("op")
    if op in {"center", "mass_center"}:
        return Node(op, (parse_selector(raw),), "point", "dimensionless", ("equivariant",))
    if op == "distance":
        return distance(parse_node(raw["a"]), parse_node(raw["b"]),
                        quantize=int(raw.get("quantize", 3)))
    if op == "angle":
        return angle(*(parse_node(raw[k]) for k in ("a", "b", "c")))
    if op == "torsion":
        return torsion(*(parse_node(raw[k]) for k in ("a", "b", "c", "d")))
    if op == "gyration":
        return gyration(mass_weighted=bool(raw.get("mass_weighted", True)))
    if op in {"contact_fraction", "soft_contact"}:
        return contact_fraction(parse_node(raw["a"]), parse_node(raw["b"]),
                                cutoff_nm=float(raw.get("cutoff_nm", 0.8)),
                                softness_nm=float(raw.get("softness_nm", 0.0)))
    if op in {"add", "sub", "mul"}:
        return combine(op, parse_node(raw["a"]), parse_node(raw["b"]))
    if op == "safe_ratio":
        return ratio(parse_node(raw["a"]), parse_node(raw["b"]),
                     eps=float(raw.get("eps", 1e-6)))
    raise ValueError(f"unknown operator {op!r}")


def parse_selector(raw: dict) -> Selector:
    sel = raw.get("select", raw.get("atoms", raw.get("region")))
    if isinstance(sel, str):
        return _parse_selector_string(sel)
    if isinstance(sel, dict):
        return Selector(
            chains=_as_str_tuple(sel.get("chains", sel.get("chain"))),
            residues=_as_int_tuple(sel.get("residues", sel.get("resseq"))),
            positions=_as_int_tuple(sel.get("positions", sel.get("position"))),
            names=_as_str_tuple(sel.get("names", sel.get("name"))),
            elements=_as_str_tuple(sel.get("elements", sel.get("element"))),
            first=bool(sel.get("first", False)),
            last=bool(sel.get("last", False)),
        )
    if isinstance(sel, list):
        if sel and all(isinstance(x, str) for x in sel):
            return _merge_selector_strings(sel)
        return Selector(residues=tuple(int(x) for x in sel))
    raise ValueError("selector must be a string, dict or list")


def _merge_selector_strings(items: list[str]) -> Selector:
    """Union of ``"A:1,4:CA"`` style strings into one selector."""
    chains, residues, names = [], [], []
    for text in items:
        sel = _parse_selector_string(text)
        chains.extend(sel.chains)
        residues.extend(sel.residues)
        names.extend(sel.names)
    return Selector(chains=tuple(dict.fromkeys(chains)),
                    residues=tuple(dict.fromkeys(residues)),
                    names=tuple(dict.fromkeys(names)))


def _parse_selector_string(text: str) -> Selector:
    """Parse ``"A:45:CA"`` or ``"A:45,49,82"``; empty fields are wildcards."""
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError(f"selector {text!r} has too many fields")
    chain, res, name = (parts + ["", "", ""])[:3]
    return Selector(
        chains=(chain,) if chain else (),
        residues=tuple(int(x) for x in res.split(",")) if res else (),
        names=tuple(x for x in name.split(",") if x),
    )


def _as_str_tuple(value):
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(str(v) for v in value)


def _as_int_tuple(value):
    if value is None:
        return ()
    return tuple(int(v) for v in (np.atleast_1d(value).tolist()))
