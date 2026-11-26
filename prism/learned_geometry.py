"""Auditable atom-geometry coordinates and a bounded JSON task language."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


OPS = ("distance", "torsion", "radius", "contact_fraction")


@dataclass(frozen=True)
class Geometry:
    op: str
    atoms: tuple[int, ...]

    def evaluate(self, xyz):
        x = xyz[..., self.atoms, :]
        if self.op == "distance":
            value = np.linalg.norm(x[..., 0, :] - x[..., 1, :], axis=-1)
        elif self.op == "torsion":
            a = x[..., 0, :] - x[..., 1, :]
            b = x[..., 2, :] - x[..., 1, :]
            c = x[..., 3, :] - x[..., 2, :]
            b = b / np.linalg.norm(b, axis=-1, keepdims=True).clip(1e-9)
            a = a - np.sum(a * b, axis=-1, keepdims=True) * b
            c = c - np.sum(c * b, axis=-1, keepdims=True) * b
            angle = np.arctan2(np.sum(np.cross(b, a) * c, axis=-1), np.sum(a * c, axis=-1))
            return np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        elif self.op == "radius":
            value = np.sqrt(np.mean(np.sum((x - x.mean(axis=-2, keepdims=True))**2, axis=-1), axis=-1))
        elif self.op == "contact_fraction":
            i, j = np.triu_indices(x.shape[-2], k=2)
            value = (np.linalg.norm(x[..., i, :] - x[..., j, :], axis=-1) < 0.8).mean(axis=-1)
        else:
            raise ValueError(f"unknown geometry {self.op}")
        return np.stack((value, np.zeros_like(value)), axis=-1)

    def normalized(self, xyz, reference):
        value, origin = self.evaluate(xyz), self.evaluate(reference)
        if self.op == "torsion":
            cosine = value[..., 0] * origin[0] + value[..., 1] * origin[1]
            sine = value[..., 1] * origin[0] - value[..., 0] * origin[1]
            return np.stack((cosine - 1, sine), axis=-1)
        scale = 3 if self.op == "contact_fraction" else 10
        return (value - origin) * scale


@dataclass(frozen=True)
class Task:
    geometry: Geometry
    steps: int
    threshold: float | None = None
    below: bool = False
    dwell: int = 1

    @classmethod
    def parse(cls, value, n_atoms=None):
        if not isinstance(value, dict) or not {"op", "atoms", "steps"} <= value.keys():
            raise ValueError("expected op, atoms and steps")
        if value.keys() - {"op", "atoms", "steps", "threshold", "below", "dwell"}:
            raise ValueError("unknown task field")
        op, atoms, steps = value["op"], value["atoms"], value["steps"]
        if op not in OPS or not isinstance(atoms, list) or any(type(i) is not int or i < 0 for i in atoms):
            raise ValueError("invalid atom indices or geometry")
        exact = {"distance": 2, "torsion": 4}
        if (len(set(atoms)) != len(atoms) or len(atoms) < (3 if op == "contact_fraction" else 2)
                or (op in exact and len(atoms) != exact[op])
                or (n_atoms is not None and any(i >= n_atoms for i in atoms))):
            raise ValueError("invalid geometry support")
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("invalid horizon")
        threshold = value.get("threshold")
        below, dwell = value.get("below", False), value.get("dwell", 1)
        if threshold is None and ("below" in value or "dwell" in value or "threshold" in value):
            raise ValueError("event requires a threshold")
        if threshold is not None and (type(threshold) not in (int, float) or not isfinite(threshold) or op == "torsion"):
            raise ValueError("event requires a finite scalar threshold on a scalar operator")
        if type(below) is not bool or type(dwell) is not int or not 1 <= dwell <= steps:
            raise ValueError("invalid event direction or dwell")
        return cls(Geometry(op, tuple(atoms)), steps, threshold, below, dwell)

    def to_dict(self):
        value = {"op": self.geometry.op, "atoms": list(self.geometry.atoms), "steps": self.steps}
        if self.threshold is not None:
            value["threshold"] = self.threshold
            if self.below:
                value["below"] = True
            if self.dwell != 1:
                value["dwell"] = self.dwell
        return value

    def event(self, trajectory):
        """First observed run of dwell frames. Return -1 for no such run."""
        if self.threshold is None:
            raise ValueError("task has no event")
        state = trajectory < self.threshold if self.below else trajectory > self.threshold
        visits = np.lib.stride_tricks.sliding_window_view(state, self.dwell, axis=-1).all(axis=-1)
        return np.where(visits.any(axis=-1), visits.argmax(axis=-1), -1)


def resolve_atoms(spec, topology):
    """Resolve a DSL atom selector with syntax chain:resSeq:atom."""
    if not isinstance(spec, dict) or not isinstance(spec.get("atoms"), list):
        raise ValueError("expected a task with an atoms list")
    labels = {}
    for atom in topology.atoms:
        residue = atom.residue
        chain = residue.chain
        chain_id = (chain.chain_id or "").strip() or chain.index
        name = f"{chain_id}:{residue.resSeq}:{atom.name}"
        labels.setdefault(name, []).append(atom.index)
    atoms = []
    for key in spec["atoms"]:
        if isinstance(key, str):
            indices = labels.get(key, [])
            if len(indices) != 1:
                raise ValueError(f"expected exactly one atom for {key!r}, got {len(indices)}")
            key = indices[0]
        atoms.append(key)
    return {**spec, "atoms": atoms}
