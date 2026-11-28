"""Bind the exact task observable to a topology and project a legal prefix.

This is a measured-input reference for task-conditioned projectors. The
selector accepts named residue IDs and zero-based positions in the topology
order of the selected chains. The binding reports the resolved atom indices.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np

from prism.v2.operators import MappingSpec, Node, Selector, Structure, Variable
from prism.v2.taskspec import TaskSpec


@dataclass(frozen=True)
class QueryProjection:
    mapping: MappingSpec
    values: np.ndarray
    atom_indices: tuple[int, ...]
    operand_atom_indices: tuple[tuple[int, ...], ...]
    binding_hash: str
    supplied_coordinate_scalars: int
    observed_frames: int | None = None

    @property
    def retained_frames(self):
        return len(self.values)

    @property
    def mapping_hash(self):
        return self.mapping.hash

    @property
    def atom_indices_by_variable(self):
        return {self.mapping.variables[0].id: self.atom_indices}

    @property
    def stored_scalar_count(self):
        return self.values.size

    @property
    def required_coordinate_scalars(self):
        """Cartesian input consumed by the mapped variables, with shared atoms counted once."""
        return 3 * len(self.atom_indices) * len(self.values)


def _select(selector, structure):
    unrestricted = replace(selector, first=False, last=False)
    for position in selector.positions:
        try:
            replace(unrestricted, residues=(), positions=(position,)).mask(structure)
        except ValueError as exc:
            raise ValueError(f"selector cannot bind requested position {position}: {selector}") from exc

    mask = selector.mask(structure)
    indices = tuple(map(int, np.flatnonzero(mask)))
    if not indices:
        raise ValueError(f"selector matches no atom: {selector}")

    # “First/last” narrows a valid set after address resolution. Validate
    # named members before reduction so a missing address is never ignored.
    full_mask = unrestricted.mask(structure) if selector.first or selector.last else mask
    requested_fields = (
        ("chain", selector.chains, structure.chain_id),
        ("residue", selector.residues, structure.residue_index),
        ("atom name", selector.names, structure.atom_name),
        ("element", selector.elements, structure.element),
    )
    for kind, requested, present in requested_fields:
        if requested and not np.isin(requested, present[full_mask]).all():
            raise ValueError(f"selector is missing a requested {kind}: {selector}")
    one_residue = len(selector.residues) + len(selector.positions) == 1 or selector.first or selector.last
    if one_residue and len(selector.chains) <= 1:
        chains = set(structure.chain_id[mask])
        if len(chains) != 1 or (len(selector.names) == 1 and len(indices) != 1):
            raise ValueError(f"ambiguous single-residue operand: {selector}; found atoms {indices}")
    return indices


def _operand_supports(node, structure):
    if node.op == "gyration":
        yield tuple(range(structure.n_atoms))
        return
    for arg in node.args:
        if isinstance(arg, Selector):
            yield _select(arg, structure)
        elif isinstance(arg, Node):
            yield from _operand_supports(arg, structure)


def _binding_hash(mapping, structure, operands):
    def identity(i):
        return (i, str(structure.chain_id[i]), int(structure.residue_index[i]), str(structure.residue_name[i]),
                str(structure.atom_name[i]), str(structure.element[i]), float(structure.mass[i]))

    payload = [mapping.hash, [[identity(i) for i in group] for group in operands]]
    return sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def project_query(task: TaskSpec, structure: Structure, *, retained_frames: int | None = None) -> QueryProjection:
    """Project the observable onto the last retained frames of a legal observation.

    The caller is responsible for passing a legal observed prefix. Frame count
    and physical span are checked here. Stored projected history, Cartesian
    coordinate requirements, and the full coordinate array passed by the caller
    are counted separately. Omitting retained_frames keeps all supplied frames.
    The protocol limits the observed span, and the budget limits the retained span.
    """
    if structure.n_frames < 1 or structure.n_atoms < 1:
        raise ValueError("projection requires nonempty observed frames and topology")
    history_ns = (structure.n_frames - 1) * task.protocol.stride_ns
    if history_ns > task.protocol.observed_history_ns + 1e-12:
        raise ValueError("projected frames exceed the task observation window")
    frames = structure.n_frames if retained_frames is None else retained_frames
    if (isinstance(frames, (bool, np.bool_)) or not isinstance(frames, (int, np.integer))
            or not 1 <= frames <= structure.n_frames):
        raise ValueError("retained_frames must be an integer between one and the number of observed frames")
    frames = int(frames)
    mapping = MappingSpec((Variable("target", task.observable),), schema=task.schema)
    if not task.budget.allows(mapping, (frames - 1) * task.protocol.stride_ns):
        raise ValueError("projection exceeds the task budget")

    operands = tuple(_operand_supports(task.observable, structure))
    atoms = tuple(sorted({index for operand in operands for index in operand}))
    if not atoms:
        raise ValueError("observable has no resolved atom support")
    binding = _binding_hash(mapping, structure, operands)
    provenance = dict(task_sha256=task.hash, binding_sha256=binding, atom_indices=atoms, operand_atom_indices=operands)
    if retained_frames is not None:
        provenance.update(observed_frames=structure.n_frames, retained_frames=frames)
    mapping = replace(mapping, provenance=provenance)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            selected = structure if frames == structure.n_frames else replace(structure, xyz_nm=structure.xyz_nm[-frames:])
            values = mapping.project(selected)
        except ValueError as exc:
            raise ValueError(f"invalid or nonfinite observable geometry on the observed frames: {exc}") from exc
    if not np.isfinite(values).all():
        raise ValueError("observable produced nonfinite geometry on the observed frames")
    values.flags.writeable = False
    return QueryProjection(mapping, values, atoms, operands, binding, structure.xyz_nm.size, structure.n_frames)
