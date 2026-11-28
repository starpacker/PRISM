"""Legal inputs for PRISM task–protein alignment."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
import torch

from prism.v2.context_projector import ContextCandidate
from prism.v2.operators import MappingSpec, Node, Selector, Structure, Variable, execute
from prism.v2.query_projector import _operand_supports, _select
from prism.v2.region_proposer import candidate_bank

if TYPE_CHECKING:
    from prism.v2.taskspec import TaskSpec

AMINO_ACIDS = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)
HISTIDINES = {"HSD", "HSE", "HSP", "HID", "HIE", "HIP"}
OPERATORS = ("distance", "angle", "torsion", "contact_fraction", "soft_contact", "gyration",
             "add", "sub", "mul", "safe_ratio")
ATOM_FIELDS = ("chain_id", "residue_index", "residue_name", "atom_name", "element", "mass")
AtomAddress = tuple[str, int, str]


@dataclass(frozen=True)
class TaskToken:
    kind: str
    role: str
    parent: int
    leaf: int
    value: float | None = None
    residues: tuple[int, ...] = ()


@dataclass(frozen=True)
class ProteinInputs:
    residues: tuple[tuple[str, int], ...]
    named_atoms: tuple[AtomAddress, ...]
    residue_atom_indices: tuple[tuple[int, ...], ...]
    atom_to_residue: np.ndarray
    centers_nm: np.ndarray
    amino_acids: torch.Tensor
    relative: torch.Tensor
    edges: torch.Tensor
    interactions: torch.Tensor
    topology_sha256: str
    prefix_sha256: str
    observed_frames: int


@dataclass(frozen=True)
class AlignmentInputs:
    task: "TaskSpec"
    protein: ProteinInputs
    tokens: tuple[TaskToken, ...]
    token_anchors: torch.Tensor
    task_operand_indices: tuple[tuple[int, ...], ...]
    candidates: tuple[ContextCandidate, ...]
    candidate_operators: torch.Tensor
    candidate_features: torch.Tensor
    candidate_support: torch.Tensor
    operand_support: torch.Tensor
    operand_present: torch.Tensor
    operand_indices: tuple[tuple[tuple[int, ...], ...], ...]
    eligible: torch.Tensor
    retained_frames: int


def _array_digest(arrays):
    digest = sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _topology(reference, observed):
    if reference.n_frames != 1 or not reference.n_atoms:
        raise ValueError("alignment needs one static structure and a nonempty atom table")
    fields = [getattr(reference, name) for name in ATOM_FIELDS]
    if any(not np.array_equal(values, getattr(observed, name))
           for values, name in zip(fields, ATOM_FIELDS, strict=True)):
        raise ValueError("observation and reference use different atom tables")
    return _array_digest(fields)


def _protein_inputs(reference, observed, neighbors):
    topology_hash = _topology(reference, observed)
    groups = defaultdict(list)
    named = []
    for i, (chain, position, name) in enumerate(zip(reference.chain_id, reference.residue_index,
                                                    reference.atom_name, strict=True)):
        key = (str(chain), int(position))
        groups[key].append(i)
        named.append((*key, str(name)))
    residues = tuple(groups)
    atoms = tuple(tuple(items) for items in groups.values())
    if len(set(named)) != len(named):
        raise ValueError("named atom addresses are ambiguous in the reference topology")
    types, chains, representative = [], defaultdict(list), []
    atom_to_residue = np.empty(reference.n_atoms, dtype=int)
    for i, (key, items) in enumerate(groups.items()):
        names = np.unique(reference.residue_name[items])
        if len(names) != 1:
            raise ValueError(f"inconsistent names for residue {key}")
        name = "HIS" if names[0] in HISTIDINES else names[0]
        types.append(AMINO_ACIDS.index(name) + 1 if name in AMINO_ACIDS else 0)
        atom_to_residue[items] = i
        chains[key[0]].append(i)
        ca = [k for k in items if reference.atom_name[k] == "CA"]
        representative.append(ca or items)

    def centers(xyz):
        return np.stack([xyz[:, ids].mean(axis=1) for ids in representative], axis=1)

    ref = centers(reference.xyz_nm)[0]
    coords = centers(observed.xyz_nm)
    chain_ids = np.empty(len(residues), dtype=int)
    positions = np.empty(len(residues), dtype=int)
    relative = np.empty((len(residues), 5), dtype=float)
    links = set()
    for chain_id, indices in enumerate(chains.values()):
        chain_ids[indices] = chain_id
        positions[indices] = np.arange(len(indices))
        relative[indices, 0] = np.linspace(0, 1, len(indices))
        relative[indices, 1] = np.log1p(len(indices))
        for left, right in zip(indices, indices[1:]):
            links.update(((left, right), (right, left)))
    relative[:, 2] = np.linalg.norm(ref - ref.mean(axis=0), axis=-1)
    relative[:, 3] = [np.log1p(len(items)) for items in atoms]
    relative[:, 4] = np.log1p(observed.n_frames)
    _, nearest = cKDTree(ref).query(ref, k=min(len(ref), neighbors + 1))
    if nearest.ndim == 2:
        links.update((i, int(j)) for i, row in enumerate(nearest) for j in row if i != j)
    edge_array = np.asarray(sorted(links), dtype=np.int64).reshape(-1, 2).T
    left, right = edge_array
    distance_static = np.linalg.norm(ref[left] - ref[right], axis=-1)
    distances = np.linalg.norm(coords[:, left] - coords[:, right], axis=-1)
    lag_rms = (np.sqrt(np.square(np.diff(distances, axis=0)).mean(axis=0))
               if observed.n_frames > 1 else np.zeros(len(left)))
    same_chain = chain_ids[left] == chain_ids[right]
    sequence_delta = np.where(same_chain, positions[right] - positions[left], 0.)
    interactions = np.column_stack((
        np.arcsinh(distance_static), same_chain, np.arcsinh(sequence_delta),
        np.arcsinh(distances.mean(axis=0) - distance_static),
        np.arcsinh(distances[-1] - distance_static), distances.std(axis=0), lag_rms,
    ))
    return ProteinInputs(
        residues, tuple(named), atoms, atom_to_residue, ref, torch.tensor(types),
        torch.from_numpy(relative.astype(np.float32)), torch.from_numpy(edge_array),
        torch.from_numpy(interactions.astype(np.float32)), topology_hash,
        _array_digest((reference.xyz_nm, observed.xyz_nm)), observed.n_frames,
    )


def _task_tokens(task, reference, protein):
    tokens = []

    def append(kind, role, parent, leaf=-1, value=None, residues=()):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"nonfinite task parameter {role}")
        tokens.append(TaskToken(kind, role, parent, leaf, value, residues))
        return len(tokens) - 1

    def number(role, value, parent, leaf=-1):
        if value is not None:
            append("numeric", role, parent, leaf, float(value))

    def observable(node, role, parent, leaf):
        # Resolve selector aliases through the topology so equivalent addresses
        # have the same encoded atom identities, residue anchors and role.
        selector = next((arg for arg in node.args if isinstance(arg, Selector)), None)
        atoms = _select(selector, reference) if selector is not None else ()
        anchors = tuple(sorted(set(protein.atom_to_residue[list(atoms)])))
        idx = append("operator:" + node.op, role, parent, leaf, residues=anchors)
        append("unit:" + node.unit, "observable_unit", idx, leaf)
        if atoms:
            for name in sorted({protein.named_atoms[i][2] for i in atoms}):
                append("atom:" + name, "selected_atom", idx, leaf)
        for i, child in enumerate(node.args):
            if isinstance(child, Node):
                observable(child, f"operand_{i}", idx, leaf)
            elif isinstance(child, (int, float)):
                number(f"parameter_{i}", child, idx, leaf)
        return idx

    leaf_count = 0

    def visit(current, role, parent):
        nonlocal leaf_count
        pred = current.prediction
        children = getattr(pred, "children", ())
        leaf = -1 if children else leaf_count
        idx = append("prediction:" + pred.type, role, parent, leaf)
        number("horizon_ns", pred.horizon_ns, idx, leaf)
        if children:
            for i, child in enumerate(children):
                visit(child, f"clause_{i}", idx)
            return
        leaf_count += 1
        for field in ("threshold", "dwell_ns"):
            number(field, getattr(pred, field), idx, leaf)
        if pred.direction is not None:
            append("direction:" + pred.direction, "direction", idx, leaf)
        if pred.circular_cores is not None:
            cores = pred.circular_cores
            core = append("circular_cores", "cores", idx, leaf)
            for i, center in enumerate(cores.centers_rad):
                number(f"center_{i}_rad", (center + np.pi) % (2 * np.pi) - np.pi, core, leaf)
            number("half_width_rad", cores.half_width_rad, core, leaf)
            number("initial_dwell_frames", cores.initial_dwell_frames, core, leaf)
        observable(current.observable, "observable", idx, leaf)

    root = append("task", "task", -1)
    for key, pairs in (
        ("budget", tuple(vars(task.budget).items())),
        ("protocol", tuple(vars(task.protocol).items())),
        ("condition", (("temperature_k", task.condition.temperature_k), *task.condition.extra)),
    ):
        idx = append(key, key, root)
        for role, value in pairs:
            number(role, value, idx)
    visit(task, "question", root)
    return tuple(tokens)


def _anchors(protein, tokens):
    anchors = np.zeros((len(tokens), len(protein.residues)), dtype=np.float32)
    for i, token in enumerate(tokens):
        if token.residues:
            # Every residue can compete. The bounded bias simply informs the
            # attention of the observed location of this AST operand.
            if len(token.residues) == 1:
                distances = np.linalg.norm(protein.centers_nm - protein.centers_nm[token.residues[0]], axis=1)
            else:
                distances, _ = cKDTree(protein.centers_nm[list(token.residues)]).query(protein.centers_nm)
            anchors[i] = np.exp(-distances / .8)
    return torch.from_numpy(anchors)


def _candidate_arrays(task, reference, observed, protein, candidates, retained_frames):
    n = len(candidates)
    supports = np.zeros((n, len(protein.residues)), dtype=np.float32)
    operands = []
    operators, data, eligible = [], [], []
    for i, candidate in enumerate(candidates):
        node = candidate.node
        groups = tuple(_operand_supports(node, reference))
        if not groups:
            raise ValueError("candidate must have a resolved physical atom support")
        indices = tuple(sorted(set().union(*groups)))
        if sorted(candidate.atoms) != list(indices):
            raise ValueError("registered candidate atom support disagrees with its executable program")
        operands.append(groups)
        res_indices = np.unique(protein.atom_to_residue[list(indices)])
        supports[i, res_indices] = 1 / len(res_indices)
        center = protein.centers_nm[res_indices]
        radius = np.linalg.norm(center - center.mean(axis=0), axis=-1).mean()
        operators.append(OPERATORS.index(node.op) + 1 if node.op in OPERATORS else 0)
        mapping = MappingSpec((Variable("z1", node),))
        allowed = task.budget.allows(mapping, (retained_frames - 1) * task.protocol.stride_ns)
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                static = float(execute(node, reference)[0])
                values = execute(node, observed)
            allowed &= bool(np.isfinite(static) and np.isfinite(values).all())
        except ValueError:
            allowed = False
        eligible.append(allowed)
        if not allowed:
            data.append([0.] * 8)
            continue
        if node.op == "torsion":
            delta = np.angle(np.exp(1j * (values - static)))
            value = (np.sin(static), np.cos(static))
        else:
            delta = (values - static) / max(abs(static), .2)
            value = (np.arcsinh(static), 0.)
        lag = np.mean(np.abs(np.diff(delta))) if len(delta) > 1 else 0.
        data.append([np.log1p(len(indices)), radius, *value, np.arcsinh(delta[-1]),
                     np.arcsinh(delta.mean()), np.arcsinh(delta.std()), np.arcsinh(lag)])

    width = max((len(g) for g in operands), default=0)
    occurrence = np.zeros((n, width, len(protein.residues)), dtype=np.float32)
    present = np.zeros((n, width), dtype=bool)
    for i, groups in enumerate(operands):
        for j, group in enumerate(groups):
            region = np.unique(protein.atom_to_residue[list(group)])
            occurrence[i, j, region] = 1 / len(region)
            present[i, j] = True
    return (torch.tensor(operators, dtype=torch.long), torch.tensor(data, dtype=torch.float32).reshape(n, 8),
            torch.from_numpy(supports), torch.from_numpy(occurrence), torch.from_numpy(present),
            tuple(operands), torch.tensor(eligible, dtype=torch.bool))


def build_alignment_suite(tasks, reference: Structure, observed: Structure, candidates=None, *,
                          neighbors: int = 8, retained_frames: int = 1) -> tuple[AlignmentInputs, ...]:
    """Share a single protein encoding across tasks on the same legal observation."""
    tasks = tuple(tasks)
    if not tasks:
        return ()
    if observed.n_frames < 1 or any(
            (observed.n_frames - 1) * task.protocol.stride_ns > task.protocol.observed_history_ns + 1e-12
            for task in tasks):
        raise ValueError("supplied frames exceed the task observation window")
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("neighbors must be a positive integer")
    if type(retained_frames) is not int or not 1 <= retained_frames <= observed.n_frames:
        raise ValueError("retained frames must be within the supplied prefix")
    protein = _protein_inputs(reference, observed, neighbors)
    candidates = candidate_bank(reference) if candidates is None else tuple(candidates)
    compiled, bank = [], {}
    for task in tasks:
        tokens = _task_tokens(task, reference, protein)
        task_operands = tuple(group for leaf in getattr(task, "leaves", (task,))
                              for group in _operand_supports(leaf.observable, reference))
        budget = (task.budget, task.protocol.stride_ns)
        if budget not in bank:
            bank[budget] = _candidate_arrays(task, reference, observed, protein, candidates, retained_frames)
        compiled.append(AlignmentInputs(
            task, protein, tokens, _anchors(protein, tokens), task_operands, candidates,
            *bank[budget], retained_frames,
        ))
    return tuple(compiled)


def build_alignment_inputs(task, reference: Structure, observed: Structure, candidates=None, *,
                           neighbors: int = 8, retained_frames: int = 1) -> AlignmentInputs:
    """Compile a validated task and the caller-supplied bounded observation.

    Chronology is the caller's responsibility. Physical span and topology are
    validated independently of the retained-variable allocation.
    """
    return build_alignment_suite((task,), reference, observed, candidates, neighbors=neighbors,
                                 retained_frames=retained_frames)[0]
