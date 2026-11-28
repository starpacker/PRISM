"""Dual-encoder cross-attention and compiled physical region proposals."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import sqrt

import numpy as np
import torch
from torch import nn

from prism.v2.operators import MappingSpec, Variable
from prism.v3.alignment_inputs import AMINO_ACIDS, OPERATORS, AlignmentInputs, build_alignment_inputs


_KIND = {name: i for i, name in enumerate((
    "task", "budget", "protocol", "condition", "numeric", "circular_cores",
    *("operator:" + op for op in (*OPERATORS, "center", "mass_center")),
    *("unit:" + unit for unit in ("nm", "rad", "dimensionless", "nm^2", "nm^3", "ratio")),
    *("prediction:" + pred for pred in ("path", "threshold", "first_passage", "circular_first_passage",
                                       "occupancy", "transition", "and")),
    "direction:above", "direction:below",
))}
_ROLE = {name: i for i, name in enumerate((
    "task", "budget", "protocol", "condition", "question", "observable", "observable_unit", "selected_atom",
    "horizon_ns", "dwell_ns", "threshold", "direction", "cores", "half_width_rad", "initial_dwell_frames",
    "temperature_k", "observed_history_ns", "stride_ns", "max_dim", "max_history_ns", "max_program_nodes",
    *(f"{kind}_{i}" for kind in ("clause", "operand", "parameter") for i in range(8)),
    *(f"center_{i}_rad" for i in range(8)),
))}


class _Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.kind = nn.Embedding(256, width)
        self.role = nn.Embedding(256, width)
        self.number = nn.Linear(2, width)
        self.tree = nn.Linear(3 * width, width)
        self.task_norm = nn.LayerNorm(width)
        self.amino_acid = nn.Embedding(len(AMINO_ACIDS) + 1, width)
        self.geometry = nn.Linear(5, width)
        self.edge = nn.Sequential(nn.Linear(2 * width + 7, width), nn.GELU(), nn.Linear(width, width))
        self.residue_norm = nn.LayerNorm(width)

    @staticmethod
    def _key(value, vocabulary):
        if value in vocabulary:
            return vocabulary[value]
        return len(vocabulary) + int.from_bytes(sha256(value.encode()).digest()[:4]) % (256 - len(vocabulary))

    def task(self, tokens, device):
        kind = torch.tensor([self._key(token.kind, _KIND) for token in tokens], device=device)
        role = torch.tensor([self._key(token.role, _ROLE) for token in tokens], device=device)
        numeric = torch.tensor([(np.arcsinh(token.value) if token.value is not None else 0.,
                                 token.value is not None) for token in tokens],
                               device=device, dtype=self.number.weight.dtype)
        tokens_in = self.kind(kind) + self.role(role) + self.number(numeric)
        parent = torch.tensor([token.parent for token in tokens[1:]], device=device)
        parents = torch.cat((torch.zeros_like(tokens_in[:1]), tokens_in[parent]))
        children = torch.zeros_like(tokens_in).index_add(0, parent, tokens_in[1:])
        count = torch.bincount(parent, minlength=len(tokens)).clamp(min=1).to(tokens_in.dtype)
        mixed = torch.cat((tokens_in, parents, children / count[:, None]), dim=-1)
        return self.task_norm(tokens_in + self.tree(mixed))

    def protein(self, protein, device):
        residues = self.amino_acid(protein.amino_acids.to(device)) + self.geometry(protein.relative.to(device))
        a, b = protein.edges.to(device)
        interactions = self.edge(torch.cat((residues[a], residues[b], protein.interactions.to(device)), dim=-1))
        incoming = torch.zeros_like(residues).index_add(0, a, interactions)
        degree = torch.bincount(a, minlength=len(residues)).clamp(min=1).to(residues.dtype)
        return self.residue_norm(residues + incoming / degree[:, None]), interactions


class _CrossDirection(nn.Module):
    """Both controls use the same projection and normalization parameters."""

    def __init__(self, width, heads):
        super().__init__()
        self.q, self.k, self.v, self.output = (nn.Linear(width, width) for _ in range(4))
        self.norm = nn.LayerNorm(width)
        self.heads = heads
        self.head_width = width // heads

    def forward(self, query, source, bias, mode):
        q, k, v = self.q(query), self.k(source), self.v(source)
        if mode == "attention":
            q, k, v = (x.reshape(len(x), self.heads, self.head_width).transpose(0, 1) for x in (q, k, v))
            weights = (q @ k.transpose(1, 2)) / sqrt(self.head_width)
            gated = (weights + bias).softmax(dim=-1) @ v
            update = gated.transpose(0, 1).reshape(len(query), -1)
        else:
            update = torch.sigmoid(q + k.mean(0)) * v.mean(0)
        return self.norm(query + self.output(update))


class AlignmentModel(nn.Module):
    """Score compatible programs through attention, global fusion, or a task-blind control."""

    def __init__(self, width: int = 32, heads: int = 4, *, mode: str = "attention"):
        super().__init__()
        if not isinstance(width, int) or not isinstance(heads, int) or heads < 1 or width < heads or width % heads:
            raise ValueError("positive heads must divide alignment width")
        if mode not in {"attention", "pooled", "blind"}:
            raise ValueError(f"unknown task fusion mode {mode!r}")
        self.mode = mode
        self.encoder = _Encoder(width)
        self.task_reads = _CrossDirection(width, heads)
        self.protein_reads = _CrossDirection(width, heads)
        self.operator = nn.Embedding(len(OPERATORS) + 1, width)
        self.operand = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(4 * width + 10, width), nn.GELU(), nn.Linear(width, 1))
        self.anchor_scale = nn.Parameter(torch.ones(()))

    def forward(self, inputs: AlignmentInputs):
        device = self.operator.weight.device
        if not inputs.candidates:
            return torch.empty(0, device=device)
        residues, interaction_tokens = self.encoder.protein(inputs.protein, device)
        proteins = torch.cat((residues, interaction_tokens))
        if self.mode == "blind":
            tokens = self.encoder.kind.weight[:1] + self.encoder.role.weight[:1]
            anchors = residues.new_zeros((1, len(residues)))
        else:
            tokens = self.encoder.task(inputs.tokens, device)
            anchors = inputs.token_anchors.to(device)
        a, b = inputs.protein.edges.to(device)
        priors = torch.cat((anchors, (anchors[:, a] + anchors[:, b]) / 2), dim=1) * self.anchor_scale
        updated_task = self.task_reads(tokens, proteins, priors, self.mode)
        conditional = self.protein_reads(residues, updated_task, priors[:, :len(residues)].T, self.mode)

        support = inputs.candidate_support.to(device)
        operand_support = inputs.operand_support.to(device)
        present = inputs.operand_present.to(device)
        operand_features = operand_support @ conditional
        region_features = support @ conditional
        local_anchors = anchors.amax(0)
        anchor_overlap = operand_support @ local_anchors
        order = torch.linspace(0, 1, operand_features.shape[1], device=device).expand_as(anchor_overlap)
        key = updated_task.mean(0).expand_as(region_features)
        operand_inputs = torch.cat((operand_features, key[:, None].expand_as(operand_features),
                                    anchor_overlap[:, :, None], order[:, :, None]), dim=-1)
        operand_features = (self.operand(operand_inputs) * present[:, :, None]).sum(1)
        operand_features = operand_features / present.sum(1).clamp(min=1)[:, None]
        kind = self.operator(inputs.candidate_operators.to(device))
        record = torch.cat((region_features, operand_features, key, kind,
                            inputs.candidate_features.to(device), (support @ local_anchors)[:, None],
                            anchor_overlap.amax(1)[:, None]), dim=1)
        gains = self.head(record).squeeze(-1)
        return gains.masked_fill(~inputs.eligible.to(device), -torch.inf)


@dataclass(frozen=True)
class PhysicalProposal:
    mapping: MappingSpec
    candidate_index: int | None
    score: float | None
    operand_atoms: tuple[tuple[tuple[str, int, str], ...], ...]
    binding_sha256: str
    retained_frames: int


def _proposal(inputs, mapping, groups, index=None, score=None):
    protein = inputs.protein
    named = tuple(tuple(protein.named_atoms[i] for i in group) for group in groups)
    binding = sha256(repr((mapping.hash, protein.topology_sha256, named)).encode()).hexdigest()
    history_ns = (inputs.retained_frames - 1) * inputs.task.protocol.stride_ns
    provenance = dict(
        task_sha256=inputs.task.hash, topology_sha256=protein.topology_sha256,
        prefix_sha256=protein.prefix_sha256, binding_sha256=binding,
        retained_frames=inputs.retained_frames, retained_history_ns=history_ns,
        observed_frames=protein.observed_frames, operand_atom_indices=groups,
        operand_atoms=named, candidate_index=index, alignment_score=score,
    )
    return PhysicalProposal(replace(mapping, provenance=provenance), index, score, named,
                            binding, inputs.retained_frames)


@torch.no_grad()
def propose_alignment(model: AlignmentModel, inputs: AlignmentInputs, *, limit: int = 1):
    """Return the highest-scoring feasible mappings with ordered hard bindings."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    scores = model(inputs).detach().cpu().numpy()
    if not np.isfinite(scores[inputs.eligible.numpy()]).all():
        raise ValueError("alignment model returned a nonfinite score for a feasible candidate")
    choices, known = [], set()
    for i in np.argsort(-scores, kind="stable"):
        if not inputs.eligible[i]:
            break
        mapping = MappingSpec((Variable("z1", inputs.candidates[i].node),))
        if mapping.hash in known:
            continue
        choices.append(_proposal(inputs, mapping, inputs.operand_indices[i], int(i), float(scores[i])))
        known.add(mapping.hash)
        if len(choices) == limit:
            break
    return tuple(choices)


def direct_ast_mapping(inputs: AlignmentInputs):
    """Translate each scalar observable into a direct physical control mapping."""
    leaves = getattr(inputs.task, "leaves", (inputs.task,))
    variables = tuple(Variable(f"target_{i + 1}", task.observable) for i, task in enumerate(leaves))
    mapping = MappingSpec(variables)
    if not inputs.task.budget.allows(mapping, (inputs.retained_frames - 1) * inputs.task.protocol.stride_ns):
        raise ValueError("direct AST translation exceeds the task budget")
    return _proposal(inputs, mapping, inputs.task_operand_indices)
