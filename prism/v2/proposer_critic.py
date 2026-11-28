"""Task, geometry and closure estimates for interpretable physical proposal selection."""

from dataclasses import dataclass

import numpy as np

from prism.v2.operators import MappingSpec, Variable
from prism.v2.sidechain_proposer import expanded_bank, feature_rows

LOSS_WEIGHTS = np.array([.25, 1., .05], dtype=np.float32)


def training_components(raw):
    return np.stack((raw[..., 0], raw[..., 1], np.clip(raw[..., 2], 0., 5.)), axis=-1)


def composite(components):
    return components @ LOSS_WEIGHTS


def event_task(task):
    return task.prediction.type != "path"


@dataclass(frozen=True)
class ComponentProposer:
    mean: np.ndarray
    scale: np.ndarray
    component_scale: np.ndarray
    layers: tuple
    anchor_limit: int

    @classmethod
    def from_state(cls, state):
        mean, scale, components = [np.asarray(state[k], dtype=np.float32)
                                   for k in ("mean", "scale", "component_scale")]
        layers = tuple((np.asarray(layer["weight"], dtype=np.float32), np.asarray(layer["bias"], dtype=np.float32))
                       for layer in state["layers"])
        if (mean.ndim != 1 or scale.shape != mean.shape or np.any(scale <= 0)
                or components.shape != (2, 3) or np.any(components <= 0) or not layers):
            raise ValueError("invalid estimated-utility checkpoint")
        width = len(mean)
        for weight, bias in layers:
            if weight.ndim != 2 or weight.shape != (len(bias), width) or bias.ndim != 1:
                raise ValueError("invalid component network shape")
            width = len(bias)
        if width != 3 or not all(np.isfinite(a).all() for a in (mean, scale, components, *(v for layer in layers for v in layer))):
            raise ValueError("invalid component parameters")
        return cls(mean, scale, components, layers, int(state["anchor_limit"]))

    def estimates(self, rows, event, *, exact_geometry=True):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[-1] != len(self.mean) or not np.isfinite(rows).all():
            raise ValueError("invalid physical candidate features")
        x = np.clip((rows-self.mean)/self.scale, -12, 12)
        for i, (matrix, bias) in enumerate(self.layers):
            x = x @ matrix.T + bias
            if i+1 < len(self.layers):
                x = np.maximum(x, 0.)
        components = np.expm1(np.clip(x, 0., 12.)) * self.component_scale[int(event)]
        components[:, 2] = np.clip(components[:, 2], 0., 5.)
        if event:
            components[:, 1] = np.minimum(components[:, 1], 1.)
        if exact_geometry:
            components[rows[:, -1] > .5, 0] = 0.
        return components

    def propose(self, task, reference, observed, *, indirect_only=False):
        candidates = tuple(c for c in expanded_bank(reference, limit=self.anchor_limit)
            if task.budget.allows(MappingSpec((Variable("z1", c.node),)), 2*task.protocol.stride_ns))
        if observed.n_frames < 3 or not candidates:
            return None
        rows = feature_rows(task, reference, observed, candidates)
        measured = self.estimates(rows, event_task(task))
        costs = composite(measured)
        if indirect_only:
            costs[rows[:, -1] > .5] = np.inf
        if not np.isfinite(costs).any():
            return None
        index = int(costs.argmin())
        choice = candidates[index]
        return MappingSpec((Variable("z1", choice.node),), provenance=dict(
            atom_indices=choice.atoms, atoms=[(str(reference.chain_id[k]), int(reference.residue_index[k]),
                                               str(reference.atom_name[k])) for k in choice.atoms],
            program_name=choice.name, direct_observable=bool(rows[index, -1]),
            expected_geometry=float(measured[index, 0]), expected_future=float(measured[index, 1]),
            expected_positive_closure_gap=float(measured[index, 2]), retained_history=[3]))
