"""Mass-moment decomposition for the gyration readout."""
from dataclasses import dataclass
import numpy as np

from prism.geometry import radius_of_gyration


def gyration_decomposition(atom_xyz, atom_mass, atom_to_residue, mapping, residue_xyz):
    """Return between-bead and within-bead contributions to squared radius in nm²."""
    centers = mapping.apply(residue_xyz)
    member = np.empty(len(mapping.source_masses), dtype=np.intp)
    for index, unit in enumerate(mapping.membership):
        member[list(unit)] = index
    atom_centers = centers[..., member[atom_to_residue], :]
    internal = np.average(np.sum((atom_xyz - atom_centers)**2, axis=-1), weights=atom_mass, axis=-1)
    return radius_of_gyration(centers, mapping.masses)**2, internal




@dataclass(frozen=True)
class MomentDynamics:
    """Positive scalar state conditioned on predicted coarse geometry and its own history."""
    coefficients: np.ndarray
    residual_scale: float
    history: int

    @classmethod
    def fit(cls, trajectories, history, ridge=1e-4):
        x, y = [], []
        for between, internal in trajectories:
            if len(internal) <= history or np.min(internal) <= 0.:
                raise ValueError("moment model requires positive training samples and sufficient history")
            target = np.log(internal)
            past = np.lib.stride_tricks.sliding_window_view(target[:-1], history)
            x.append(np.column_stack((np.ones(len(past)), between[history:], past)))
            y.append(target[history:])
        design, target = np.concatenate(x), np.concatenate(y)
        gram = design.T @ design / len(target)
        penalty = np.eye(len(gram)) * ridge
        penalty[0, 0] = 0
        weights = np.linalg.solve(gram + penalty, design.T @ target / len(target))
        sd = np.std(target - design @ weights)
        return cls(weights, float(sd), history)

    def generate(self, initial, between, seed):
        initial, between = np.asarray(initial), np.asarray(between)
        if initial.shape != (self.history,) or (initial <= 0).any() or between.ndim != 2:
            raise ValueError("invalid initial or generated gyration states")
        rng = np.random.default_rng(seed)
        p = np.broadcast_to(np.log(initial), (len(between), len(initial))).copy()
        result = np.empty_like(between, dtype=float)
        for index in range(between.shape[1]):
            t = (self.coefficients[0] + self.coefficients[1] * between[:, index]
                 + p @ self.coefficients[2:] + self.residual_scale * rng.normal(size=len(p)))
            result[:, index] = np.exp(t)
            p[:, :-1] = p[:, 1:]
            p[:, -1] = t
        return result
