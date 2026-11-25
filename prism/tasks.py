from dataclasses import dataclass

import numpy as np

from prism.geometry import radius_of_gyration


@dataclass(frozen=True)
class Budget:
    max_beads: int
    max_history: int
    max_coordinate_scalars: int | None = None

    def allows(self, beads, history):
        cap = self.max_coordinate_scalars
        return (1 <= beads <= self.max_beads and 1 <= history <= self.max_history
                and (cap is None or 3 * beads * history <= cap))


@dataclass(frozen=True)
class TaskSpec:
    name: str
    operator: str
    pairs: tuple[tuple[int, int], ...]
    horizon_ns: float
    threshold_nm: float
    budget: Budget | None = None


def reference_tasks(centers, horizon_ns, threshold_nm, sequence_separation):
    """Freeze targets from static geometry and keep both ends of the sequence represented."""
    n = len(centers)
    i, j = np.triu_indices(n, k=sequence_separation)
    distances = np.linalg.norm(centers[i] - centers[j], axis=-1)
    candidates = [(float(d), int(a), int(b)) for d, a, b in zip(distances, i, j, strict=True)
                  if d < threshold_nm]
    tasks = [TaskSpec("Q1", "radius_of_gyration", (), horizon_ns, threshold_nm)]
    for side in (0, 1):
        region = [(d, a, b) for d, a, b in candidates if int(a + b >= n - 1) == side]
        if not region:
            continue
        _, a, b = min(region, key=lambda v: (abs(v[0] - threshold_nm), v[1:]))
        tasks.append(TaskSpec(f"Q2.{side}", "pair_distance", ((a, b),), horizon_ns, threshold_nm))
        tasks.append(TaskSpec(f"Q3.{side}", "contact_fraction", tuple((a, b) for _, a, b in region),
                              horizon_ns, threshold_nm))
    return tasks


def observe(task, atom_xyz, atom_masses, residue_xyz):
    if task.operator == "radius_of_gyration":
        return radius_of_gyration(atom_xyz, atom_masses)
    i, j = np.array(task.pairs).T
    d = np.linalg.norm(residue_xyz[..., i, :] - residue_xyz[..., j, :], axis=-1)
    if task.operator == "pair_distance":
        return d[..., 0]
    if task.operator == "contact":
        return d[..., 0] < task.threshold_nm
    if task.operator == "contact_fraction":
        return np.mean(d < task.threshold_nm, axis=-1)
    raise ValueError(f"unknown operator: {task.operator}")
