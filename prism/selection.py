"""Predict task risk over a legal candidate bank, then apply a hard budget."""
from dataclasses import dataclass

import numpy as np

from prism.tasks import Budget, TaskSpec


@dataclass(frozen=True)
class Candidate:
    mapping: object
    history: int
    kind: str

    @property
    def coordinate_scalars(self):
        return 3 * self.mapping.K * self.history


def features(candidate, task, reference, dt_ns):
    mapping, h = candidate.mapping, candidate.history
    widths = np.array([len(unit) for unit in mapping.membership])
    member = np.zeros(len(reference), dtype=int)
    for index, unit in enumerate(mapping.membership):
        member[list(unit)] = index
    if task.pairs:
        pairs = np.asarray(task.pairs)
        endpoints = member[pairs]
        physical = np.linalg.norm(reference[pairs[:, 0]] - reference[pairs[:, 1]], axis=-1)
        projected = mapping.apply(reference)
        coarse = np.linalg.norm(projected[endpoints[:, 0]] - projected[endpoints[:, 1]], axis=-1)
        geometry = [np.mean(endpoints[:, 0] == endpoints[:, 1]), widths[endpoints].mean() / len(reference),
                    np.mean(abs(coarse - physical)), np.mean(abs(pairs[:, 0] - pairs[:, 1])) / len(reference)]
    else:
        geometry = [0., widths.mean() / len(reference), widths.std() / len(reference), 0.]
    return [len(reference), mapping.K, mapping.K / len(reference), h, (h - 1) * dt_ns, dt_ns,
            task.horizon_ns, task.threshold_nm, widths.std() / widths.mean(),
            *[float(task.operator == op) for op in ("radius_of_gyration", "pair_distance", "contact", "contact_fraction")],
            *map(float, geometry)]


def choose(candidates, scores, budget: Budget, method, universal=None):
    valid = [i for i, c in enumerate(candidates) if budget.allows(c.mapping.K, c.history)
             and np.isfinite(scores[i])]
    if not valid:
        raise ValueError("no candidate meets the hard budget and score requirements")

    def best(rows, objective):
        return min(rows, key=lambda i: (objective[i], candidates[i].coordinate_scalars,
                                        candidates[i].mapping.mapping_hash))

    uniform = [i for i in valid if candidates[i].kind == "uniform"]
    if method == "joint":
        return best(valid, scores)
    if method == "fixed":
        return best([i for i in uniform if candidates[i].history == 1], universal)
    if method == "universal":
        return best(valid, universal)
    if method == "space_only":
        fixed_history = candidates[best(uniform, universal)].history
        return best([i for i in valid if candidates[i].history == fixed_history], scores)
    if method == "time_only":
        fixed_mapping = candidates[best(uniform, universal)].mapping.mapping_hash
        return best([i for i in valid if candidates[i].mapping.mapping_hash == fixed_mapping], scores)
    if method == "space_then_time":
        first = best([i for i in valid if candidates[i].history == 1], scores)
        return best([i for i in valid if candidates[i].mapping.mapping_hash == candidates[first].mapping.mapping_hash], scores)
    if method == "time_then_space":
        first = best(uniform, scores)
        return best([i for i in valid if candidates[i].history == candidates[first].history], scores)
    raise ValueError(f"unknown selection method: {method}")
