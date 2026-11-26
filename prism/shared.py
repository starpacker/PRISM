"""A shared, finite-history, mapping-aware equivariant stochastic transition."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


@dataclass(frozen=True)
class CoarseGraph:
    reference: np.ndarray
    masses: np.ndarray
    neighbors: np.ndarray
    rest_lengths: np.ndarray

    @classmethod
    def build(cls, reference, masses, degree=4):
        reference, masses = np.asarray(reference), np.asarray(masses)
        distances = np.linalg.norm(reference[:, None, :] - reference[None, :, :], axis=-1)
        order = distances.copy()
        np.fill_diagonal(order, np.inf)
        neighbors = np.argsort(order, axis=-1, kind="stable")[:, :min(degree, len(reference) - 1)]
        rest = np.take_along_axis(distances, neighbors, axis=-1)
        return cls(reference, masses, neighbors, np.maximum(rest, 1e-6))

    @property
    def mass_ratio(self):
        return self.masses / self.masses.mean()


def vector_features(history, graph, dt_ns, *, expanded=False):
    current = history[:, -1]
    center = np.average(current, axis=-2, weights=graph.masses)
    radial = current - center[:, None, :]
    relative = current[:, graph.neighbors] - current[:, :, None]
    distance = np.linalg.norm(relative, axis=-1)
    distortion = np.clip((distance - graph.rest_lengths) / graph.rest_lengths, -2., 2.)
    strain = (relative * distortion[..., None]).mean(axis=-2)
    if history.shape[1] == 1:
        velocity = np.zeros_like(current)
        slow = velocity
    else:
        velocity = current - history[:, -2]
        slow = (current - history[:, 0]) / (history.shape[1] - 1)
    mass = graph.mass_ratio[None, :, None]
    scale = dt_ns / .1
    neighbor_velocity = velocity[:, graph.neighbors].mean(axis=-2)
    features = [radial * scale, strain * scale, strain * scale / mass, velocity, slow,
                neighbor_velocity, radial * (mass - 1) * scale]
    if expanded:
        tension = np.maximum(distortion, 0.)
        local_deformation = np.abs(distortion).mean(axis=-1, keepdims=True)
        radius = np.linalg.norm(radial, axis=-1, keepdims=True)
        radius = radius / (radius.mean(axis=1, keepdims=True) + 1e-8)
        features.extend([
            (relative * tension[..., None]).mean(axis=-2) * scale,
            (relative * distortion[..., None]**2).mean(axis=-2) * scale,
            radial * radius * scale, strain * local_deformation * scale,
            velocity * local_deformation, slow * local_deformation,
            (velocity - neighbor_velocity) / mass, radial * local_deformation * scale,
        ])
    return np.stack(features, axis=-2)


class TransitionFit:
    """Accumulate equal-weight trajectory fit statistics across maps and histories."""

    def __init__(self, *, expanded=False):
        self.expanded = expanded
        self.dimension = 15 if expanded else 7
        self.gram = np.zeros((self.dimension, self.dimension))
        self.cross = np.zeros(self.dimension)
        self.target_square = 0.
        self.count = 0

    def add(self, xyz, graph, history, dt_ns, stride=3):
        start = np.arange(0, len(xyz) - history, stride)
        index = start[:, None] + np.arange(history)[None, :]
        x = vector_features(xyz[index], graph, dt_ns, expanded=self.expanded)
        x = x.transpose(0, 1, 3, 2).reshape(-1, self.dimension)
        target = (xyz[start + history] - xyz[start + history - 1]).reshape(-1)
        self.gram += x.T @ x / len(x)
        self.cross += x.T @ target / len(x)
        self.target_square += target @ target / len(x)
        self.count += 1

    def finalize(self, ridge):
        matrix = self.gram / self.count
        rhs = self.cross / self.count
        weights = solve(matrix + ridge * np.eye(len(matrix)), rhs, assume_a="pos")
        mse = self.target_square / self.count - 2 * (rhs @ weights) + weights @ matrix @ weights
        return weights, np.sqrt(max(1e-12, mse))


@dataclass(frozen=True)
class SharedTransition:
    graph: CoarseGraph
    history: int
    dt_ns: float
    weights: np.ndarray
    noise: float
    expanded: bool = False

    @property
    def mean(self):
        return self.graph.reference

    def step(self, queue, rng):
        proposal = np.einsum("bkfd,f->bkd", vector_features(queue, self.graph, self.dt_ns, expanded=self.expanded), self.weights)
        random = rng.normal(size=proposal.shape) * self.noise / np.sqrt(self.graph.mass_ratio[None, :, None])
        delta = proposal + random
        delta -= np.average(delta, axis=-2, weights=self.graph.masses)[:, None, :]
        return queue[:, -1] + delta
