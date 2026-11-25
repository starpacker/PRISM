from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class MappingSpec:
    membership: tuple[tuple[int, ...], ...]
    source_masses: tuple[float, ...]

    def __post_init__(self):
        if (not self.membership or any(not unit for unit in self.membership)
                or sorted(i for unit in self.membership for i in unit) != list(range(len(self.source_masses)))
                or not np.isfinite(self.source_masses).all() or min(self.source_masses) <= 0):
            raise ValueError("mapping must partition positive-mass source units exactly once")
        for unit in self.membership:
            if unit != tuple(range(unit[0], unit[-1] + 1)):
                raise ValueError("mapping units must be contiguous")

    @classmethod
    def uniform(cls, masses, beads):
        if not 1 <= beads <= len(masses):
            raise ValueError("bead count outside allowable range")
        return cls(tuple(tuple(map(int, part)) for part in np.array_split(np.arange(len(masses)), beads)),
                   tuple(map(float, masses)))

    @property
    def K(self):
        return len(self.membership)

    @property
    def weights(self):
        matrix = np.zeros((self.K, len(self.source_masses)))
        masses = np.asarray(self.source_masses)
        for bead, members in enumerate(self.membership):
            matrix[bead, list(members)] = masses[list(members)] / masses[list(members)].sum()
        return matrix

    @property
    def masses(self):
        return np.array([sum(self.source_masses[i] for i in unit) for unit in self.membership])

    @property
    def mapping_hash(self):
        return sha256(repr((self.membership, self.source_masses)).encode()).hexdigest()

    def apply(self, xyz):
        return np.einsum("kr,...rd->...kd", self.weights, xyz)
