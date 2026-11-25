"""Mass-moment decomposition for the gyration readout."""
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
