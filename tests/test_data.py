from pathlib import Path

import numpy as np
import pytest

from prism.data import inspect_atlas, inspect_mdcath, read_sample

BASE = Path("/liuyutian/protein_jepa/datasets")


def test_real_atlas_frame_times_and_atom_count():
    pdb = BASE / "ATLAS/1bx7_A/1bx7_A.pdb"
    if not pdb.is_file():
        pytest.skip("local ATLAS unavailable")
    replica = inspect_atlas(pdb, 1)
    sample = read_sample(replica, [0, 10, 10000])
    assert replica.n_frames == 10001
    assert replica.n_atoms == sample.xyz_nm.shape[1] == 783
    np.testing.assert_allclose(sample.time_ns, [0, 0.1, 100])
    assert np.isfinite(sample.xyz_nm).all()


def test_real_mdcath_coords_and_force_units():
    path = BASE / "mdCATH/repo/data/mdcath_dataset_12asA00.h5"
    if not path.is_file():
        pytest.skip("local mdCATH unavailable")
    replica = inspect_mdcath(path, 320, 0)
    sample = read_sample(replica, [0, 3])
    assert replica.force_aligned
    np.testing.assert_allclose(sample.time_ns, [0, 3])
    np.testing.assert_allclose(sample.xyz_nm[0, 0], [4.671, 3.182, 1.495], atol=1e-5)
    assert replica.force_unit == "kcal/mol/Angstrom"
    assert len(replica.sequence) == replica.n_residues


def test_reject_unsorted_frames():
    pdb = BASE / "ATLAS/1bx7_A/1bx7_A.pdb"
    if not pdb.is_file():
        pytest.skip("local ATLAS unavailable")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_sample(inspect_atlas(pdb, 1), [3, 1])


def test_mdcath_insertion_codes_preserve_residue_and_psf_identity():
    from prism.data import atom_metadata
    from prism.geometry import maximum_bond_nm

    path = BASE / "mdCATH/repo/data/mdcath_dataset_1hpgA02.h5"
    if not path.is_file():
        pytest.skip("local mdCATH unavailable")
    replica = inspect_mdcath(path, 320, 0)
    mass, residue_ids, pairs = atom_metadata(replica)
    assert replica.n_residues == 99
    assert residue_ids[-1] == 98
    assert len(mass) == replica.n_atoms
    assert maximum_bond_nm(read_sample(replica, [0]).xyz_nm, pairs) < .30
