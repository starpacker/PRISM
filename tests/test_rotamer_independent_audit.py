import numpy as np
from scripts import v2_audit_atlas_rotamer_native as audit


def test_opposite_sign_pi_angles_share_the_trans_core_and_isolated_excursion_does_not_count():
    angles = np.deg2rad([-180,179,-135,105,106,-14,15,45,315,555])
    assert audit.basins(angles).tolist() == [2,2,2,1,-1,-1,1,1,0,2]
    assert audit.first_entry([1,-1,1,2,1,1], 0) == 5
    assert audit.first_entry([0]*48+[1,1], 0) == 49
    assert audit.first_entry([0]*49+[1], 0) is None


def test_signed_dihedral_by_projection_obeys_orientation_and_scale():
    frames = np.array([[[0,1,0],[0,0,0],[1,0,0],[1,0,1]],
                       [[0,1,0],[0,0,0],[1,0,0],[1,0,-1]]], dtype=float)
    np.testing.assert_allclose(audit.projected_dihedral(frames), [np.pi/2,-np.pi/2])
    np.testing.assert_allclose(audit.projected_dihedral(frames*10), [np.pi/2,-np.pi/2])
