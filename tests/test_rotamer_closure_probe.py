import numpy as np
from scripts import v2_probe_atlas_rotamer_closure as probe


def test_extra_packing_does_not_change_retained_state_or_split_current_from_previous_ema():
    angles=np.zeros((2,21))
    angles[:, -1]=np.pi/2
    own=np.zeros((2,21))
    swap=np.zeros((2,21))
    own[1,-1]=2.
    views=probe.views(angles,own,swap)
    np.testing.assert_allclose(views['retained'][0],[1,0,0,1],atol=1e-14)
    np.testing.assert_array_equal(views['retained'][0],views['retained'][1])
    np.testing.assert_array_equal(views['older'][0],views['older'][1])
    np.testing.assert_array_equal(views['other_distance'][0],views['other_distance'][1])
    assert np.any(views['local_distance'][0]!=views['local_distance'][1])
    assert views['older'].shape==views['local_distance'].shape
