import numpy as np
import pytest


def test_mdcath_1ns_prefix_and_fine_noise_roll_up_to_original_grid():
    from scripts.v2_transfer_neural_mdcath import hold_three, innovations
    x=np.array([[1.,2.,3.]])
    np.testing.assert_array_equal(hold_three(x),[[1.]*10+[2.]*10+[3.]])
    with pytest.raises(ValueError):
        hold_three([[1.,2.]])
    a,b=innovations([("T11","prot",0,0,16)],20261128)
    assert a.shape==(1,32,10,1) and b.shape==(1,32,100,1)
    np.testing.assert_allclose(b.reshape(1,32,10,10).sum(axis=3)/np.sqrt(10.),a[...,0],atol=2e-15)
