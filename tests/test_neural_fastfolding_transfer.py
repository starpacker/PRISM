import numpy as np
import pytest


def test_hold_uses_only_previous_real_frame_and_keeps_the_last_observation():
    from scripts.v2_transfer_neural_fastfolding import hold_prefix, read_native_leads

    x = np.arange(22.).reshape(2,11)+1
    dense = hold_prefix(x)
    np.testing.assert_array_equal(dense[:,::2],x)
    np.testing.assert_array_equal(dense[:,1::2],x[:,:-1])
    y = np.arange(1,161)[None,None]
    np.testing.assert_array_equal(read_native_leads(y)[0,0],np.arange(2,161,2))
    with pytest.raises(ValueError):
        hold_prefix(np.zeros((1,11)))
    with pytest.raises(ValueError):
        read_native_leads(y[:,:,:-1])


def test_fine_innovations_preserve_registered_coarse_increments_and_identity():
    from hashlib import sha256
    from scripts.v2_transfer_neural_fastfolding import fine_innovations

    pairs = [("T01/probe",0),("T01/probe",1)]
    x = fine_innovations(pairs,20261128)
    assert x.shape==(2,32,160,1)
    np.testing.assert_array_equal(fine_innovations(pairs[::-1],20261128),x[::-1])
    for j, (case, target) in enumerate(pairs):
        key = int.from_bytes(sha256(f"{case}:{target}".encode()).digest()[:4],"little")
        expected = np.random.default_rng([20261128,key]).normal(size=(32,80,1))
        np.testing.assert_allclose((x[j,:,::2]+x[j,:,1::2])/np.sqrt(2.),expected,atol=1e-14,rtol=0)
