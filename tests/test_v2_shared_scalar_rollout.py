import numpy as np
import pytest

from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_benchmark_atlas_shared_kernel as bench


def test_shared_scalar_recurrence_uses_identical_weights_for_each_token():
    rng = np.random.default_rng(30488)
    histories = rng.normal(size=(90, 4, 1))
    model = StreamingMemory.fit(histories, rng.normal(size=(90, 1, 1)), half_life_ns=1, stride_ns=.1)
    h = rng.normal(size=(2, 4, 2))
    noise = rng.normal(size=(2, 3, 7, 2))
    location, scale = np.array([.3, -.2]), np.array([2., .8])
    together = bench.rollout(model, h, noise, location, scale)
    for i in range(2):
        expected = model.generate_batch((h[..., i:i+1]-location[i])/scale[i], noise[..., i:i+1])
        np.testing.assert_allclose(together[...,i:i+1], expected*scale[i]+location[i], atol=1e-14)
    perm = [1, 0]
    shifted = bench.rollout(model, h[...,perm], noise[...,perm], location[perm], scale[perm])
    np.testing.assert_allclose(shifted, together[...,perm], atol=1e-14)
    with pytest.raises(ValueError):
        bench.rollout(model, np.concatenate((h,h), axis=1), noise, location, scale)


def test_noise_transfer_preserves_drift_and_uses_donor_physical_variance():
    from dataclasses import replace
    from scripts import v2_benchmark_atlas_shared_noise as noise_trial
    rng = np.random.default_rng(29444)
    x = rng.normal(size=(24, 4, 1))
    base = StreamingMemory.fit(x, x[:, -1:], half_life_ns=1, stride_ns=.1)
    donor = replace(base, transition=replace(base.transition, mean=np.array([4.]), scale=np.array([8.]),
                                             noise=np.array([[-.5]])))
    transferred = noise_trial.transfer_noise(base, donor)
    quiet = np.zeros((len(x), 1, 4, 1))
    np.testing.assert_array_equal(transferred.generate_batch(x,quiet), base.generate_batch(x,quiet))
    increments = transferred.generate_batch(x,np.ones_like(quiet))[:,0,0] - transferred.generate_batch(x,quiet)[:,0,0]
    np.testing.assert_allclose(np.abs(increments), 4.)
