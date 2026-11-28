import numpy as np
import pytest
import torch

from prism.v2 import neural_memory as nm


def make_model(memory):
    return nm.TypedScalarMemory([.6, .3, .1], [.2, .4, .8], .5, memory=memory).double()


def test_zero_residual_reproduces_registered_shared_drift_and_typed_noise():
    model = make_model(True)
    h = torch.tensor([[1., 2., 3.], [1., 2., 3.]], dtype=torch.double)
    eps = torch.tensor([[[1., 0.]], [[1., 0.]]], dtype=torch.double)
    paths = model.rollout(h, torch.tensor([0, 2]), eps).detach().numpy()
    # Before the first forecast, the previous-frame EMA is 1.5.
    np.testing.assert_allclose(paths[:, 0], [[2.1, 2.08], [2.7, 2.26]], atol=1e-7)


def test_markov_ablation_has_no_earlier_prefix_dependence_and_unused_noise_cannot_change_past():
    h = torch.tensor([[5., 2., 1.], [-5., -2., 1.]], dtype=torch.double)
    tags = torch.tensor([0, 0])
    noise = torch.zeros((2, 1, 3), dtype=torch.double)
    model = make_model(False)
    baseline = model.rollout(h, tags, noise)
    assert torch.equal(baseline[0], baseline[1])
    noise[:, :, 2] = 2.
    changed = model.rollout(h, tags, noise)
    assert torch.equal(baseline[:, :, :2], changed[:, :, :2])
    assert not torch.equal(baseline[:, :, 2], changed[:, :, 2])
    with pytest.raises(ValueError, match="type"):
        model.rollout(h, torch.tensor([0, 3]), noise)


def test_physical_deployment_matches_tensor_free_rollout_for_angle_and_per_protein_rg():
    torch.manual_seed(91)
    model = make_model(True)
    # Exercise nonzero learned drift and scale corrections, not just the linear initialization.
    with torch.no_grad():
        model.residual[-1].weight.normal_(0, .1)
    norms = {"T11": {"location": [-.01], "scale": [.7]}, "T03": {"location": [.1, -.1], "scale": [.8, .9]}}
    rng = np.random.default_rng(22)
    scales = np.array([1.6, 3.1])
    for family, d, tag in (("T11", 1, 2), ("T03", 2, 0)):
        h = rng.uniform(.5, 2.1, size=(2, 21))
        noise = rng.normal(size=(2, 4, 3, d))
        physical = scales if family == "T11" else np.ones(2)
        out = nm.generate_physical(model, family, h, noise, norms, physical)
        inner = np.log(h / physical[:, None])[..., None] if d == 1 else np.stack((np.sin(h), np.cos(h)), axis=-1)
        location = np.array(norms[family]["location"])
        scale = np.array(norms[family]["scale"])
        z = (inner-location)/scale
        hz = torch.from_numpy(z.transpose(0, 2, 1).reshape(2*d, 21))
        nz = torch.from_numpy(noise.transpose(0, 3, 1, 2).reshape(2*d, 4, 3))
        pred = model.rollout(hz, torch.full((2*d,), tag), nz).detach().numpy()
        expected = pred.reshape(2, d, 4, 3).transpose(0, 2, 3, 1) * scale + location
        decoded = np.exp(expected[..., 0])*physical[:, None, None] if d == 1 else np.arctan2(expected[..., 0], expected[..., 1])
        np.testing.assert_allclose(out, decoded, atol=1e-12, rtol=1e-12)
