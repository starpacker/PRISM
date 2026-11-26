import torch

from scripts.train_atom_capacity import CapacityProbe


def test_position_dimensions_while_support_is_fixed():
    inputs = (
        torch.randn(2, 3, 40, 3),
        torch.full((2, 40), 2),
        torch.arange(40).expand(2, -1),
        torch.zeros((2, 40), dtype=torch.long),
        torch.tensor([4, 7]),
        torch.tensor([413., 450.]),
    )
    xyz, elem, *_ = inputs
    for coordinates in (8, 16, 32):
        model = CapacityProbe(8, coordinates)
        future, current, indices, history = model(
            *inputs, reference=xyz[:, 0], names=elem, exploration=0.
        )
        assert future.shape == (2, 8)
        assert current.shape == (2,)
        assert indices.shape == (2, 4, 8)
        assert history.shape == (2, 3, coordinates)
        (future.square().mean()+current.square().mean()).backward()
        assert model.router.keys[0].weight.grad is not None
