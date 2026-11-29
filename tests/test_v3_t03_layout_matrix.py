import numpy as np
import pytest

from prism.v3 import t03_layout_matrix as matrix


def test_model_replays_both_exact_four_scalar_layouts():
    rng = np.random.default_rng(4)
    slots = rng.uniform(-np.pi, np.pi, size=(240, 4))
    anchor = np.broadcast_to([1.1, 0.6], (240, 2))
    draws = rng.standard_normal((2, 4, 9, 4))
    for kind in (None, "distance"):
        state = slots.copy()
        if kind:
            state[:, 0] = rng.uniform(0.3, 1.1, len(state))
        following = np.column_stack((slots[:, -1] + rng.normal(0, .4, len(state)), state[:, 0]))[:, :1 + bool(kind)]
        model = matrix.fit(kind, state, anchor, following)
        for kernel in ("var", "core"):
            paths = matrix.generate(kernel, model, kind, state[:2], anchor[:2], draws)
            assert paths.shape == (2, 4, 9, 1 + bool(kind))
            np.testing.assert_array_equal(
                matrix.generate(kernel, model, kind, state[:2], anchor[:2], draws), paths)
            assert np.all(np.abs(paths[..., 0]) <= np.pi)
            if kind:
                assert (paths[..., 1] > 0).all()
        with pytest.raises(ValueError, match="four"):
            matrix.generate("var", model, kind, state[:2, :3], anchor[:2], draws)


def test_matched_region_retains_nonlocal_geometry_and_rejects_missing_match():
    xyz = np.array([[10., 0., 0.], [9., 0., 0.], [.5, 0., 0.],
                    [0., 0., 0.], [.4, 0., 0.], [.4, 0., 0.],
                    [.4, 0., 0.], [.45, 0., 0.], [0., .48, 0.]])
    assert matrix.packing_partners(xyz, 3, .05) == (7, 8)
    assert matrix.packing_partners(xyz, 3, .01) == (7, None)
