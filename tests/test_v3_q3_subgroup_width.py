import numpy as np

from prism.v3 import q3_subgroup_width as width
from prism.v3.q3_proposer import candidate_bank


def test_width_actions_preserve_registered_quarter_controls():
    rng = np.random.default_rng(561)
    static = rng.uniform(0., 1., (9, 3))
    history = static[None] + rng.normal(0., .11, (21, 9, 3))
    edges = np.column_stack(np.triu_indices(9, 1))
    controls, _ = candidate_bank(static, history, edges, .8)
    roles, context = width.bind(static, history, edges, .8)
    for family in ('boundary', 'toggling'):
        assert roles[f'{family}_4'].tolist() == controls[family]
        for n, bigger in [(8, 4), (4, 2)]:
            assert set(roles[f'{family}_{n}']) < set(roles[f'{family}_{bigger}'])
    assert len(roles['adaptive']) == len(roles['swap'])
    assert not set(roles['adaptive']) & set(roles['swap'])
    assert np.isfinite(context).all()


def test_no_observed_transitions_returns_quarter_width():
    static = np.arange(30).reshape(10, 3) * .02
    edges = np.column_stack(np.triu_indices(10, 1))
    roles, _ = width.bind(static, np.repeat(static[None], 21, axis=0), edges, .8)
    np.testing.assert_array_equal(roles['adaptive'], roles['toggling_4'])
