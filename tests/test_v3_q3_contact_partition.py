import numpy as np

from prism.v3.q3_contact_partition import bind_partitions, concentration, generate_partition
from prism.v3.q3_fourth_state import fit_fourth


def test_equal_size_swap_is_disjoint_and_binding_is_reproducible():
    rng = np.random.default_rng(4)
    centers = rng.normal(size=(8, 3))
    pairs = np.column_stack(np.triu_indices(len(centers), k=1))
    groups = bind_partitions(centers, pairs, cutoff=.8)
    assert groups == bind_partitions(centers, pairs, cutoff=.8)
    for choices in groups.values():
        assert len(choices["native"]) == len(choices["swap"]) == len(pairs) // 4
        assert not set(choices["native"]) & set(choices["swap"])


def test_additive_counts_obey_capacities_and_causal_replay():
    total_edges, selected_edges = 23, 6
    t = np.arange(200)
    selected = np.rint(3 + 2 * np.sin(t / 7)).astype(int)
    complement = np.rint(12 + 4 * np.cos(t / 8)).astype(int)
    target = selected + complement
    model = fit_fourth([(target / total_edges, total_edges,
                         concentration(target, selected, total_edges, selected_edges))],
                       "contact_partition", width=21, dt=.1, half=(.3, .7), medium=.45)
    prefix = target[None, :21] / total_edges
    argument = (model, prefix, total_edges, selected_edges, selected[20:21])
    innovations = np.random.default_rng(85).normal(size=(1, 9, 30, 2)) * 4
    total, subgroup, clips = generate_partition(*argument, innovations)
    assert np.all(subgroup <= selected_edges)
    assert np.all(total.astype(int) - subgroup >= 0)
    assert np.all(total.astype(int) - subgroup <= total_edges - selected_edges)
    assert clips > 0
    leads = generate_partition(*argument, innovations[:, :, :11])
    np.testing.assert_array_equal(leads[0], total[:, :, :11])
    np.testing.assert_array_equal(leads[1], subgroup[:, :, :11])
