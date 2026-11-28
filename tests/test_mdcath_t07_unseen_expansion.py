import numpy as np
import pytest

from scripts import v2_mdcath_t07_unseen_expansion as expansion


def test_cohort_is_order_invariant_excludes_shared_cluster_and_accession():
    def row(name, cluster, role='validation', length=100):
        return dict(dataset='mdCATH', system=name, cluster=cluster, split=role, n_residues=length)

    rows = [row('1abcA00', 'a'), row('1abcB01', 'b'), row('2abcA00', 'b'), row('3abcA00', 'c'),
            row('4abcA00', 'd'), row('5abcA00', 'excluded'), row('6abcA00', 'f', 'test'),
            row('7abcA00', 'g', length=301)]
    chosen = expansion.choose_domains(rows, {'excluded'}, {'4abc'}, 2)
    assert chosen == expansion.choose_domains(reversed(rows), {'excluded'}, {'4abc'}, 2)
    assert len({r['cluster'] for r in chosen}) == len({r['system'][:4] for r in chosen}) == 2
    assert not {r['system'] for r in chosen} & {'4abcA00','5abcA00','6abcA00','7abcA00'}
    with pytest.raises(ValueError):
        expansion.choose_domains(rows, {'excluded'}, {'4abc'}, 4)


def test_prefix_reader_requests_only_eligible_clock_indices():
    class DSSP:
        shape = (74, 5)

        def __getitem__(self, indices):
            np.testing.assert_array_equal(indices, [0, 1, 2, 34, 35, 36])
            return np.full((len(indices), 5), b'H', dtype='S1')

    starts, positions, dssp = expansion.prefix_frames(DSSP(), [2, 36, 68], 3, 16, 101)
    assert starts.tolist() == [2, 36]
    assert positions.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert dssp.shape == (6, 5)
