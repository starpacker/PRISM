import numpy as np
from scripts import v2_audit_atlas_candidate_potential as oracle
from scripts import v2_benchmark_atlas_context as trial


def test_held_seed_ties_score_the_expected_loss_over_all_tied_winners():
    # Other draws 1 and 2 tie both alternatives exactly for held draw 0.
    bank = np.array([[0.9, 0.2, 0.4], [0.1, 0.4, 0.2]])
    out = oracle.oracle_scores(bank[None])
    assert np.isclose(out["held_seed_scores"][0, 0], .5)
    assert out["held_mask"][0,:,0].tolist() == [True, True]
    permuted = oracle.oracle_scores(bank[::-1][None])
    np.testing.assert_allclose(out["held_seed_scores"], permuted["held_seed_scores"])
    np.testing.assert_allclose(out["full_mean"], permuted["full_mean"])


def test_distinct_winner_reproduces_existing_held_seed_reference_including_stop():
    bank = np.array([[[.8, .9, .7], [.2, .1, .3], [.4, .6, .5]],
                     [[.12,.12,.12], [.3,.4,.5], [.7,.7,.7]]])
    result = oracle.oracle_scores(bank)
    ref = trial.held_seed_oracle(bank, np.array([-1,0,1]))
    np.testing.assert_array_equal(result["held_seed_scores"].mean(axis=-1), ref)
    np.testing.assert_array_equal(result["full_mask"][:,0], [False, True])
