from dataclasses import replace

import numpy as np

from prism.v2.operators import Structure, execute
from prism.v2.region_proposer import candidate_bank
from prism.v2.taskspec import parse_task


def structure():
    xyz = np.random.default_rng(32).normal(size=(9, 5, 3))
    return Structure(xyz.reshape(1, -1, 3), np.full(45, 12.), np.repeat(np.arange(9), 5),
                     np.repeat("SER", 45), np.tile(["N", "CA", "C", "CB", "OG"], 9),
                     np.repeat("A", 45), np.tile(["N", "C", "C", "C", "O"], 9))


def test_sidechain_bank_preserves_legacy_indices_and_compiles_full_residue_coverage():
    from prism.v2.sidechain_proposer import expanded_bank, feature_rows

    ref = structure()
    observed = replace(ref, xyz_nm=np.repeat(ref.xyz_nm, 21, axis=0))
    base = candidate_bank(ref, limit=4)
    candidates = expanded_bank(ref, limit=4)
    assert candidates[:len(base)] == base
    torsions = [c for c in candidates if c.name == "sidechain_chi1"]
    assert len(torsions) == 9
    assert all(set(ref.atom_name[list(c.atoms)]) == {"N", "CA", "CB", "OG"} for c in torsions)
    assert any(c.name == "sidechain_packing" for c in candidates)
    assert all(np.isfinite(execute(c.node, observed)).all() for c in candidates)
    spec = parse_task(dict(observable=dict(op="torsion", a="A:2:N", b="A:2:CA", c="A:2:CB", d="A:2:OG"),
                           prediction=dict(type="path", unit="rad", horizon_ns=5),
                           protocol=dict(observed_history_ns=2, stride_ns=.1)))
    features = feature_rows(spec, ref, observed, candidates)
    assert features.shape[0] == len(candidates)
    assert sum(features[:, -1]) == 1
    assert features[candidates.index(torsions[2]), -1] == 1


def test_matched_ridge_learns_region_specific_gain_from_signed_differences():
    from prism.v2.sidechain_proposer import fit_region_ranker

    left = np.array([[0., 1.], [3., 0.]])
    right = np.array([[0., 0.], [3., 1.]])
    train = [(left, np.array([1., -1.]), 1.), (right, np.array([-1., 1.]), 1.)]
    counterfactual = [(left - right, np.array([2., -2.]), 1.)]
    fitted = fit_region_ranker(train, counterfactual, match_weight=.5)
    assert fitted.predict(left).argmax() == 0
    assert fitted.predict(right).argmax() == 1
