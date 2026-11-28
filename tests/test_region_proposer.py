from dataclasses import replace

import numpy as np
import pytest

from prism.v2.operators import Structure, execute
from prism.v2.taskspec import parse_task


def example():
    rng = np.random.default_rng(42)
    backbone = rng.normal(size=(15, 3, 3)).reshape(-1, 3)
    reference = Structure(backbone[None], np.full(45, 12.), np.repeat(np.arange(15), 3),
                          np.repeat("ALA", 45), np.tile(["N", "CA", "C"], 15),
                          np.repeat("A", 45), np.tile(["N", "C", "C"], 15))
    prefix = replace(reference, xyz_nm=backbone[None] + rng.normal(0., .01, (21, 45, 3)))
    task = parse_task(dict(observable=dict(op="distance", a="A:2:CA", b="A:5:CA", quantize=-1),
                           prediction=dict(type="path", unit="nm", horizon_ns=5),
                           protocol=dict(observed_history_ns=2, stride_ns=.1)))
    return reference, prefix, task


def test_executable_region_bank_and_spatial_query_are_rigid_motion_invariant():
    from prism.v2.region_proposer import candidate_bank, query_features

    reference, prefix, task = example()
    candidates = candidate_bank(reference, limit=8)
    assert {c.node.op for c in candidates} == {"distance", "torsion", "angle", "soft_contact"}
    assert len({c.node for c in candidates}) == len(candidates)
    assert any({2, 5}.isdisjoint(reference.residue_index[list(c.atoms)]) for c in candidates)
    assert all(np.isfinite(execute(c.node, prefix)).all() for c in candidates)
    original = query_features(task, reference, prefix, candidates)
    rotated = lambda s: replace(s, xyz_nm=s.xyz_nm[..., [1, 2, 0]] + [1., 2., -3.])
    other = candidate_bank(rotated(reference), limit=8)
    assert [c.node for c in other] == [c.node for c in candidates]
    assert query_features(task, rotated(reference), rotated(prefix), other) == pytest.approx(original, abs=1e-10)


def test_task_features_change_on_region_swap_and_reject_excess_observed_frames():
    from prism.v2.region_proposer import candidate_bank, query_features

    reference, prefix, task = example()
    candidates = candidate_bank(reference, limit=8)
    alternative = parse_task(dict(task.raw, observable=dict(op="distance", a="A:10:CA", b="A:12:CA",
                                                           quantize=-1)))
    assert not np.array_equal(query_features(task, reference, prefix, candidates),
                              query_features(alternative, reference, prefix, candidates))
    extra = replace(prefix, xyz_nm=np.repeat(prefix.xyz_nm, 2, axis=0))
    with pytest.raises(ValueError, match="observ"):
        query_features(task, reference, extra, candidates)


def test_conditional_probe_detects_an_omitted_predictive_coordinate():
    from prism.v2.proposer_probes import closure_gain

    rng = np.random.default_rng(8)
    driver = rng.normal(size=800)
    latent = np.r_[0., driver[:-1]] + rng.normal(scale=.05, size=800)
    encoded = np.zeros((2, 800, 2))
    encoded[0, :, 0] = latent
    encoded[1, :, 0] = driver
    gain = closure_gain(encoded, [1, 1], np.arange(30, 330), np.arange(430, 760),
                        [0, 1])
    assert gain[0] > 1.
    assert abs(gain[1]) < .05


def test_registered_task_factory_accepts_numpy_topology_counts(tmp_path):
    from scripts.v2_train_region_proposer import protocols, task_list

    registered = task_list(tmp_path, {"queries": []}, np.int64(60), protocols())
    family, task = next(registered)
    assert family == "T01"
    assert task.raw["observable"]["a"]["select"]["residues"] == [11]
