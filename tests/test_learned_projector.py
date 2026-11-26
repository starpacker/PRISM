import numpy as np
import pytest
import torch

from prism.learned_geometry import Geometry, Task
from prism.learned_model import Projector, SharedGLE


def test_dsl_round_trip_and_validation():
    task = Task.parse({"op": "distance", "atoms": [0, 2], "steps": 5, "threshold": 0.8})
    assert task.to_dict() == {"op": "distance", "atoms": [0, 2], "steps": 5, "threshold": 0.8}
    with pytest.raises(ValueError):
        Task.parse({"op": "distance", "atoms": [0, 0], "steps": 5})


def test_geometry_is_rigid_motion_invariant():
    xyz = np.random.default_rng(42).normal(size=(3, 5, 3))
    for geom in (Geometry("distance", (0, 2)), Geometry("torsion", (0, 1, 2, 3)), Geometry("radius", tuple(range(5)))):
        assert np.allclose(geom.evaluate(xyz), geom.evaluate(xyz[..., [1, 2, 0]] + 8))


def test_projection_reuses_sources_and_budget():
    model = Projector(12, slots=3)
    traits = torch.randn(2, 8, 12)
    values = torch.randn(2, 6, 8, 2)
    weights, indices = model.select(traits)
    state = model.project(values, weights)
    assert state.shape == (2, 6, 3, 2)
    for b in range(2):
        assert len(set(indices[b].tolist())) == 3
        torch.testing.assert_close(state[b], values[b, :, indices[b]])
    state.sum().backward()
    assert all(p.grad is not None for p in model.scorer.parameters())


def test_gle_computes_stable_recurrent_memory():
    model = SharedGLE(width=6, memory=True)
    state = torch.randn(3, 4, 3, 2)
    ctx = torch.randn(3, 6)
    a, scale = model.rollout(state, ctx, 5)
    assert a.shape == scale.shape == (3, 5, 3, 2)
    assert torch.isfinite(a).all() and (scale > 0).all()


def test_dsl_event_requires_contiguous_strict_crossing_and_keeps_censoring():
    task = Task.parse({"op": "distance", "atoms": [0, 1], "steps": 5, "threshold": 0.8, "dwell": 2})
    assert task.event(np.array([[0.9, 0.8, 0.9, 0.9, 0.1], [0.9, 0.8, 0.9, 0.7, 0.9]])).tolist() == [2, -1]
    with pytest.raises(ValueError):
        Task.parse(task.to_dict(), n_atoms=1)


def test_cohort_obeys_frozen_clusters_and_exclusions():
    from prism.learned_data import split_cohort

    rows = [{"dataset": "ATLAS", "system": str(i), "split": fold,
             "cluster": cluster, "n_residues": 70} for i, (fold, cluster) in enumerate(
                 [("train", "old"), ("train", "A"), ("test", "A"), ("test", "B")])]
    result = split_cohort(rows, {"old"}, {"train": 1, "test": 1}, 34)
    assert result["train"][0]["cluster"] == "A"
    assert result["test"][0]["cluster"] == "B"


def test_named_dsl_atom_resolves_unambiguously():
    import mdtraj as md
    from prism.learned_geometry import resolve_atoms

    topology = md.Topology()
    chain = topology.add_chain("A")
    residue = topology.add_residue("GLY", chain, resSeq=35)
    topology.add_atom("N", md.element.nitrogen, residue)
    topology.add_atom("CA", md.element.carbon, residue)
    query = {"op": "distance", "atoms": ["A:35:N", "A:35:CA"], "steps": 10}
    assert resolve_atoms(query, topology)["atoms"] == [0, 1]
    with pytest.raises(ValueError):
        resolve_atoms({**query, "atoms": ["A:35:CB", 1]}, topology)
