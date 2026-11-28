from dataclasses import replace

import numpy as np

from prism.v2.context_projector import candidate_indices, measure_context, propose_context
from prism.v2.operators import Structure, execute
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task


def sidechain_case():
    names = np.tile(["N", "CA", "C", "O", "CB", "CG"], 6)
    residues = np.repeat(np.arange(6), 6)
    xyz = np.random.default_rng(187).normal(size=(1, 36, 3))
    ref = Structure(xyz, np.ones(36), residues, np.full(36, "LEU"), names, np.full(36, "A"),
                    np.array([a[0] for a in names]))
    points = {key: dict(op="center", select=dict(chains=["A"], residues=[2], names=[name]))
              for key, name in zip("abcd", ("N", "CA", "CB", "CG"), strict=True)}
    task = parse_task(dict(id="chi1", observable=dict(op="torsion", **points),
        prediction=dict(type="path", unit="rad", horizon_ns=5), protocol=dict(observed_history_ns=2, stride_ns=.1)))
    return ref, task


def test_sidechain_candidates_enforce_named_support_and_matched_controls():
    ref, task = sidechain_case()
    bound = project_query(task, ref)
    candidates = propose_context(ref, bound, expanded=True)
    typed = [candidates[i] for i in candidate_indices(candidates, "typed")]
    control = [candidates[i] for i in candidate_indices(candidates, "size_matched_distance")]
    assert len(typed) == len(control) >= 4
    assert {c.node.op for c in typed} == {"distance", "angle", "soft_contact"}
    assert {c.node.op for c in control} == {"distance"}
    assert all(set(c.atoms) - set(bound.atom_indices) for c in candidates)
    assert any({ref.atom_name[i] for i in c.atoms} & {"CG", "CB"} and
               len(set(ref.residue_index[list(c.atoms)])) > 1 for c in typed)
    observed = replace(ref, xyz_nm=np.r_[ref.xyz_nm, ref.xyz_nm*1.03])
    series = measure_context(observed, candidates)
    for i, candidate in enumerate(candidates):
        np.testing.assert_allclose(series[:, i], execute(candidate.node, observed))
        points = [point for point in candidate.node.args if hasattr(point, "op")]
        resolved = [np.flatnonzero(point.args[0].mask(ref)).tolist() for point in points]
        assert all(len(group) == 1 for group in resolved)
        assert {i for group in resolved for i in group} == set(candidate.atoms)
        if candidate.library == "typed_extension":
            comparator = next(c for c in control if c.name == candidate.name + "_distance")
            assert comparator.node.args[:2] == (points[0], points[-1])


def test_ambiguous_neighbor_atom_is_excluded_from_sidechain_library():
    ref, task = sidechain_case()
    names = ref.atom_name.copy()
    names[5] = names[4]
    changed = replace(ref, atom_name=names)
    bound = project_query(task, changed)
    candidates = propose_context(changed, bound, expanded=True)
    assert candidates
    assert all(not {4, 5}.intersection(c.atoms) for c in candidates)


def test_other_single_residue_torsion_has_no_chi1_candidates():
    ref, task = sidechain_case()
    raw = dict(task.raw, observable=dict(task.raw["observable"], a=task.raw["observable"]["d"],
                                         d=task.raw["observable"]["a"]))
    assert not propose_context(ref, project_query(parse_task(raw), ref), expanded=True)
