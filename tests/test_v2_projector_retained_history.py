from dataclasses import replace

import numpy as np
import pytest

from prism.v2.context_projector import GainRanker, context_features, measure_context, propose_context
from prism.v2.operators import Structure
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task


def inputs():
    i = np.arange(24)
    xyz = np.column_stack((i * .3, np.sin(i), np.cos(i)))
    static = Structure(xyz[None], np.ones(24), i, np.full(24, "ALA"), np.full(24, "CA"),
                       np.full(24, "A"), np.full(24, "C"))
    observed = replace(static, xyz_nm=np.repeat(static.xyz_nm, 5, axis=0))
    raw = dict(id="local", observable={"op":"distance", "a":"A:5:CA", "b":"A:13:CA", "quantize":-1},
               prediction={"type":"path", "unit":"nm", "horizon_ns":1.},
               protocol={"stride_ns":.1,"observed_history_ns":.4},
               budget={"max_dim":2,"max_history_ns":.4,"max_program_nodes":32})
    return static, observed, parse_task(raw)


def test_query_returns_an_independent_owned_suffix_and_reports_distinct_costs():
    _, observed, task = inputs()
    result = project_query(task, observed, retained_frames=2)
    assert result.observed_frames == 5 and result.retained_frames == 2
    assert result.values.shape == (2,1) and result.values.flags.owndata and not result.values.flags.writeable
    assert result.stored_scalar_count == 2
    assert result.supplied_coordinate_scalars == 5*24*3 and result.required_coordinate_scalars == 2*2*3
    assert result.mapping.provenance["retained_frames"] == 2
    np.testing.assert_array_equal(result.values, project_query(task, observed).values[-2:])
    assert not np.shares_memory(result.values, observed.xyz_nm)


def test_zero_retained_span_allows_one_frame_and_bounds_are_checked_independently():
    ref, observed, task = inputs()
    zero = parse_task({**task.raw, "budget":dict(task.raw["budget"], max_history_ns=0)})
    ranker = GainRanker(np.zeros(44),np.ones(44),np.zeros(44),0)
    for fn in (lambda t,o,h: project_query(t,o,retained_frames=h),
               lambda t,o,h: ranker.project(t,ref,o,retained_frames=h,allow_stop=False)):
        single = fn(zero,observed,1)
        values = single.values if hasattr(single,"values") else single[1]
        assert values.shape[0] == 1
        with pytest.raises(ValueError,match="budget"):
            fn(zero,observed,2)
        for h in (0,6,1.5,True):
            with pytest.raises(ValueError,match="retained"):
                fn(task,observed,h)
        too_long = replace(observed,xyz_nm=np.concatenate([observed.xyz_nm,ref.xyz_nm]))
        with pytest.raises(ValueError,match="observation"):
            fn(zero,too_long,1)


def test_ranker_uses_full_selection_history_and_returns_only_owned_coordinates():
    ref, obs, task = inputs()
    bound = project_query(task,obs)
    pool = propose_context(ref,bound)
    static, full = context_features(task,ref,bound,pool,bound.values,measure_context(obs,pool))
    coef = np.zeros(full.shape[-1])
    coef[static.shape[-1]+2] = 1.  # rank by the temporal deviation of each candidate
    ranker = GainRanker(np.zeros_like(coef),np.ones_like(coef),coef,0)
    task = parse_task({**task.raw,"budget":dict(task.raw["budget"],max_history_ns=.1)})
    outputs = []
    for atom in (3,15):
        changed = obs.xyz_nm.copy()
        changed[0,atom,1] += 3
        history = replace(obs,xyz_nm=changed)
        mapped, values = ranker.project(task,ref,history,retained_frames=2,allow_stop=False)
        assert mapped.dim == 2 and values.shape == (2,2) and values.flags.owndata
        assert mapped.provenance["observed_frames"] == 5 and mapped.provenance["retained_frames"] == 2
        assert not np.shares_memory(values,changed)
        np.testing.assert_array_equal(values,mapped.project(replace(history,xyz_nm=history.xyz_nm[-2:])))
        outputs.append(mapped.provenance["context_atoms"])
    assert outputs[0] != outputs[1]


def test_full_retention_and_stop_or_budget_limited_routes():
    ref,obs,task=inputs()
    ranker=GainRanker(np.zeros(44),np.ones(44),np.zeros(44),-1.)
    legacy=ranker.project(task,ref,obs,allow_stop=False)
    retained=ranker.project(task,ref,obs,retained_frames=5,allow_stop=False)
    assert legacy[0].hash == retained[0].hash
    np.testing.assert_array_equal(legacy[1],retained[1])
    for limited in (task,parse_task({**task.raw,"budget":dict(task.raw["budget"],max_dim=1)})):
        mapping, values = ranker.project(limited,ref,obs,retained_frames=1)
        assert mapping.dim==1 and values.shape==(1,1)
