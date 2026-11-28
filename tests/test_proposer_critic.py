import numpy as np

from prism.v2.operators import execute
from prism.v2.taskspec import parse_task

from test_sidechain_proposer import structure


def test_component_targets_preserve_signed_closure_as_diagnostic():
    from prism.v2.proposer_critic import training_components, composite

    observed = np.array([[1., .1, -2., .35], [2., .2, 10., .95]])
    measured = training_components(observed)
    assert np.array_equal(measured, [[1, .1, 0], [2, .2, 5]])
    assert np.allclose(composite(measured), [.35, .95])
    assert observed[0, 2] == -2


def test_checkpoint_can_propose_compiled_geometry_from_only_observed_history():
    from dataclasses import replace
    from prism.v2.proposer_critic import ComponentProposer
    from prism.v2.sidechain_proposer import expanded_bank, feature_rows

    ref = structure()
    prefix = replace(ref, xyz_nm=np.repeat(ref.xyz_nm, 21, axis=0))
    task = parse_task(dict(observable=dict(op="torsion", a="A:2:N", b="A:2:CA", c="A:2:CB", d="A:2:OG"),
                           prediction=dict(type="path", unit="rad", horizon_ns=5),
                           protocol=dict(observed_history_ns=2, stride_ns=.1)))
    features = feature_rows(task, ref, prefix, expanded_bank(ref, limit=4))
    width = features.shape[-1]
    state = dict(mean=[0.] * width, scale=[1.] * width, component_scale=[[1.] * 3] * 2, anchor_limit=4,
        layers=[dict(weight=np.zeros((3, width)).tolist(), bias=[1.] * 3)])
    policy = ComponentProposer.from_state(state)
    mapping = policy.propose(task, ref, prefix)
    assert mapping.provenance["direct_observable"]
    assert mapping.provenance["expected_geometry"] == 0
    assert np.array_equal(mapping.project(prefix)[:, 0], execute(task.observable, prefix))
    indirect = policy.propose(task, ref, prefix, indirect_only=True)
    assert not indirect.provenance["direct_observable"]
