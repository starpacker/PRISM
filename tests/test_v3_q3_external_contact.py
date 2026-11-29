import numpy as np

from prism.v3 import q3_external_contact as external, q3_compact_control as compact


def test_external_initialization_keeps_independent_contact_capacity():
    base = dict(dt=.1, half=[.7,.3], width=4)
    q = np.array([[20,20,20,20]])
    a = np.array([[5,5,5,5]])
    b = np.array([[9,9,9,9]])
    counts, means = external.initialize(base,q,a,b,20,5,10,half=.3)
    np.testing.assert_array_equal(counts,[[20,5,9]])
    assert counts.nbytes + means.nbytes == 30
    np.testing.assert_allclose(means[0,-1],.9)
    q0,g0 = compact.initialize(q,a,20,5,.1,[.7,.3])
    np.testing.assert_array_equal(counts[:,:2],q0)
    np.testing.assert_array_equal(means[:,:2],g0)


def test_matching_rejects_incomplete_geometry_and_respects_separation():
    edges = np.array([[0,4],[0,9],[11,15],[11,20],[20,36]])
    distance = np.array([.805,.83,.81,.85,.83])
    paired = external.match([0,1],[2,3,4],edges,distance,.025)
    np.testing.assert_array_equal(paired,[2,3])
    assert external.match([0,1],[2,3,4],edges,distance,.015) is None
