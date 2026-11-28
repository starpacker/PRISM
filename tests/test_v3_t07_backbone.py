import numpy as np

from prism.v2.operators import Structure, execute
from prism.v3.t07_backbone import backbone_pairs


def test_backbone_transport_uses_typed_n_o_pairs_and_distinct_same_size_controls():
    x = np.arange(40).reshape(2, 20)
    pos = np.r_[np.c_[x[0]*.34, np.zeros(20), np.zeros(20)],
                np.c_[x[0]*.34, np.full(20, .32), np.zeros(20)]]
    nz = len(pos)
    ref = Structure(pos[None], np.ones(nz), np.arange(nz), np.full(nz, "ALA"),
                    np.array(["O"]*20 + ["N"]*20), np.array(["A"]*20 + ["B"]*20), np.full(nz, "N"))
    options = backbone_pairs(ref, range(4, 12))
    assert {p.role for p in options} >= {"target_O_span", "target_O_contact"}
    for p in options:
        assert p.node.op == p.replacement.op
        assert p.primary[0] == p.alternate[0]
        assert set(p.primary[1]).isdisjoint(p.alternate[1])
        assert len(p.primary[1]) == len(p.alternate[1])
        assert np.isfinite(execute(p.node, ref)).all()
