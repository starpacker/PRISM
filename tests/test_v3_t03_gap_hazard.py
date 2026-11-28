import numpy as np

from prism.v3.angular_gap import GapHazard


class Constant:
    def __init__(self, value):
        self.value=value

    def predict_proba(self,x):
        return np.broadcast_to([1.-self.value,self.value],(len(x),2)).copy()


def test_gap_only_refit_preserves_every_core_probability():
    x=np.array([[0.,1.,0.],[0.,1.,3.],[0.,1.,2.]])
    before=Constant(.2)
    after=GapHazard(before,Constant(.95)).predict_proba(x)
    np.testing.assert_array_equal(after[[0,2]],before.predict_proba(x[[0,2]]))
    np.testing.assert_allclose(after[1],[.05,.95])
