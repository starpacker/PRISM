import numpy as np
import pytest

from prism.v3.physical_moment_memory import init_moments
from prism.v3.q3_fourth_state import initialize, update, fit_fourth, generate_fourth


@pytest.mark.parametrize("name",["variance","medium"])
def test_fourth_time_coordinate_matches_causal_prefix_replay(name):
    prefix=np.array([[.7,.75,.9],[.85,.87,.8]])
    latest=np.array([.94,.65])
    state=initialize(prefix,name,.1,(.3,.7),.45)
    actual=update(state,latest,name,.1,(.3,.7),.45)
    expected=initialize(np.column_stack((prefix,latest)),name,.1,(.3,.7),.45)
    assert actual.shape==(2,4)
    np.testing.assert_array_equal(actual,expected)


def test_spatial_generation_requires_only_initial_auxiliary_and_keeps_contact_support():
    count=23
    t=np.arange(160)
    trace=np.rint(count*(.75+.12*np.sin(t/8)))/count
    aux=np.sin(t/8)/9
    model=fit_fourth([(trace,count,aux)],"extra_margin",width=21,dt=.1,half=(.3,.7),medium=.45)
    noise=np.random.default_rng(2).normal(size=(1,4,40,2))
    kwargs=dict(aux_start=[aux[20]],reference=.21)
    paths, diagnostics=generate_fourth(model,trace[:21][None],count,noise,**kwargs)
    assert paths.dtype==np.uint16 and np.all(paths<=count)
    assert diagnostics["aux_updates"]==160
    shorter,_=generate_fourth(model,trace[:21][None],count,noise[:,:,:10],**kwargs)
    np.testing.assert_array_equal(paths[:,:,:10],shorter)
