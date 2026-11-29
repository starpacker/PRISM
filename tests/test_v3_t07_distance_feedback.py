import numpy as np

from prism.v3 import t07_count_history as history, t07_distance_feedback as feedback


def kernel():
    sample = np.tile([0, 1, 2, 1, 0, 3], 20)
    return history.CountHistory(history.fit([(sample,3)],width=3,decay=.2,
        recursions=(0,1,4),stay=12.,destination=12.))


def test_distance_zero_feedback_replays_count_paths_exactly():
    model = kernel()
    obs = np.array([[0,1,2],[3,1,0]],dtype=np.uint16)
    rng = np.random.default_rng(42)
    u,noise = rng.random((2,5,16)),rng.standard_normal((2,5,16))
    ext = np.array([[.39,.4,.41],[.1,.25,.2]])
    spec = dict(weights=np.zeros((9,3)).tolist(),
        distance_coef=[0.,.8,.2,-.1,.6,-.2],distance_noise=[.07,.03,.07])
    for depth in (0,1,2):
        expected = model.generate(obs,3,u,depth=depth)
        path, geometry = feedback.generate(model,spec,"geometry",3,obs,u,noise,depth=depth,
            strength=0.,auxiliary=ext,reference=.33,time_decay=.2)
        np.testing.assert_array_equal(path,expected)
        assert ((0.<geometry)&(geometry<1.)).all()


def test_direction_odds_redistribute_only_legal_existing_probability():
    law = np.array([[.2,.5,.5,1.],[.4,.9,1.,1.]])
    current = np.array([0,3])
    logits = np.array([[4.,0.,0.],[0.,0.,4.]])
    np.testing.assert_allclose(feedback.rescale_cdf(law,current,logits),law)
    change = feedback.rescale_cdf(np.array([[.2,.5,1.]]),np.array([1]),np.array([[0.,0.,np.log(2.)]]))
    np.testing.assert_allclose(change,[[.2/1.5,.5/1.5,1.]])
