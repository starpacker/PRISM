from types import SimpleNamespace

import numpy as np


def test_recovery_duration_counts_confirmation_and_censoring_at_last_known_frame():
    from scripts.atom_secondary import recovery
    q = SimpleNamespace(y=np.array([.6,.1,.1,.1,np.nan,.4]))
    assert recovery(q,0) == (3,3)
    q.y = np.array([.6,.1,.1,np.nan,.1])
    assert recovery(q,0) == (0,2)
    q.y[0] = .1
    assert recovery(q,0) is None


def test_ipcw_respects_observed_survival_and_event_history():
    from scripts.atom_secondary import censor_curve, ipcw_contributions
    # Of four still observed at lead 2, one is censored before its value is known.
    events = np.array([3,0,0,0])
    follow = np.array([3,1,16,16])
    g = censor_curve(events,follow)
    np.testing.assert_allclose(g[:4], [1.,1.,.75,.75])
    s = np.full((4,16),.5)
    error = ipcw_contributions(s,events,follow,g)
    np.testing.assert_allclose(error[:,2],[1/3,0,1/3,1/3])
    np.testing.assert_allclose(error[:,1],[1/3,0,1/3,1/3])


def test_latent_features_are_independent_of_observable_scores_and_future():
    from scripts.atom_secondary import generated_features
    from prism.atom_model import AtomModel
    import torch
    rng = np.random.default_rng(44)
    xyz = rng.normal(size=(8,32,3)).astype(np.float32)
    tr = SimpleNamespace(xyz=xyz, elem=np.ones(32,int),resid=np.repeat(np.arange(8),4),temp=413)
    q = SimpleNamespace(task=8,mask=np.tile([0,1,2,0],8),key="A_first/H1-3_E5-7",y=np.ones(8))
    model = AtomModel("aligned").eval()
    a=generated_features(model,[(tr,q,2,None)],torch.device("cpu"),77)
    tr.xyz[3:] = 100
    q.y[:] = 100
    b=generated_features(model,[(tr,q,2,None)],torch.device("cpu"),77)
    np.testing.assert_array_equal(a,b)


def test_rich_path_uses_registered_reference_atom_names(monkeypatch):
    from scripts.atom_secondary import generated_features
    from scripts.refine_atom_alignment import STATIC
    from prism.atom_rich import AtomRichModel
    import torch
    rng = np.random.default_rng(17)
    xyz = rng.normal(size=(3,28,3)).astype(np.float32)
    tr = SimpleNamespace(protein="synthetic",xyz=xyz,elem=np.ones(28,int),resid=np.arange(28)//4,temp=450)
    q = SimpleNamespace(task=9,mask=np.tile([0,1],14),key="recovery/H1-3")
    m = AtomRichModel("wide").eval()
    monkeypatch.setitem(STATIC,tr.protein,(xyz[0],np.ones(28,dtype=int)))
    a = generated_features(m,[(tr,q,2,None)],torch.device("cpu"),517)
    monkeypatch.setitem(STATIC,tr.protein,(xyz[0],np.full(28,53,dtype=int)))
    b = generated_features(m,[(tr,q,2,None)],torch.device("cpu"),517)
    assert not np.allclose(a,b)
