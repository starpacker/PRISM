from dataclasses import replace
import numpy as np
import pytest
from prism.v2.operators import Structure
from prism.v2.taskspec import parse_task
from prism.v2.strong_baselines import bind, BaselineOutput


def structure():
    return Structure(np.array([[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[1.,1.,1.]]]), np.ones(4),
        np.array([10,11,11,11]),np.array(['ALA']*4),np.array(['C','N','CA','C']),np.array(['A']*4),np.array(['C','N','C','C']))


def torsion():
    return dict(id='arbitrary-unseen-name',observable=dict(op='torsion',**{k:dict(op='center',select=dict(
        residues=[n],names=[a],chains=['A'])) for k,n,a in zip('abcd',[10,11,11,11],['C','N','CA','C'],strict=True)}),
        prediction=dict(type='path',unit='rad',horizon_ns=5.),protocol=dict(stride_ns=.1,observed_history_ns=2.))


def test_new_query_uses_ordered_physical_support_without_a_protein_or_query_id():
    raw=torsion()
    a=bind(parse_task(raw),structure())
    b=bind(parse_task(dict(raw,id='replaced/by/an/alias')),structure())
    assert (a.family,a.group,a.encoded_width)==('T02','phi',2)
    assert (a.family,a.group)==(b.family,b.group)
    with pytest.raises(ValueError,match="clock"):
        bind(parse_task(dict(raw,protocol=dict(stride_ns=.2,observed_history_ns=2.))),structure())


def test_t04_direct_refuses_out_of_training_threshold():
    node=dict(op='distance',a=dict(op='center',select=dict(residues=[10],names=['C'])),
              b=dict(op='center',select=dict(residues=[11],names=['CA'])),quantize=-1)
    spec=dict(id='new',observable=node,prediction=dict(type='first_passage',direction='below',threshold=.7,
              dwell_ns=.2,unit='nm',horizon_ns=5.),protocol=dict(stride_ns=.1,observed_history_ns=2.))
    with pytest.raises(ValueError,match="0.8"):
        bind(parse_task(spec),structure())


def test_registered_t04_binds_complete_residue_centroids_and_rejects_other_supports():
    atoms=structure()
    node=dict(op='distance',a=dict(op='center',select=dict(residues=[10])),b=dict(op='center',select=dict(residues=[11])),quantize=-1)
    raw=dict(id='centroid',observable=node,prediction=dict(type='first_passage',unit='nm',direction='above',
        threshold=.8,dwell_ns=.2,horizon_ns=5.),protocol=dict(stride_ns=.1,observed_history_ns=2.))
    assert bind(parse_task(raw),atoms).family=='T04'
    truncated=dict(node,b=dict(op='center',select=dict(residues=[11],names=['CA'])))
    with pytest.raises(ValueError,match='centroid'):
        bind(parse_task(dict(raw,observable=truncated)),atoms)
