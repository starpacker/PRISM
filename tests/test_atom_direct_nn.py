import numpy as np
import pytest
import torch

from scripts.atom_direct_nn import DirectAtomNN, paired_summary


def test_all_atom_direct_quantiles_are_ordered_and_padding_is_excluded():
    torch.manual_seed(6)
    net = DirectAtomNN().eval()
    xyz = torch.randn(3,3,19,3)
    elem = torch.ones(3,19,dtype=torch.long)
    elem[:,16:] = -1
    resid = torch.arange(19).expand(3,-1)
    role = torch.zeros_like(elem)
    role[:,2:5] = 1
    role[:,6:9] = 2
    task,temp = torch.tensor([1,4,7]),torch.full((3,),413.)
    names = torch.randint(1,252,elem.shape)
    ref = torch.randn(3,19,3)
    args=(elem,resid,role,task,temp)
    init = net(xyz,*args,names=names,reference=ref)
    assert init.shape == (3,24)
    assert (init[:2].diff()>=0).all() and init[2].std()<1e-6
    different = xyz.clone()
    different[:,:,16:] += 310.
    torch.testing.assert_close(net(different,*args,names=names,reference=ref),init)
    different[:,0,2] += 3.
    assert not torch.allclose(net(different,*args,names=names,reference=ref),init)
    with pytest.raises(ValueError,match="three"):
        net(xyz[:,:2],*args,names=names,reference=ref)


def test_cluster_pairing_averages_replicated_starts_and_seeds():
    def row(cluster,protein,start,seed,direct):
        return dict(fold="replica",cluster=cluster,protein=protein,time=str(start),task="3",
                    seed=str(seed),direct=direct,aligned=.2,target=float(start==0),
                    replica="4",temp="413",query="Q")
    cases = [row("a","x",i,s,.4) for i in range(3) for s in (1,2)]
    cases += [row("b","y",0,s,.8) for s in (1,2)]
    summary = paired_summary(cases,101)
    assert summary["cases"]==4 and summary["clusters"]==2
    assert np.isclose(summary["gain"],.4) and summary["gain_ci95"] is not None
    assert summary["events"]==2
