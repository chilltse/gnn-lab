import numpy as np
import pytest
import torch
from gnn_lab.layers import GCN, GAT, LAYERS, Encoder
from gnn_lab.data import karate
from gnn_lab.agent import generate_episode, make_samples, collate, Diagnoser
from gnn_lab.experiments import link_split, Autoencoder


def test_gcn_matches_dense():
    x=torch.randn(4,3); e=torch.tensor([[0,1,1,2],[1,0,2,1]])
    layer=GCN(3,5); a=torch.eye(4); a[e[1],e[0]]=1; inv=a.sum(1).rsqrt(); norm=inv[:,None]*a*inv[None,:]
    torch.testing.assert_close(layer(x,e),norm@layer.linear(x)+layer.bias)

@pytest.mark.parametrize('name',list(LAYERS))
def test_permutation_and_grad(name):
    x=torch.randn(4,4); e=torch.tensor([[0,1,1,2],[1,0,2,1]]); r=torch.tensor([0,1,0,1]); m=Encoder(name,4,8,2,0); m.eval(); p=torch.tensor([2,0,3,1]); inv=p.argsort()
    y=m(x,e,r); yp=m(x[p],inv[e],r); torch.testing.assert_close(yp,y[p],atol=1e-6,rtol=1e-5)
    y.square().sum().backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert torch.isfinite(m(x,torch.empty(2,0,dtype=torch.long))).all()


def test_attention_normalized():
    m=GAT(4,8); x=torch.randn(3,4); e=torch.tensor([[0,1],[2,2]]); m(x,e); edges,a=m.last_alpha
    for i in range(3): torch.testing.assert_close(a[edges[1]==i].sum(0),torch.ones(4))


def test_no_link_leak():
    d=karate(); p,q=link_split(d.edges,len(d.x),42)
    sets=[set(map(tuple,a.T.tolist())) for a in p+q]
    assert sum(map(len,sets))==len(set.union(*sets)); assert all(i<j for s in sets for i,j in s)
    assert set.union(*sets[:3])=={tuple(sorted((i,j))) for i,j in d.edges.T.tolist()}


def test_prefix_and_intervention():
    ep=generate_episode(np.random.default_rng(4)); old=ep.replay(); corrected=ep.replay(intervention=6)
    assert corrected[6]==0; np.testing.assert_array_equal(old[:6],corrected[:6]); assert (corrected<=old).all()
    a=make_samples(42,4,4,'full'); b=make_samples(42,4,4,'shuffle')
    for x,y in zip(a,b):
        assert len(x.x)==x.target+1; assert (x.edges[0]<x.edges[1]).all(); assert x.edges.numel()==0 or x.edges.max()<=x.target
        assert x.benefit==y.benefit and x.error==y.error; assert 0<=x.benefit<=1
        torch.testing.assert_close(x.x,y.x)
    batch=collate(a,torch.device('cpu'))
    for name in ('rgcn','temporal'):
        m=Diagnoser(name,8,2,0); m.eval(); logits,benefit=m(*batch[:4]); assert logits.shape==benefit.shape==(4,)
        single=collate([a[0]],torch.device('cpu')); l,b=m(*single[:4]); torch.testing.assert_close(logits[:1],l); torch.testing.assert_close(benefit[:1],b)

@pytest.mark.parametrize('variational',[True,False])
def test_ae(variational):
    m=Autoencoder(4,8,variational); e=torch.tensor([[0,1],[1,0]]); z,kl=m(torch.eye(4),e); assert z.shape==(4,16); (z.sum()+kl).backward(); assert torch.isfinite(kl)
