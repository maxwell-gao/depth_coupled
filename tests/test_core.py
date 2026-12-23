import numpy as np
import torch
from depthresearch.model import TinyLM,nll
from depthresearch.controller import allocate
from depthresearch.geometry import cosine_gram,readout_error_matrix


def test_model_grad():
    m=TinyLM(vocab=32,width=32,layers=2,heads=4,context=8)
    x=torch.randint(0,32,(2,8));y=torch.randint(0,32,(2,8))
    z,readouts=m(x,True)
    assert z.shape==(2,8,32) and len(readouts)==2
    nll(z,y).backward()
    assert m.blocks[0].mlp[0].weight.grad is not None


def test_covariance():
    x=torch.randn(40,4)
    c=cosine_gram(x)
    assert torch.allclose(torch.diag(c),torch.ones(4),atol=1e-5)
    assert np.linalg.eigvalsh(c.numpy()).min()>-1e-5


def test_allocator():
    b=torch.tensor([1.,.8],dtype=torch.float64)
    G=torch.eye(2,dtype=torch.float64)
    a=allocate(b,G)
    assert len(a)==2 and all(.5<=v<=1.5 for v in a)


def test_readouts_center():
    r=[torch.randn(2,3,9) for _ in range(3)]
    y=torch.randint(0,9,(2,3))
    out=readout_error_matrix(r,y)
    assert out.shape==(6,3)
    assert torch.allclose(out.mean(0),torch.zeros(3),atol=1e-6)
