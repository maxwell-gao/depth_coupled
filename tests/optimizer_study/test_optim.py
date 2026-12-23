"""Check Muon against its pinned public reference and state restoration."""
import copy,runpy
import torch
from depthresearch.model import TinyLM,nll,layer_groups
from depthresearch.optimizer_study.optim import orthogonalize,MatchedOptimizer
from depthresearch.probes import adamw_directions

reference=runpy.run_path('references/optimizer_study/muon_reference.txt')


def test_reference_matrix_normalization():
    torch.manual_seed(131)
    for shape in ((8,8),(32,8),(8,32)):
        g=torch.randn(*shape);got=orthogonalize(g)
        expected=reference['zeropower_via_newtonschulz5'](g,5)
        assert torch.equal(got,expected)
        assert torch.isfinite(got).all()


def test_split_qkv_and_auxiliary_adamw():
    torch.manual_seed(132);m=TinyLM(vocab=19,width=8,layers=2,heads=2,context=4)
    opt=MatchedOptimizer(m,'muon',.02,.001)
    grads={}
    for name,p in m.named_parameters():p.grad=torch.randn_like(p);grads[name]=p.grad.clone()
    initial={name:p.detach().clone() for name,p in m.named_parameters()}
    opt.step()
    for name,p in m.named_parameters():
        if name.startswith('blocks.') and p.ndim==2:
            count=3 if name.endswith('attn.in_proj_weight') else 1
            expected=[]
            for g,w in zip(grads[name].chunk(count,0),initial[name].chunk(count,0)):
                delta=reference['muon_update'](g.clone(),torch.zeros_like(g),beta=.95)
                expected.append(w*(1-.02*.1)-.02*delta.float())
            assert torch.allclose(p,torch.cat(expected,0),atol=2e-5,rtol=1e-4)
        else:
            expected=initial[name]*(1-.001*.1)-.001*grads[name]/(grads[name].abs()+1e-8)
            assert torch.allclose(p,expected,atol=2e-7,rtol=1e-5)


def test_candidate_restores_complete_muon_state():
    torch.manual_seed(133);m=TinyLM(vocab=19,width=8,layers=2,heads=2,context=4);opt=MatchedOptimizer(m,'muon',.02,.001)
    x=torch.randint(19,(2,4));y=torch.randint(19,(2,4));nll(m(x),y).backward();opt.step();opt.zero_grad()
    state=copy.deepcopy(opt.state_dict());weights=[p.clone() for p in m.parameters()]
    directions,_=adamw_directions(m,opt,x,y)
    assert all(torch.equal(a,b) for a,b in zip(weights,m.parameters()))
    def same(a,b):
        if torch.is_tensor(a):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    assert same(state,opt.state_dict())
    nll(m(x),y).backward();opt.step()
    actual=[p-w for p,w in zip(m.parameters(),weights)]
    # Group iteration and model iteration have different order. Check by identity.
    expected={id(p):d for group,ds in zip(layer_groups(m),directions) for p,d in zip(group,ds)}
    assert all(torch.equal(d,expected[id(p)]) for p,d in zip(m.parameters(),actual))
