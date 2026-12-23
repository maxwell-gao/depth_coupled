"""Independent derivative and intervention checks for the new measurements."""
import torch
from torch.func import functional_call,jvp
from torch.nn.attention import sdpa_kernel,SDPBackend
from depthresearch.model import TinyLM,layer_groups
from depthresearch.probes import fisher_gram
from depthresearch.mechanism.measure import directions,geometry,forward_states,readout_stats,interactions,residual_comparison


def test_normalized_directions_restore_state():
    torch.manual_seed(81);m=TinyLM(vocab=17,width=8,layers=2,heads=2,context=4).eval()
    opt=torch.optim.AdamW([{'params':g} for g in layer_groups(m)],lr=.001)
    x=torch.randint(17,(2,4));y=torch.randint(17,(2,4));before={k:v.clone() for k,v in m.state_dict().items()}
    ds,meta,_=directions(m,opt,x,y)
    assert all(torch.equal(before[k],v) for k,v in m.state_dict().items())
    for groups in ds.values():
        for g in groups:assert abs(float(sum(d.square().sum() for d in g).sqrt())-.1)<1e-10
    ds2,_,_=directions(m,opt,x,y)
    assert all(torch.equal(a,b) for ga,gb in zip(ds['random0'],ds2['random0']) for a,b in zip(ga,gb))


def test_geometry_against_independent_jvp():
    torch.manual_seed(82);m=TinyLM(vocab=17,width=8,layers=2,heads=2,context=4).eval()
    x=torch.randint(17,(1,4));y=torch.randint(17,(1,4));opt=torch.optim.AdamW(m.parameters(),lr=.001)
    ds,_,_=directions(m,opt,x,y);m.double();weights={k:v.detach().clone() for k,v in m.named_parameters()};names={id(p):n for n,p in m.named_parameters()}
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():prob=m(x).softmax(-1)
    result,_=geometry(m,x,ds['sgd'],prob)
    responses=[]
    with sdpa_kernel(SDPBackend.MATH):
        for group,delta in zip(layer_groups(m)[1:],ds['sgd']):
            tangent={names[id(p)]:d for p,d in zip(group,delta)}
            def f(t):return functional_call(m,{k:w+t*tangent[k] if k in tangent else w for k,w in weights.items()},(x,))
            _,d=jvp(f,(torch.zeros((),dtype=torch.double),),(torch.ones((),dtype=torch.double),));responses.append(d.detach())
    expected=fisher_gram(torch.stack(responses,-1),prob)
    actual=torch.tensor(result['local_grams'][1]);assert (actual-expected).norm()/expected.norm()<1e-4
    assert result['agreement']<1e-4
    assert all(torch.equal(weights[k],v) for k,v in m.named_parameters())


def test_readout_and_residual_controls():
    torch.manual_seed(83);m=TinyLM(vocab=17,width=8,layers=4,heads=2,context=4).double().eval();x=torch.randint(17,(1,4));y=torch.randint(17,(1,4))
    with torch.no_grad():
        base,states,inc=forward_states(m,x);assert torch.allclose(base,m(x))
        s=readout_stats(m,states,inc,y,base)
        assert abs(s['readout_final_kl'][-1])<1e-12
        assert abs(s['logit_difference_gram'][-1][-1])<1e-12
        assert min(torch.linalg.eigvalsh(torch.tensor(s['probability_error_gram'])))>-1e-6
        assert max(r['cka_distance'] for r in residual_comparison(states,states))<1e-12
        i=interactions(m,x,base,fraction=0)
        assert all(r['mixed_energy_ratio']==0 for r in i)
