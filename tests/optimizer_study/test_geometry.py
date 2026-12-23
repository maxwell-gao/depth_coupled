"""Check new readout moments and full-group directional geometry."""
import torch
from torch.func import functional_call,jvp
from torch.nn.attention import sdpa_kernel,SDPBackend
from depthresearch.model import TinyLM,layer_groups
from depthresearch.probes import fisher_gram
from depthresearch.optimizer_study.optim import MatchedOptimizer
from depthresearch.optimizer_study.geometry import direction_pack,readout_errors,probe_geometry


def test_probability_error_moments_and_jvp():
    torch.manual_seed(441);model=TinyLM(vocab=13,width=8,layers=2,heads=2,context=4).eval();opt=MatchedOptimizer(model,'muon',.02,.001)
    x=torch.randint(13,(1,4));y=torch.randint(13,(1,4));directions,metadata,_=direction_pack(model,opt,x,y);model.double()
    stats,p=readout_errors(model,x,y)
    for key in ('readout_covariance','vector_second_moment','vector_covariance'):
        assert torch.linalg.eigvalsh(torch.tensor(stats[key])).min()>-1e-6
    result,_=probe_geometry(model,x,directions['native'],p)
    assert result['max_relative_difference']<1e-4
    names={id(p):n for n,p in model.named_parameters()};weights={n:p.detach().clone() for n,p in model.named_parameters()};responses=[]
    torch.backends.mha.set_fastpath_enabled(False)
    with sdpa_kernel(SDPBackend.MATH):
        for group,delta in zip(layer_groups(model),directions['native']):
            tangent={names[id(p)]:d for p,d in zip(group,delta)}
            def f(t):return functional_call(model,{n:w+t*tangent[n] if n in tangent else w for n,w in weights.items()},(x,))
            _,response=jvp(f,(torch.zeros((),dtype=torch.double),),(torch.ones((),dtype=torch.double),));responses.append(response.detach())
    expected=fisher_gram(torch.stack(responses,-1),p)
    got=torch.tensor(result['native_metric_grams'][1]);assert (got-expected).norm()/expected.norm()<1e-4
    assert all(torch.equal(weights[n],p) for n,p in model.named_parameters())
