import copy
import torch
from depthresearch.model import TinyLM, layer_groups, nll
from depthresearch.probes import adamw_directions, fisher_gram, finite_difference_probe


def test_fisher_matches_explicit_metric():
    torch.manual_seed(1)
    p = torch.randn(2, 3, 5, dtype=torch.float64).softmax(-1)
    u = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    h = torch.diag_embed(p) - p.unsqueeze(-1)*p.unsqueeze(-2)
    expected = (u.transpose(-1, -2) @ h @ u).mean((0, 1))
    assert torch.allclose(fisher_gram(u, p), expected, atol=1e-12)
    assert torch.allclose(fisher_gram(u+2, p), expected, atol=1e-12)


def test_adam_step_and_probe_recovery():
    torch.manual_seed(3)
    m = TinyLM(16, 8, 2, 2, 4).double()
    opt = torch.optim.AdamW([{'params': g} for g in layer_groups(m)], lr=0.001)
    x = torch.randint(0, 16, (2, 4)); y = torch.randint(0, 16, (2, 4))
    nll(m(x), y).backward(); opt.step(); opt.zero_grad()
    weights = copy.deepcopy(m.state_dict())
    state = copy.deepcopy(opt.state_dict())
    ds, _ = adamw_directions(m, opt, x, y)
    assert all(torch.equal(v, weights[k]) for k, v in m.state_dict().items())
    for k, fields in opt.state_dict()['state'].items():
        assert all(torch.equal(v, state['state'][k][f]) for f, v in fields.items())
    m.eval()
    nll(m(x), y).backward(); opt.step()
    expected = [p.detach().clone() for g in layer_groups(m) for p in g]
    m.load_state_dict(weights)
    actual = [p+d for g, dd in zip(layer_groups(m), ds) for p, d in zip(g, dd)]
    assert all(torch.allclose(a, e, atol=1e-14, rtol=1e-12) for a, e in zip(actual, expected))
    result = finite_difference_probe(m, x, ds, scales=(0.1, 0.2, 0.4))
    assert all(torch.equal(v, weights[k]) for k, v in m.state_dict().items())
    assert max(result['relative_gram_difference']) < 0.01
    assert torch.linalg.eigvalsh(result['grams']).min() > -1e-10


def test_independent_controls_preserve_model():
    from depthresearch.diagnostics import weight_spectra, sampled_fisher_trace
    torch.manual_seed(9)
    model = TinyLM(16, 8, 2, 2, 4)
    before = copy.deepcopy(model.state_dict())
    x = torch.randint(0, 16, (2, 4))
    trace = torch.tensor(sampled_fisher_trace(model, x, draws=2))
    spectra = weight_spectra(model)
    assert trace.shape == (2, 3) and torch.all(trace >= 0) and torch.isfinite(trace).all()
    assert len(spectra) == 3 and all(0 < r['top_share'] <= 1 for r in spectra)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert model.training


def test_small_fp64_differences_match_jvp():
    from torch.func import functional_call, jvp
    from torch.nn.attention import sdpa_kernel, SDPBackend
    torch.manual_seed(31)
    model = TinyLM(16, 8, 2, 2, 4).double().eval()
    x = torch.randint(0,16,(2,4))
    groups = layer_groups(model)
    directions = [[torch.randn_like(p)*1e-4 for p in group] for group in groups]
    result = finite_difference_probe(model,x,directions,scales=(.001,.002,.004),save_logits=True)
    assert result['base_logits'].dtype == torch.float64
    assert result['perturbed_logits'][0].dtype == torch.float64
    names = {id(p):name for name,p in model.named_parameters()}
    weights = {name:p.detach() for name,p in model.named_parameters()}
    fastpath = torch.backends.mha.get_fastpath_enabled()
    responses = []
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.MATH):
            for group, ds in zip(groups,directions):
                delta = {names[id(p)]:d for p,d in zip(group,ds)}
                def f(t):
                    return functional_call(model,{k:w+t*delta[k] if k in delta else w for k,w in weights.items()},(x,))
                _, response = jvp(f,(torch.tensor(0.,dtype=torch.float64),),(torch.tensor(1.,dtype=torch.float64),))
                responses.append(response.detach())
            reference = fisher_gram(torch.stack(responses,-1),model(x).softmax(-1)).detach()
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    assert max(float((g-reference).norm()/reference.norm()) for g in result['grams']) < 1e-5
