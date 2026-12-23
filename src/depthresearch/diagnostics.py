"""Weight spectra and independent sampled-label Fisher trace controls."""
import torch
from .model import layer_groups, nll


@torch.no_grad()
def weight_spectra(model):
    result = []
    for group in layer_groups(model):
        matrices = []
        for p in group:
            if p.ndim != 2:
                continue
            # Eigenvalues of the smaller weight correlation matrix.
            w = p.detach().double()
            e = torch.linalg.eigvalsh(w.T @ w if w.shape[0] >= w.shape[1] else w @ w.T).clamp_min(1e-30)
            k = len(e)//2
            alpha = 1 + k/(e[-k:].log()-e[-k-1].log()).sum().clamp_min(1e-12) if k else e.new_tensor(1.)
            prob = e/e.sum()
            matrices.append({'hill_alpha': float(alpha), 'top_share': float(prob[-1]),
                             'effective_rank': float((-(prob*prob.log()).sum()).exp()),
                             'frobenius_squared': float(e.sum())})
        result.append({key: sum(m[key] for m in matrices)/len(matrices) for key in matrices[0]})
    return result


def sampled_fisher_trace(model, x, draws=4, seed=782):
    """Estimate average parameter Fisher diagonal using model-sampled labels.

    Use training inputs only. This control does not read the held-out Gram.
    Return each draw to retain Monte Carlo uncertainty.
    """
    if draws < 1:
        raise ValueError('At least one draw is required.')
    groups = layer_groups(model)
    params = [p for g in groups for p in g]
    training = model.training
    generator = torch.Generator(device=x.device).manual_seed(seed)
    model.eval()
    try:
        logits = model(x)
        probs = logits.detach().float().softmax(-1)
        result = []
        for draw in range(draws):
            labels = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator).reshape(x.shape)
            gradients = torch.autograd.grad(nll(logits, labels), params, retain_graph=draw < draws-1)
            offset, row = 0, []
            for group in groups:
                gs = gradients[offset:offset+len(group)]
                row.append(float(x.numel()*sum(g.double().square().sum() for g in gs)/sum(p.numel() for p in group)))
                offset += len(group)
            result.append(row)
        return result
    finally:
        model.train(training)
