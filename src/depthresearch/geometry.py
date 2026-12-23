"""Readout and directional function-update geometry."""
import numpy as np
import torch
from torch.nn import functional as F
from .model import nll, layer_groups


def readout_error_matrix(readouts, targets):
    # Use true-token log probability minus a common reference.
    # This is a descriptive proxy, not an oracle error decomposition.
    features = []
    for out in readouts:
        lp = F.log_softmax(out.float(), -1).gather(-1, targets[..., None]).squeeze(-1)
        features.append(lp.flatten())
    r = torch.stack(features, 1)
    return r - r.mean(0, keepdim=True)


def cosine_gram(matrix):
    matrix = matrix.float()
    mat = matrix - matrix.mean(dim=0, keepdim=True)
    gram = mat.T @ mat / max(1, mat.shape[0]-1)
    norm = gram.diagonal().clamp_min(1e-12).sqrt()
    return gram / (norm[:, None]*norm[None, :])


def directional_function_gram(model, x, y, update_scale=1e-3):
    """Use layer parameter-direction finite differences. This is not full NTK.

    Directions are normalized per group; use float32 to reduce numerical error.
    All probes use the same input and model parameters.
    """
    model.eval()
    groups = layer_groups(model)
    original = [p.detach().clone() for p in model.parameters()]
    try:
        with torch.no_grad():
            base = model(x).detach().float()
        model.zero_grad(set_to_none=True)
        loss = nll(model(x), y)
        loss.backward()
        responses = []
        for group in groups:
            valid = [(p, p.grad.detach().clone()) for p in group if p.grad is not None]
            norm = torch.sqrt(sum((g.float()**2).sum() for _,g in valid)).clamp_min(1e-12)
            with torch.no_grad():
                for p,g in valid:
                    p.add_(g / norm, alpha=-update_scale)
                current = model(x).detach().float()
                for p,g in valid:
                    p.add_(g / norm, alpha=update_scale)
            # CE Fisher/Hessian metric on logits. Do not allocate a VxV matrix.
            delta = (current-base)/update_scale
            prob = base.softmax(-1)
            centered = delta - (delta * prob).sum(-1, keepdim=True)
            responses.append((centered * prob.sqrt()).reshape(-1).cpu())
        U = torch.stack(responses, 1)
        return cosine_gram(U).numpy(), U.square().mean(0).numpy()
    finally:
        with torch.no_grad():
            for p,s in zip(model.parameters(), original):
                p.copy_(s)
        model.zero_grad(set_to_none=True)


def compare_spectra(A, B):
    ea = np.linalg.eigvalsh(A)[::-1]
    eb = np.linalg.eigvalsh(B)[::-1]
    def erank(e):
        e = np.maximum(e, 0)
        s = e.sum()
        if s == 0: return 0.
        p = e/s
        return float(np.exp(-(p[p>0]*np.log(p[p>0])).sum()))
    return {'readout_eigenvalues': ea.tolist(), 'update_eigenvalues': eb.tolist(),
            'readout_effective_rank': erank(ea), 'update_effective_rank': erank(eb),
            'eigenvalue_rank_corr': float(np.corrcoef(np.argsort(np.argsort(ea)), np.argsort(np.argsort(eb)))[0,1]) if len(ea)>1 else 0.}
