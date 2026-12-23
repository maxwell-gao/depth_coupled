"""Candidate AdamW updates and central directional Fisher probes."""
import copy
import torch
from .model import layer_groups, nll


def adamw_directions(model, optimizer, x, y):
    """Get the next actual AdamW step. Restore all input state."""
    params = list(model.parameters())
    weights = [p.detach().clone() for p in params]
    grads = [None if p.grad is None else p.grad.clone() for p in params]
    state = copy.deepcopy(optimizer.state_dict())
    training = model.training
    try:
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        loss = nll(model(x), y)
        loss.backward()
        gradient = {id(p): p.grad.detach().clone() for p in params if p.grad is not None}
        optimizer.step()
        delta = {id(p): p.detach().clone() - w for p, w in zip(params, weights)}
        groups = layer_groups(model)
        directions = [[delta[id(p)] for p in group] for group in groups]
        diagnostics = {
            'gradient_norms': [float(sum(gradient[id(p)].square().sum() for p in g if id(p) in gradient).sqrt()) for g in groups],
            'update_norms': [float(sum(d.square().sum() for d in ds).sqrt()) for ds in directions],
            'gradient_dot_update': [float(sum((gradient[id(p)] * d).sum() for p, d in zip(g, ds) if id(p) in gradient)) for g, ds in zip(groups, directions)],
            'direction_loss': float(loss.detach()),
        }
        return directions, diagnostics
    finally:
        with torch.no_grad():
            for p, w, g in zip(params, weights, grads):
                p.copy_(w)
                p.grad = g
        optimizer.load_state_dict(state)
        model.train(training)


def fisher_gram(responses, probabilities):
    """Return mean-token Jd transpose H_CE Jd. Do not center across tokens."""
    centered = responses - (responses * probabilities.unsqueeze(-1)).sum(-2, keepdim=True)
    weighted = centered * probabilities.sqrt().unsqueeze(-1)
    flat = weighted.reshape(-1, weighted.shape[-1]).double()
    return flat.T @ flat / probabilities[..., 0].numel()


@torch.no_grad()
def finite_difference_probe(model, x, directions, scales=(0.25, 0.5, 1.0), save_logits=False, logit_positions=0):
    """Scale each AdamW step by h and use central differences at fixed weights."""
    if len(scales) < 3 or any(h <= 0 for h in scales):
        raise ValueError('At least three positive scales are required.')
    groups = layer_groups(model)
    if len(groups) != len(directions) or any(len(g) != len(d) for g, d in zip(groups, directions)):
        raise ValueError('Directions must cover every group.')
    originals = [[p.detach().clone() for p in g] for g in groups]
    training = model.training
    model.eval()
    try:
        base = model(x)
        positions = torch.arange(base.shape[1], device=base.device)
        if logit_positions:
            positions = torch.linspace(0, base.shape[1]-1, min(logit_positions, base.shape[1]), device=base.device).long().unique()
        prob = base.softmax(-1)
        grams, raw = [], []
        for h in scales:
            responses, pairs = [], []
            for group, ws, ds in zip(groups, originals, directions):
                for p, w, d in zip(group, ws, ds):
                    p.copy_(w + h*d.to(w))
                plus = model(x)
                for p, w, d in zip(group, ws, ds):
                    p.copy_(w - h*d.to(w))
                minus = model(x)
                for p, w in zip(group, ws):
                    p.copy_(w)
                responses.append((plus-minus)/(2*h))
                if save_logits:
                    pairs.append(torch.stack([plus[:, positions], minus[:, positions]]).cpu())
            response = torch.stack(responses, -1)
            grams.append(fisher_gram(response, prob).cpu())
            if save_logits:
                raw.append(torch.stack(pairs))
        middle = grams[len(grams)//2]
        agreement = [float((g-middle).norm()/middle.norm().clamp_min(1e-30)) for g in grams]
        block_agreement = [float((g[1:, 1:]-middle[1:, 1:]).norm()/middle[1:, 1:].norm().clamp_min(1e-30)) for g in grams]
        return {'scales': list(scales), 'grams': torch.stack(grams),
                'relative_block_gram_difference': block_agreement,
                'relative_gram_difference': agreement, 'base_logits': base[:, positions].cpu(),
                'logit_positions': positions.cpu(),
                'perturbed_logits': raw}
    finally:
        for group, ws in zip(groups, originals):
            for p, w in zip(group, ws):
                p.copy_(w)
        model.train(training)
