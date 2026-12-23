"""Apply native optimizer steps and optional norm-matched block scaling."""
import contextlib

import torch

from depthresearch.model import layer_groups, nll
from .allocation import copy_weights, rescale_step


def update(model, optimizer, x, y, coefficients=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    context = (torch.autocast('cuda', dtype=torch.bfloat16)
               if x.device.type == 'cuda' else contextlib.nullcontext())
    with context:
        loss = nll(model(x), y)
    if not torch.isfinite(loss):
        raise ValueError('The local training loss is not finite.')
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('A local training gradient is not finite.')
    groups = layer_groups(model)
    originals = copy_weights(groups) if coefficients is not None else None
    optimizer.step()
    diagnostics = rescale_step(groups, originals, coefficients) if coefficients is not None else None
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach()), diagnostics
