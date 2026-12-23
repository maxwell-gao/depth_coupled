"""Reject changed states without using a mutable checkpoint as the reference."""
import copy

import pytest
import torch

from depthresearch.model import TinyLM
from depthresearch.optimizer_study.optim import MatchedOptimizer
from depthresearch.probes import adamw_directions
from depthresearch.optimizer_study.utility.preparation import same_state
from scripts.optimizer_study.runtime import utility_case


@pytest.mark.parametrize('family', ['adamw', 'muon'])
@pytest.mark.parametrize('damage', [False, True])
def test_reference_stays_independent_and_detects_real_damage(monkeypatch, family, damage):
    torch.set_num_threads(2)
    torch.manual_seed(91)
    model = TinyLM(vocab=16, width=8, heads=2, layers=2, context=4).eval()
    optimizer = MatchedOptimizer(model, family=family, lr=.001, aux_lr=.001)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter) * .01
    optimizer.step()
    optimizer.zero_grad()
    checkpoint = {'model': copy.deepcopy(model.state_dict()), 'optimizer': optimizer.state_dict()}
    original = copy.deepcopy(checkpoint)
    x = torch.tensor([[1, 2]])

    def checked_prepare(model, optimizer, reference, *arguments):
        adamw_directions(model, optimizer, x, x.roll(1, 1))
        if damage:
            with torch.no_grad():
                next(model.parameters()).add_(.1)
        if not same_state(model.state_dict(), reference['model']) or not same_state(optimizer.state_dict(), reference['optimizer']):
            raise ValueError('Source state changed.')
        return reference

    monkeypatch.setattr(utility_case, 'prepare', checked_prepare)
    if damage:
        with pytest.raises(ValueError, match='Source state changed'):
            utility_case.prepare_with_isolated_reference(model, optimizer, checkpoint)
    else:
        reference = utility_case.prepare_with_isolated_reference(model, optimizer, checkpoint)
        assert same_state(reference, original)
        assert same_state(optimizer.state_dict(), original['optimizer'])
        assert not same_state(checkpoint['optimizer'], original['optimizer'])
