"""Check native-state continuation and tied-weight branch restoration."""
import copy

import pytest
import torch

from depthresearch.model import TinyLM
from depthresearch.optimizer_study.optim import MatchedOptimizer
from depthresearch.optimizer_study.utility.steps import update


def compare(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('family', ['adamw', 'muon'])
def test_unit_allocation_matches_native_state_and_weights(family):
    torch.manual_seed(601)
    base = TinyLM(vocab=16, width=8, heads=2, layers=2, context=4)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    options = dict(family=family, lr=.001, aux_lr=.001, weight_decay=0)
    oa, ob = MatchedOptimizer(a, **options), MatchedOptimizer(b, **options)
    x, y = torch.randint(16, (2, 4)), torch.randint(16, (2, 4))
    for _ in range(2):
        la, _ = update(a, oa, x, y)
        lb, checks = update(b, ob, x, y, [1., 1.])
        assert la == lb and checks['relative_norm_error'] < 1e-14
    compare(a.state_dict(), b.state_dict())
    compare(oa.state_dict(), ob.state_dict())
    assert b.tok.weight is b.head.weight


def test_branch_snapshot_replays_the_same_native_update():
    torch.manual_seed(602)
    model = TinyLM(vocab=16, width=8, heads=2, layers=2, context=4)
    opt = MatchedOptimizer(model, family='adamw', lr=.001, weight_decay=0)
    x, y = torch.randint(16, (2, 4)), torch.randint(16, (2, 4))
    update(model, opt, x, y)
    weights, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    update(model, opt, x, y)
    expected_weights, expected_state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    model.load_state_dict(weights)
    opt.load_state_dict(copy.deepcopy(state))
    update(model, opt, x, y)
    compare(model.state_dict(), expected_weights)
    compare(opt.state_dict(), expected_state)
    assert model.tok.weight is model.head.weight
