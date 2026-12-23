"""Check diagonal allocation against independent parameter calculations."""
import numpy as np
import pytest
import torch

from depthresearch.optimizer_study.utility.allocation import (
    copy_weights, diagonal_coefficients, position_coefficients, rescale_step,
)


def test_diagonal_rule_has_expected_ratio():
    values = diagonal_coefficients(np.diag([1., 4., 9.]))
    assert np.allclose(values, np.clip(np.array([1., .5, 1/3]) /
                                     np.sqrt(np.mean(np.array([1., .5, 1/3]) ** 2)), .5, 2))
    assert np.array_equal(diagonal_coefficients(np.eye(3)), np.ones(3))


def test_scaled_step_matches_independent_norm_and_keeps_group_zero():
    groups = [[torch.nn.Parameter(torch.tensor([2., 3.], dtype=torch.float64))],
              [torch.nn.Parameter(torch.tensor([1., 4.], dtype=torch.float64))],
              [torch.nn.Parameter(torch.tensor([3.], dtype=torch.float64))]]
    originals = copy_weights(groups)
    with torch.no_grad():
        groups[0][0].add_(.3)
        groups[1][0].add_(torch.tensor([.1, -.2]))
        groups[2][0].add_(.4)
    group_zero = groups[0][0].detach().clone()
    native = torch.cat([(p-w).flatten() for g, ws in zip(groups[1:], originals[1:]) for p,w in zip(g,ws)])
    diagnostics = rescale_step(groups, originals, [.5, 2.])
    actual = torch.cat([(p-w).flatten() for g, ws in zip(groups[1:], originals[1:]) for p,w in zip(g,ws)])
    assert torch.equal(group_zero, groups[0][0])
    assert torch.allclose(actual.norm(), native.norm(), atol=1e-14, rtol=1e-14)
    assert diagnostics['relative_norm_error'] < 1e-14
    assert np.isclose(diagnostics['multipliers'][1] / diagnostics['multipliers'][0], 4.)


def test_unit_coefficients_preserve_native_update_exactly():
    groups = [[torch.nn.Parameter(torch.randn(3))] for _ in range(4)]
    originals = copy_weights(groups)
    with torch.no_grad():
        for group in groups:
            group[0].add_(.01)
    native = copy_weights(groups)
    rescale_step(groups, originals, np.ones(3))
    assert all(torch.equal(p,w) for g,ws in zip(groups,native) for p,w in zip(g,ws))


@pytest.mark.parametrize('matrix', [np.zeros((2,2)), np.diag([-1.,2.]),
                                  np.array([[1.,2.],[0.,1.]]), np.array([[np.nan]])])
def test_invalid_diagonal_inputs_fail(matrix):
    with pytest.raises(ValueError):
        diagonal_coefficients(matrix)


def test_position_control_grid_is_fixed():
    assert np.array_equal(position_coefficients(24, 0), np.ones(24))
    with pytest.raises(ValueError):
        position_coefficients(24, .25)
