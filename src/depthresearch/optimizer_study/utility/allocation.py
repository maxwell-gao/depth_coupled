"""Scale block updates while preserving their total parameter norm."""
import numpy as np
import torch


def diagonal_coefficients(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) == 0:
        raise ValueError('A square block Gram is required.')
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError('A finite symmetric block Gram is required.')
    diagonal = np.diag(matrix)
    if diagonal.min() < 0 or diagonal.sum() <= 0:
        raise ValueError('A nonnegative diagonal with positive sum is required.')
    values = 1 / np.sqrt(np.maximum(diagonal, diagonal.mean() * 1e-12))
    values /= np.sqrt(np.mean(values ** 2))
    return np.clip(values, .5, 2.)


def position_coefficients(depth, exponent):
    if depth < 1 or exponent not in (-.5, 0., .5):
        raise ValueError('Use the fixed position grid and a positive depth.')
    values = ((np.arange(depth) + .5) / depth) ** exponent
    values /= np.sqrt(np.mean(values ** 2))
    return np.clip(values, .5, 2.)


@torch.no_grad()
def copy_weights(groups):
    return [[p.detach().clone() for p in group] for group in groups]


@torch.no_grad()
def rescale_step(groups, originals, coefficients):
    """Call after the native optimizer step. Keep its moment state unchanged."""
    coefficients = np.asarray(coefficients, dtype=float)
    if len(groups) != len(originals) or coefficients.shape != (len(groups) - 1,):
        raise ValueError('The block coefficients and parameter groups differ.')
    if not np.isfinite(coefficients).all() or np.any(coefficients <= 0):
        raise ValueError('Finite positive block coefficients are required.')
    if any(len(g) != len(w) for g, w in zip(groups, originals)):
        raise ValueError('The saved weights do not cover each parameter.')
    deltas = [[p.detach() - w for p, w in zip(g, saved)] for g, saved in zip(groups[1:], originals[1:])]
    squares = torch.stack([sum((p.double() - w.double()).square().sum() for p, w in zip(group, saved))
                           for group, saved in zip(groups[1:], originals[1:])])
    c = torch.as_tensor(coefficients, device=squares.device, dtype=torch.float64)
    native_square = squares.sum()
    if native_square <= 0 or not torch.isfinite(squares).all():
        raise ValueError('The native block update must be finite and nonzero.')
    factor = (native_square / (squares * c.square()).sum()).sqrt()
    multipliers = c * factor
    if not np.all(coefficients == 1):
        for group, saved, delta, multiplier in zip(groups[1:], originals[1:], deltas, multipliers):
            for p, w, d in zip(group, saved, delta):
                p.copy_(w + d * multiplier.to(d))
    actual_square = sum((p.double() - w.double()).square().sum()
                        for group, saved in zip(groups[1:], originals[1:]) for p, w in zip(group, saved))
    relative_error = float((actual_square.sqrt() / native_square.sqrt() - 1).abs())
    if not np.isfinite(relative_error) or relative_error > 5e-5:
        raise ValueError(f'Block norm conservation failed: {relative_error}')
    return {'native_block_norm': float(native_square.sqrt()),
            'actual_block_norm': float(actual_square.sqrt()),
            'relative_norm_error': relative_error, 'multipliers': multipliers.cpu().tolist()}
