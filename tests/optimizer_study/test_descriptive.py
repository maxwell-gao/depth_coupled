"""Check spectrum normalization and diagonal update-scale effects."""
import numpy as np
from depthresearch.optimizer_study.descriptive import spectrum, gram


def test_diagonal_matrix_spectrum_and_scale():
    full = np.diag([1., 2., 2., 2.])
    a, b = spectrum(full), spectrum(full * 7)
    for key in ('effective_rank', 'leading_share', 'relative_eigengap', 'off_diagonal_frobenius_share', 'group0_trace_share'):
        assert np.isclose(a[key], b[key])
    assert np.isclose(a['effective_rank'], 3)
    assert a['off_diagonal_frobenius_share'] == 0
    q = {'direction_metadata': [{'4991': {'gradient': {'natural_norms': [.1, .2, .3, .4]}}}]}
    r = {'direction_seed': 4991, 'geometry': {'1_gradient_0': {'common_metric_grams': [full.tolist()] * 3}}}
    result = gram(q, r, 1, 'gradient', 0, 'common_metric_grams', 'natural')
    assert np.allclose(np.diag(result), [1., 8., 18., 32.])
