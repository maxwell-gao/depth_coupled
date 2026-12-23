import numpy as np
from depthresearch.h1 import normalize_gram, project_psd, spectral_errors, MatrixRidge, paired_interval


def test_spectral_scores_and_psd():
    a = np.diag([1., 2., 5.])
    result = spectral_errors(a*7, a)
    assert result['primary'] < 1e-14
    wrong = spectral_errors(np.diag([5., 2., 1.]), a)
    assert wrong['leading_mode'] == 1 and wrong['leading_share'] == 0
    p = project_psd(np.diag([-3., 2., 1.]))
    assert np.linalg.eigvalsh(p).min() >= 0 and np.isclose(np.trace(p), 3)


def test_ridge_generalization_and_intercept():
    x = np.array([[1., v] for v in range(8)])
    fit = MatrixRidge().fit([x], [2+3*x[:, 1]], [np.ones(8)], penalty=1e-9)
    z = (np.array([[1., 10.]])-fit.mean)/fit.scale
    assert np.isclose(float((z@fit.coefficients)[0]), 32)


def test_paired_bootstrap_preserves_pairing():
    rows = []
    for seed in [11, 22, 33]:
        for doc in ['a', 'b', 'c']:
            for depth in [8, 16, 24]:
                rows.append({'seed': seed, 'depth': depth, 'document_sha256': doc,
                             'scores': {'position': {'primary': 0.4}, 'candidate': {'primary': 0.1}}})
    result = paired_interval(rows, 'position', replicates=40)
    assert np.isclose(result['lower'], 0.3) and np.isclose(result['upper'], 0.3)


def test_pair_features_ignore_target_and_have_fixed_width_across_depths():
    from depthresearch.h1 import pair_features, METHODS
    dimensions = {}
    for depth in (8, 16, 24):
        controls = {'gradient_norms': list(np.arange(depth+1)+1), 'update_norms': list(np.arange(depth+1)+2),
                    'weight_spectra': [{'hill_alpha': 2., 'effective_rank': 4., 'top_share': 0.4, 'frobenius_squared': 3.} for _ in range(depth+1)],
                    'sampled_fisher_trace_draws': [[1.]*(depth+1)]*4}
        q = {'directions': controls, 'checkpoint_sha256': 'a', 'arguments': {'batch': 2, 'seed': 991}, 'model_config': {'context': 128}}
        r = {'readout_covariance': np.diag(np.arange(depth)+1).tolist(), 'readout_nll': list(np.arange(depth)+1), 'document_sha256': 'b'}
        for method in METHODS:
            x = pair_features(q, r, method)
            r['fisher_grams'] = np.random.default_rng(4).normal(size=(3, depth+1, depth+1)).tolist()
            assert np.array_equal(x, pair_features(q, r, method))
            assert np.allclose(x.reshape(depth, depth, -1), x.reshape(depth, depth, -1).transpose(1, 0, 2))
            assert np.isfinite(x).all()
            if method in dimensions:
                assert x.shape[1] == dimensions[method]
            dimensions[method] = x.shape[1]
        assert not np.array_equal(pair_features(q, r, 'candidate'), pair_features(q, r, 'shuffled'))
