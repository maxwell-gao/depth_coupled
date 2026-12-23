"""Fixed matrix predictors and paired spectral prediction scores for H1."""
import hashlib
import numpy as np

METHODS = ('constant', 'position', 'gradient', 'update', 'weight', 'sharpness', 'controls', 'shuffled', 'candidate')


def normalize_gram(matrix):
    a = np.asarray(matrix, dtype=float)
    if not np.isfinite(a).all() or np.trace(a) <= 0:
        raise ValueError('A finite positive-trace Gram is required.')
    return a * len(a)/np.trace(a)


def project_psd(matrix):
    a = np.asarray(matrix, dtype=float)
    values, vectors = np.linalg.eigh((a+a.T)/2)
    values = np.maximum(values, 0)
    if values.sum() <= 1e-15:
        return np.eye(len(a))
    return normalize_gram((vectors*values) @ vectors.T)


def spectral_errors(prediction, target):
    p, t = normalize_gram(prediction), normalize_gram(target)
    ep, vp = np.linalg.eigh(p); et, vt = np.linalg.eigh(t)
    def rank(e):
        e = np.maximum(e, 0); q = e/e.sum(); q = q[q > 0]
        return np.exp(-(q*np.log(q)).sum())
    errors = {'effective_rank': float(abs(rank(ep)-rank(et))/len(t)),
              'leading_share': float(abs(ep[-1]/ep.sum()-et[-1]/et.sum())),
              'leading_mode': float(np.clip(1-(vp[:, -1] @ vt[:, -1])**2, 0, 1))}
    errors['primary'] = float(np.mean(list(errors.values())))
    errors['matrix_relative_frobenius'] = float(np.linalg.norm(p-t)/np.linalg.norm(t))
    errors['target_relative_eigengap'] = float((et[-1]-et[-2])/max(et[-1], 1e-30))
    return errors


def pair_features(probe, record, method):
    if method not in METHODS:
        raise ValueError(method)
    cov = np.asarray(record['readout_covariance'], dtype=float)
    length = len(cov)
    pos = (np.arange(length)+0.5)/length
    i, j = np.meshgrid(pos, pos, indexing='ij')
    diag = np.eye(length)
    features = [np.ones_like(diag), diag]
    if method == 'constant':
        return np.stack(features, -1).reshape(length*length, -1)
    features += [(i+j)/2, abs(i-j), (i-j)**2, i*j, np.full_like(i, 1/length)]
    controls = probe['directions']
    def pair(values):
        v = np.asarray(values, dtype=float)
        if v.shape != (length,):
            raise ValueError('Control length differs from model depth.')
        features.extend([(v[:, None]+v[None, :])/2, abs(v[:, None]-v[None, :]), v[:, None]*v[None, :]])
    def log(values):
        return np.log(np.maximum(values, 1e-30))
    all_controls = method in ('controls', 'shuffled', 'candidate')
    if method == 'gradient' or all_controls:
        pair(log(controls['gradient_norms'][1:]))
    if method == 'update' or all_controls:
        pair(log(controls['update_norms'][1:]))
    if method == 'weight' or all_controls:
        spectra = controls['weight_spectra'][1:]
        for key in ['hill_alpha', 'effective_rank', 'top_share', 'frobenius_squared']:
            v = np.array([s[key] for s in spectra])
            if key == 'frobenius_squared':
                v = np.sqrt(v)
            pair(v if key == 'top_share' else log(v))
    if method == 'sharpness' or all_controls:
        pair(log(np.mean(controls['sampled_fisher_trace_draws'], axis=0)[1:]))
    if method in ('candidate', 'shuffled'):
        means = np.asarray(record['readout_nll'])
        if method == 'shuffled':
            identity = f"{probe['checkpoint_sha256']}:{record['document_sha256']}:{probe['arguments']['seed']}"
            seed = int(hashlib.sha256(identity.encode()).hexdigest()[:16], 16)
            order = np.random.default_rng(seed).permutation(length)
            cov = cov[np.ix_(order, order)]; means = means[order]
        n = probe['arguments']['batch']*probe['model_config']['context']
        second = cov*(n-1)/n + np.outer(means, means)
        scale = max(np.trace(cov)/length, 1e-30)
        std = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        features += [cov/scale, cov/np.outer(std, std), second/max(np.trace(second)/length, 1e-30)]
        pair(means); pair(cov.mean(1)/scale)
        A = np.trace(second)/length
        C = (second.sum()-np.trace(second))/(length*(length-1))
        for scalar in [A, C, A-C, C/max(A, 1e-30)]:
            features.append(np.full_like(i, scalar))
    return np.stack(features, -1).reshape(length*length, -1)


class MatrixRidge:
    """Weighted standardized ridge. Intercept is not penalized."""
    def fit(self, features, targets, weights, penalty=0.1):
        x = np.concatenate(features); y = np.concatenate(targets); w = np.concatenate(weights)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(w <= 0):
            raise ValueError('Nonfinite features or invalid weights.')
        w = w/w.sum()
        self.mean = np.sum(x*w[:, None], axis=0)
        self.scale = np.sqrt(np.sum((x-self.mean)**2*w[:, None], axis=0))
        self.scale[self.scale < 1e-12] = 1
        self.mean[0] = 0; self.scale[0] = 1
        z = (x-self.mean)/self.scale
        regularizer = np.eye(z.shape[1])*penalty; regularizer[0, 0] = 0
        self.coefficients = np.linalg.solve(z.T @ (w[:, None]*z)+regularizer, z.T @ (w*y))
        return self

    def predict(self, features, depth):
        raw = ((features-self.mean)/self.scale) @ self.coefficients
        return project_psd(raw.reshape(depth, depth))


def paired_interval(rows, baseline, metric='primary', depth=None, replicates=2000, seed=417):
    """Resample seeds, then documents. All paired settings stay together."""
    selected = [r for r in rows if depth is None or r['depth'] == depth]
    seeds = sorted({r['seed'] for r in selected})
    if len(seeds) < 3:
        raise ValueError('Three held-out seeds are required.')
    clusters = {}
    for s in seeds:
        docs = sorted({r['document_sha256'] for r in selected if r['seed'] == s})
        clusters[s] = np.array([np.mean([r['scores'][baseline][metric]-r['scores']['candidate'][metric]
                                        for r in selected if r['seed'] == s and r['document_sha256'] == d]) for d in docs])
    estimate = np.mean([v.mean() for v in clusters.values()])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        sampled = rng.choice(seeds, len(seeds), replace=True)
        draws.append(np.mean([rng.choice(clusters[s], len(clusters[s]), replace=True).mean() for s in sampled]))
    low, high = np.quantile(draws, [0.025, 0.975])
    return {'mean_improvement': float(estimate), 'lower': float(low), 'upper': float(high), 'seeds': len(seeds), 'replicates': replicates}
